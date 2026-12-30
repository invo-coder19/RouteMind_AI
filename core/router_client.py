"""
core.router_client — unified async LLM call dispatcher.

This module is the *only* place in the codebase that knows how to talk to
specific LLM providers. Every other module calls ``send_request`` and receives
a normalized ``LLMResponse`` back.

Providers
---------
  openrouter, groq, mistral  →  OpenAI-compatible ``/chat/completions``
  gemini                     →  Google GenerateContent REST API
  ollama                     →  Ollama ``/api/chat`` (local)

Retry policy
------------
HTTP 429 and 503 are retried up to 3 times with exponential backoff (1–8 s).
Exhausted retries, missing/placeholder keys, and all other failures are raised
as ``ProviderError``.
"""

from __future__ import annotations

import logging
import os
import time
from functools import partial
from typing import Any

import httpx
from dotenv import load_dotenv
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from core.exceptions import ProviderError
from models.registry import ModelConfig
from models.response import LLMResponse

load_dotenv()

logger = logging.getLogger(__name__)

_PLACEHOLDERS = ("your_", "changeme", "replace_me", "sk-placeholder", "<your")

_OPENAI_COMPAT_PROVIDERS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "env_key": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "extra_headers": {
            "HTTP-Referer": "https://github.com/routemind-ai",
            "X-Title": "LLM Cost Autopilot",
        },
    },
    "groq": {
        "env_key": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "mistral": {
        "env_key": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
    },
}


# ---------------------------------------------------------------------------
# Configuration & helpers
# ---------------------------------------------------------------------------

def _get_required_env(key: str) -> str:
    """Read a required env var, rejecting missing or placeholder values."""
    value = os.getenv(key, "").strip()
    if not value:
        raise EnvironmentError(
            f"Environment variable '{key}' is not set. Add it to your .env file."
        )
    if any(value.lower().startswith(p) for p in _PLACEHOLDERS):
        raise EnvironmentError(
            f"Environment variable '{key}' contains a placeholder value "
            f"({value!r}). Replace it with a real API key in your .env file."
        )
    return value


def _http_timeout() -> float:
    """Return the configured HTTP timeout in seconds (default 60)."""
    try:
        return float(os.getenv("HTTP_TIMEOUT_SECONDS", "60"))
    except ValueError:
        return 60.0


class _RetryableHTTPError(Exception):
    """Internal marker exception used by the retry predicate."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _retry_decorator() -> Any:
    """Build the tenacity retry decorator used by all provider calls."""
    return retry(
        retry=retry_if_exception(lambda exc: isinstance(exc, _RetryableHTTPError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )


def _calculate_cost(
    input_tokens: int,
    output_tokens: int,
    model_config: ModelConfig,
) -> float:
    """Calculate the USD cost of a single API call."""
    return (
        input_tokens * model_config.cost_per_input_token
        + output_tokens * model_config.cost_per_output_token
    )


def _build_messages(prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
    """Build an OpenAI/Ollama-style messages list."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


@_retry_decorator()
async def _post_json(
    provider: str,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    connect_error_message: str | None = None,
) -> tuple[dict[str, Any], float]:
    """POST JSON with retry on 429/503; return ``(parsed_json, latency_ms)``."""
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=_http_timeout()) as client:
            response = await client.post(url, json=payload, headers=headers)

        if response.status_code in (429, 503):
            logger.warning("%s returned %s — will retry", provider, response.status_code)
            raise _RetryableHTTPError(
                f"HTTP {response.status_code}", status_code=response.status_code
            )

        if response.status_code != 200:
            raise ProviderError(
                provider=provider,
                original_error=ValueError(response.text),
                status_code=response.status_code,
            )

        return response.json(), (time.perf_counter() - start) * 1000
    except (ProviderError, _RetryableHTTPError):
        raise
    except httpx.ConnectError as exc:
        err: Exception = (
            ConnectionError(connect_error_message) if connect_error_message else exc
        )
        raise ProviderError(provider=provider, original_error=err) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise ProviderError(provider=provider, original_error=exc) from exc


def _build_response(
    provider: str,
    model_config: ModelConfig,
    output_text: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    raw: dict[str, Any],
    cost_usd: float | None = None,
) -> LLMResponse:
    """Construct a normalized ``LLMResponse``."""
    return LLMResponse(
        output_text=output_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        cost_usd=(
            cost_usd
            if cost_usd is not None
            else _calculate_cost(input_tokens, output_tokens, model_config)
        ),
        model_id=model_config.model_id,
        provider=provider,
        raw_response=raw,
    )


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

async def _call_openai_compatible(
    provider: str,
    prompt: str,
    model_config: ModelConfig,
    system_prompt: str | None,
    max_tokens: int,
) -> LLMResponse:
    """Call any OpenAI-compatible ``/chat/completions`` provider."""
    cfg = _OPENAI_COMPAT_PROVIDERS[provider]
    api_key = _get_required_env(cfg["env_key"])
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **cfg.get("extra_headers", {}),
    }
    payload = {
        "model": model_config.model_id,
        "messages": _build_messages(prompt, system_prompt),
        "max_tokens": max_tokens,
    }
    raw, latency_ms = await _post_json(
        provider, f"{cfg['base_url']}/chat/completions", payload, headers
    )
    try:
        usage = raw.get("usage", {})
        output_text = (raw["choices"][0]["message"]["content"] or "").strip()
        return _build_response(
            provider,
            model_config,
            output_text,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            latency_ms,
            raw,
        )
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ProviderError(provider=provider, original_error=exc) from exc


async def _call_gemini(
    prompt: str,
    model_config: ModelConfig,
    system_prompt: str | None,
    max_tokens: int,
) -> LLMResponse:
    """Call Google Gemini via the GenerateContent REST API."""
    api_key = _get_required_env("GEMINI_API_KEY")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_config.model_id}:generateContent?key={api_key}"
    )
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    if system_prompt:
        payload["system_instruction"] = {"parts": [{"text": system_prompt}]}

    raw, latency_ms = await _post_json(
        "gemini", url, payload, {"Content-Type": "application/json"}
    )
    try:
        usage_meta = raw.get("usageMetadata", {})
        output_text = raw["candidates"][0]["content"]["parts"][0]["text"].strip()
        return _build_response(
            "gemini",
            model_config,
            output_text,
            usage_meta.get("promptTokenCount", 0),
            usage_meta.get("candidatesTokenCount", 0),
            latency_ms,
            raw,
        )
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ProviderError(provider="gemini", original_error=exc) from exc


async def _call_ollama(
    prompt: str,
    model_config: ModelConfig,
    system_prompt: str | None,
    max_tokens: int,
) -> LLMResponse:
    """Call a local Ollama model via ``/api/chat`` (always zero API cost)."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    payload: dict[str, Any] = {
        "model": model_config.model_id,
        "messages": _build_messages(prompt, system_prompt),
        "stream": False,
        "options": {"num_predict": max_tokens},
    }
    raw, latency_ms = await _post_json(
        "ollama",
        f"{base_url}/api/chat",
        payload,
        connect_error_message=(
            f"Cannot connect to Ollama at {base_url}. "
            "Is Ollama running? Start it with: ollama serve"
        ),
    )
    try:
        output_text = raw["message"]["content"].strip()
        return _build_response(
            "ollama",
            model_config,
            output_text,
            raw.get("prompt_eval_count", 0),
            raw.get("eval_count", 0),
            latency_ms,
            raw,
            cost_usd=0.0,
        )
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ProviderError(provider="ollama", original_error=exc) from exc


# ---------------------------------------------------------------------------
# Dispatch table & public API
# ---------------------------------------------------------------------------

_PROVIDER_DISPATCH: dict[str, Any] = {
    **{name: partial(_call_openai_compatible, name) for name in _OPENAI_COMPAT_PROVIDERS},
    "gemini": _call_gemini,
    "ollama": _call_ollama,
}


async def send_request(
    prompt: str,
    model_config: ModelConfig,
    system_prompt: str | None = None,
    max_tokens: int = 1024,
) -> LLMResponse:
    """Send a prompt to any registered model and return a normalized response.

    Raises:
        ValueError: If ``prompt`` is empty or ``model_config.provider`` is unknown.
        ProviderError: If the provider call fails or retries are exhausted.
    """
    if not prompt.strip():
        raise ValueError("'prompt' must not be empty.")

    provider = model_config.provider
    if provider not in _PROVIDER_DISPATCH:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Supported providers: {list(_PROVIDER_DISPATCH.keys())}"
        )

    logger.debug(
        "Dispatching request to %s / %s (max_tokens=%d)",
        provider,
        model_config.model_id,
        max_tokens,
    )

    try:
        return await _PROVIDER_DISPATCH[provider](
            prompt, model_config, system_prompt, max_tokens
        )
    except _RetryableHTTPError as exc:
        raise ProviderError(
            provider=provider,
            original_error=exc,
            status_code=exc.status_code,
        ) from exc
    except EnvironmentError as exc:
        raise ProviderError(
            provider=provider,
            original_error=exc,
        ) from exc
