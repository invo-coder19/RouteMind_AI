"""
classifier/features.py
======================
Pure-text feature extraction for the LLM prompt complexity classifier.

Public API:
    extract_features(prompt: str) -> dict[str, float | int]
"""
from __future__ import annotations

import re
import string
from typing import Final

# ---------------------------------------------------------------------------
# Keyword & starter signals
# ---------------------------------------------------------------------------

_COMPLEX_KEYWORDS: Final[tuple[str, ...]] = (
    "write a", "implement", "design a", "build a", "create a", "architect",
    "debug", "optimize", "refactor", "step by step", "step-by-step",
    "algorithm", "from scratch", "how would you", "walk through",
    "trade-off", "trade off", "pros and cons", "compare and contrast",
    "in detail", "end-to-end", "production", "at scale", "distributed",
    "microservice", "recursion", "recursive", "concurrently", "multi-step",
    "systems design",
)

_MODERATE_KEYWORDS: Final[tuple[str, ...]] = (
    "explain", "describe", "compare", "summarize", "summarise",
    "difference between", "how does", "how do", "why is", "what are the",
    "advantages", "disadvantages", "overview", "when to use", "when would",
    "example",
)

_SIMPLE_KEYWORDS: Final[tuple[str, ...]] = (
    "what is", "who is", "who was", "when did", "when was", "define",
    "definition of", "capital of", "how many", "convert", "translate",
    "list the", "name the", "spell",
)

_SIMPLE_STARTERS: Final[tuple[str, ...]] = (
    "what is", "who is", "who was", "when did", "when was", "where is",
    "define", "how many", "how much",
)

_MODERATE_STARTERS: Final[tuple[str, ...]] = (
    "how does", "how do", "why is", "why are", "what are", "explain",
    "describe", "compare", "summarize", "summarise",
)

_COMPLEX_STARTERS: Final[tuple[str, ...]] = (
    "write a", "implement", "design", "build", "create a function",
    "create a class", "how would you", "debug", "optimize", "walk through",
    "architect",
)

_CODE_TOKENS: Final[tuple[str, ...]] = (
    "def ", "class ", "import ", "return ", "for ", "while ",
    "if ", "else:", "elif ", "()", "->", "=>", "::", "[]", "{}",
)

_PUNCT_TABLE: Final = str.maketrans("", "", string.punctuation)
_URL_RE: Final = re.compile(r"https?://\S+")
_SENTENCE_SPLIT_RE: Final = re.compile(r"[.!?]+")


def _sentence_count(text: str) -> int:
    """Approximate number of sentences (split on . ! ?)."""
    return max(1, sum(1 for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()))


def _avg_word_length(text: str) -> float:
    """Average word length (punctuation stripped) — proxy for vocabulary complexity."""
    words = text.translate(_PUNCT_TABLE).split()
    return sum(len(w) for w in words) / len(words) if words else 0.0


def extract_features(prompt: str) -> dict[str, float | int]:
    """Extract a fixed-size numeric feature dict from a raw prompt string."""
    low = prompt.lower().strip()

    return {
        # Length features
        "word_count": len(prompt.split()),
        "char_count": len(prompt),
        "sentence_count": _sentence_count(prompt),
        "avg_word_length": round(_avg_word_length(prompt), 4),
        "question_mark_count": prompt.count("?"),
        # Keyword complexity signals
        "complex_keyword_count": sum(kw in low for kw in _COMPLEX_KEYWORDS),
        "moderate_keyword_count": sum(kw in low for kw in _MODERATE_KEYWORDS),
        "simple_keyword_count": sum(kw in low for kw in _SIMPLE_KEYWORDS),
        # Question starter heuristics
        "starts_with_simple": int(low.startswith(_SIMPLE_STARTERS)),
        "starts_with_moderate": int(low.startswith(_MODERATE_STARTERS)),
        "starts_with_complex": int(low.startswith(_COMPLEX_STARTERS)),
        # Content signals
        "has_code_block": int("```" in prompt),
        "has_url": int(bool(_URL_RE.search(prompt))),
        "contains_code_tokens": int(any(tok in low for tok in _CODE_TOKENS)),
    }
