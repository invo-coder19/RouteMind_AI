"""
tests/conftest.py
=================
Shared pytest fixtures and module-level mocks for LLM Cost Autopilot tests.

IMPORTANT: classifier/predict.py loads _MODEL and _ROUTING_MAP at module
import time (module-level singletons). To allow tests to run without a trained
model.pkl, we intercept the import using sys.modules and inject a pre-built
mock module before any test file imports classifier.predict.
"""
from __future__ import annotations

import pathlib
import sys
import types
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Inject a fake classifier.predict module BEFORE any test imports it.
# This prevents the module-level `_MODEL = _load_model()` from running and
# raising FileNotFoundError when model.pkl doesn't exist.
# ---------------------------------------------------------------------------

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

if "classifier.predict" not in sys.modules:
    _fake_predict = types.ModuleType("classifier.predict")
    _fake_predict._MODEL = MagicMock()
    _fake_predict._ROUTING_MAP = {}
    _fake_predict._load_model = MagicMock(return_value=MagicMock())
    _fake_predict._load_routing_map = MagicMock(return_value={})

    def _fake_classify_and_route(prompt: str):
        return "simple", MagicMock(
            model_id="mock-model",
            quality_tier="low",
            provider="groq",
            display_name="Mock Model",
        )

    _fake_predict.classify_and_route = _fake_classify_and_route
    _fake_predict.VALID_TIERS = frozenset({"simple", "moderate", "complex"})

    sys.modules["classifier.predict"] = _fake_predict
    # Also register as part of the classifier package
    if "classifier" not in sys.modules:
        _fake_pkg = types.ModuleType("classifier")
        sys.modules["classifier"] = _fake_pkg
    sys.modules["classifier"].predict = _fake_predict  # type: ignore[attr-defined]

