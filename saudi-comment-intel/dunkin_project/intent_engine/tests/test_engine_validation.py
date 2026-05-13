"""
test_engine_validation.py — input validation contract
======================================================

Covers the engine's defensive boundary: pydantic schema, Unicode
poisoning guard, length cap, soft-fail shape, and the normalize-then-
block ordering.

These tests assume `fresh_engine` from conftest.py — a real IntentEngine
bound to throwaway paths.
"""

from __future__ import annotations

import pytest


# =============================================================================
# Pydantic schema layer (sentiment range, type, emptiness)
# =============================================================================
class TestPydanticSchema:
    def test_valid_request_passes(self, fresh_engine):
        r = fresh_engine.classify_text("والله قهوة دانكن تجنون", 5)
        assert r["predicted_intent"] != "UNKNOWN"
        assert r["status"] in {"AUTO", "HITL_REQUIRED"}

    def test_sentiment_too_high(self, fresh_engine):
        r = fresh_engine.classify_text("ok", 6)
        assert r["predicted_intent"] == "UNKNOWN"
        assert "Schema_Validation_Failed" in r["reason"]

    def test_sentiment_too_low(self, fresh_engine):
        r = fresh_engine.classify_text("ok", 0)
        assert r["predicted_intent"] == "UNKNOWN"
        assert "Schema_Validation_Failed" in r["reason"]

    def test_wrong_type_int(self, fresh_engine):
        r = fresh_engine.classify_text(12345, 3)
        assert r["predicted_intent"] == "UNKNOWN"
        assert "Schema_Validation_Failed" in r["reason"]

    def test_whitespace_only(self, fresh_engine):
        r = fresh_engine.classify_text("   \t  ", 3)
        assert r["predicted_intent"] == "UNKNOWN"

    def test_oversize_text_rejected(self, fresh_engine):
        r = fresh_engine.classify_text("x" * 15000, 3)
        assert r["predicted_intent"] == "UNKNOWN"
        assert "Schema_Validation_Failed" in r["reason"]


# =============================================================================
# Unicode-poisoning guard (normalize-then-block)
# =============================================================================
class TestUnicodePoisoning:
    @pytest.mark.parametrize("attack,label", [
        ("hello\u202Eworld",       "RLO override"),
        ("hello\u202Dworld",       "LRO override"),
        ("hello\u2066world",       "LRI"),
        ("\ufeffwith BOM",         "BOM prefix"),
        ("null\x00byte",           "NULL byte"),
        ("bell\x07char",           "BEL control"),
    ])
    def test_blocks_each_attack(self, fresh_engine, attack, label):
        r = fresh_engine.classify_text(attack, 3)
        assert r["predicted_intent"] == "UNKNOWN", f"{label} should be blocked"
        assert r["reason"], f"{label} should explain why"

    def test_tatweel_stripped_but_text_valid(self, fresh_engine):
        r = fresh_engine.classify_text("قهــــــوة دانكن", 5)
        # The model still classifies; the tatweel is normalized away.
        assert r["predicted_intent"] != "UNKNOWN"
        assert "\u0640" not in r["normalized_text"]

    def test_legitimate_zwnj_allowed(self, fresh_engine):
        # U+200C ZWNJ is in the allow-list for Arabic ligature rendering
        r = fresh_engine.classify_text("test\u200Cword", 3)
        assert r["predicted_intent"] != "UNKNOWN"


# =============================================================================
# Soft-fail contract: every code path returns the same dict shape
# =============================================================================
class TestSoftFailShape:
    REQUIRED_KEYS = {
        "text", "predicted_intent", "confidence", "status",
        "hitl_status", "reason", "all_probabilities", "normalized_text",
        "engine_version", "model_version", "timestamp",
    }

    def test_happy_path_shape(self, fresh_engine):
        r = fresh_engine.classify_text("hello world", 3)
        assert self.REQUIRED_KEYS.issubset(r.keys())

    def test_soft_fail_shape_pydantic(self, fresh_engine):
        r = fresh_engine.classify_text(None, 3)
        assert self.REQUIRED_KEYS.issubset(r.keys())
        assert r["confidence"] == 0.0

    def test_soft_fail_shape_unicode(self, fresh_engine):
        r = fresh_engine.classify_text("hello\u202Eworld", 3)
        assert self.REQUIRED_KEYS.issubset(r.keys())
