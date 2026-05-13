"""
test_engine_pii.py — PII masking patterns
==========================================

Covers `mask_pii()`: email, Saudi mobile (4 prefix variants), Saudi
national ID, international phone. No surprises on clean text.
"""

from __future__ import annotations

import pytest

from intent_engine import mask_pii


class TestEmailMasking:
    @pytest.mark.parametrize("raw,contains", [
        ("contact me at ahmad@example.com please",   "[EMAIL]"),
        ("hosam.al-farsi@gmail.com",                  "[EMAIL]"),
        ("test+tag@coffee.sa or info@x.io",           "[EMAIL]"),
        ("بريدي ahmad@example.com للتواصل",          "[EMAIL]"),
    ])
    def test_email_redacted(self, raw, contains):
        out = mask_pii(raw)
        assert contains in out
        assert "@" not in out


class TestSaudiMobile:
    @pytest.mark.parametrize("raw", [
        "0551234567",
        "+966 55 123 4567",
        "00966551112222",
        "0512345678",
        "اتصلوا على 0551234567 للمتابعة",
    ])
    def test_phone_redacted(self, raw):
        out = mask_pii(raw)
        assert "[PHONE]" in out
        # No digit-clusters of 5+ remain (we don't want '5567' surviving)
        import re
        assert not re.search(r"\d{5,}", out)


class TestSaudiNationalID:
    @pytest.mark.parametrize("raw,expected_redaction", [
        ("هويتي 1099887766",        True),
        ("ID is 2123456789",        True),
        ("number 9988776655",       False),    # doesn't start 1/2
        ("only 9 digits 199887766", False),    # too short
    ])
    def test_id_pattern(self, raw, expected_redaction):
        out = mask_pii(raw)
        if expected_redaction:
            assert "[SAUDI_ID]" in out
        else:
            assert "[SAUDI_ID]" not in out


class TestCleanText:
    @pytest.mark.parametrize("raw", [
        "والله قهوة دانكن تجنون",
        "Latte اليوم was perfect",
        "متى ينزل السيزونال؟",
        "Simple English without PII.",
    ])
    def test_unchanged(self, raw):
        assert mask_pii(raw) == raw


class TestNonStringInputs:
    def test_none_safe(self):
        assert mask_pii(None) == ""

    def test_int_coerced(self):
        # PII function should never raise; coerces unexpected types
        assert isinstance(mask_pii(12345), str)
