"""
test_engine_persistence.py — SQLite layer + integrity
======================================================

Covers:
  - Strict-require checksums: refuses to start without checksums.json
  - SHA-256 tamper detection
  - Dual-write: both `text` and `masked_text` populated on every row
  - Concurrent writes serialize cleanly (BEGIN IMMEDIATE)
  - Read-only URI from dashboard side cannot mutate predictions
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
from pathlib import Path

import pytest


class TestIntegrityStrictRequire:
    """checksums.json must exist or the engine refuses to start."""

    def test_missing_checksums_raises(self, tmp_artifacts, tmp_db_path):
        from intent_engine import IntentEngine, IntegrityError
        # tmp_artifacts has the .joblib files but no checksums.json
        IntentEngine.reset_singleton()
        with pytest.raises(IntegrityError, match="REFUSING TO START"):
            IntentEngine(artifacts_dir=tmp_artifacts, db_path=tmp_db_path)

    def test_sha256_tamper_detected(self, fresh_engine, tmp_artifacts):
        """After a clean load, append a byte to the .joblib and confirm
        re-construction raises IntegrityError."""
        from intent_engine import IntentEngine, IntegrityError
        model = tmp_artifacts / "intent_classifier_lr.joblib"
        with model.open("ab") as f:
            f.write(b"X")
        IntentEngine.reset_singleton()
        with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
            IntentEngine(artifacts_dir=tmp_artifacts, db_path=fresh_engine.db_path)


class TestDualWrite:
    """Every persisted row must store BOTH text (raw, sanitized) AND
    masked_text (PII-redacted, sanitized)."""

    def test_email_dual_write(self, fresh_engine):
        fresh_engine.classify_text(
            "تواصل ahmad@example.com بخصوص شكوى", 1
        )
        conn = sqlite3.connect(str(fresh_engine.db_path))
        row = conn.execute(
            "SELECT text, masked_text FROM predictions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        assert "ahmad@example.com" in row[0]
        assert "[EMAIL]" in row[1]
        assert "@" not in row[1]

    def test_phone_and_email_both_masked(self, fresh_engine):
        fresh_engine.classify_text(
            "Multi PII: contact@x.co and 0551112222", 3
        )
        conn = sqlite3.connect(str(fresh_engine.db_path))
        row = conn.execute(
            "SELECT text, masked_text FROM predictions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        assert "[EMAIL]" in row[1] and "[PHONE]" in row[1]
        assert "@" not in row[1] and "0551" not in row[1]

    def test_no_pii_means_text_unchanged(self, fresh_engine):
        fresh_engine.classify_text("والله قهوة دانكن تجنون", 5)
        conn = sqlite3.connect(str(fresh_engine.db_path))
        row = conn.execute(
            "SELECT text, masked_text FROM predictions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        assert row[0] == row[1]                            # nothing to mask


class TestLogInjectionDefense:
    def test_newline_sanitized_in_db(self, fresh_engine):
        fresh_engine.classify_text("hello\nworld", 3)
        conn = sqlite3.connect(str(fresh_engine.db_path))
        row = conn.execute(
            "SELECT text FROM predictions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        assert "\n" not in row[0]
        assert "\uFFFD" in row[0]                          # replacement char


class TestConcurrency:
    """500 concurrent writes must all land cleanly."""

    def test_no_torn_writes(self, fresh_engine):
        WORKERS, PER = 5, 20      # smaller than the manual 10×50 to keep CI fast
        errors = []

        def worker():
            try:
                for _ in range(PER):
                    fresh_engine.classify_text("والله قهوة دانكن", 5)
            except Exception as e:                        # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(WORKERS)]
        for t in threads: t.start()
        for t in threads: t.join()

        conn = sqlite3.connect(str(fresh_engine.db_path))
        n = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.close()
        assert errors == []
        assert n == WORKERS * PER


class TestReadOnlyURI:
    """The dashboard side opens the DB read-only — confirm enforcement."""

    def test_readonly_blocks_insert(self, fresh_engine):
        # Seed one row first (write path)
        fresh_engine.classify_text("hello", 3)
        # Now try to INSERT through a read-only URI
        ro = sqlite3.connect(
            f"file:{fresh_engine.db_path}?mode=ro", uri=True
        )
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro.execute(
                "INSERT INTO predictions(timestamp, predicted_intent, "
                "confidence, status, engine_version, model_version) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("x", "Praise", 0.99, "AUTO", "2.2", "3.0"),
            )
        ro.close()
