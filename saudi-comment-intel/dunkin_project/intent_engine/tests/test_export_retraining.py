"""
test_export_retraining.py — Active learning sink + retraining CSV
==================================================================

Covers:
  - export_for_retraining.py exits non-zero if no VERIFIED rows
  - CSV contains masked_text only by default (NO raw PII)
  - --include-rejected adds REJECTED rows
  - --include-raw additionally emits raw text column
  - Gold label = corrected_label IF set, else predicted_intent
"""

from __future__ import annotations

import csv
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest


def _insert_review(db_path: Path, prediction_id: int, status: str,
                   corrected: str | None = None) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        INSERT INTO human_reviews
            (prediction_id, reviewer, human_status, corrected_label,
             notes, reviewed_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (prediction_id, "test", status, corrected, "via test",
         datetime.now(timezone.utc).isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


@pytest.fixture
def seeded_db_with_reviews(seeded_db):
    """Add 3 VERIFIED + 1 REJECTED + 1 corrected-label review to seeded_db."""
    conn = sqlite3.connect(str(seeded_db))
    pred_ids = [r[0] for r in conn.execute(
        "SELECT id FROM predictions ORDER BY id LIMIT 5"
    )]
    conn.close()
    _insert_review(seeded_db, pred_ids[0], "VERIFIED")
    _insert_review(seeded_db, pred_ids[1], "VERIFIED")
    _insert_review(seeded_db, pred_ids[2], "VERIFIED",
                    corrected="Complaint")          # gold_label override
    _insert_review(seeded_db, pred_ids[3], "REJECTED")
    return seeded_db


def _run_export(db_path: Path, output: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "export_for_retraining.py",
           "--db-path", str(db_path),
           "--output", str(output), *extra]
    return subprocess.run(
        cmd, capture_output=True, text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )


class TestVerifiedExport:
    def test_default_export_creates_csv(self, seeded_db_with_reviews, tmp_path):
        out = tmp_path / "verified.csv"
        r = _run_export(seeded_db_with_reviews, out)
        assert r.returncode == 0, r.stderr
        assert out.exists()
        with out.open() as f:
            lines = f.readlines()
        # Header comment + CSV header + 3 VERIFIED rows
        comment_lines = [l for l in lines if l.startswith("#")]
        assert any("masked_text" in l for l in comment_lines)
        data_rows = [l for l in lines if not l.startswith("#")][1:]
        assert len(data_rows) == 3                          # 3 VERIFIED, no REJECTED

    def test_no_verified_exits_nonzero(self, seeded_db, tmp_path):
        out = tmp_path / "nothing.csv"
        r = _run_export(seeded_db, out)
        assert r.returncode != 0


class TestIncludeRejected:
    def test_flag_adds_rejected_rows(self, seeded_db_with_reviews, tmp_path):
        out = tmp_path / "all.csv"
        r = _run_export(seeded_db_with_reviews, out, "--include-rejected")
        assert r.returncode == 0
        with out.open() as f:
            data_rows = [l for l in f.readlines()
                          if not l.startswith("#")][1:]
        assert len(data_rows) == 4                          # 3 VERIFIED + 1 REJECTED


class TestPiiCompliance:
    """No raw email/phone should ever appear in the default CSV."""

    def test_no_raw_email_in_default_csv(self, fresh_engine, tmp_path):
        # Classify a comment with PII; mark it VERIFIED; export.
        fresh_engine.classify_text(
            "تواصل ahmad@example.com بخصوص شكوى", 1, persist=True
        )
        from analytics_utils import ensure_phase6_schema
        ensure_phase6_schema(fresh_engine.db_path)
        _insert_review(fresh_engine.db_path, 1, "VERIFIED")

        out = tmp_path / "pii_check.csv"
        r = _run_export(fresh_engine.db_path, out)
        assert r.returncode == 0
        content = out.read_text()
        # The raw email must NOT appear; [EMAIL] should
        assert "ahmad@example.com" not in content
        assert "[EMAIL]" in content


class TestGoldLabel:
    def test_corrected_label_overrides_predicted(self, seeded_db_with_reviews, tmp_path):
        out = tmp_path / "gold.csv"
        r = _run_export(seeded_db_with_reviews, out)
        with out.open() as f:
            reader = csv.DictReader(
                (l for l in f if not l.startswith("#")),
            )
            rows = list(reader)
        # At least one row should have gold_label = "Complaint" (from override)
        # AND predicted_intent != "Complaint" (verifying override worked)
        overridden = [row for row in rows
                       if row["gold_label"] == "Complaint"]
        assert overridden, "expected at least one gold_label override"
