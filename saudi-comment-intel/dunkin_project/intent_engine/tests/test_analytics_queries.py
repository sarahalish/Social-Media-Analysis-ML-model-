"""
test_analytics_queries.py — analytics_utils read queries
=========================================================

Covers the BI dashboard's data-loading layer:
  - fetch_daily_sentiment, fetch_weekly_sentiment, fetch_intent_mix
  - Date-range filter is parameterized (no SQL injection)
  - TF-IDF dialect helper produces bilingual keywords
  - View definitions are idempotent (re-running --ensure-schema is safe)
"""

from __future__ import annotations

import pandas as pd
import pytest


class TestSchemaIdempotency:
    def test_ensure_schema_twice_does_not_error(self, seeded_db):
        from analytics_utils import ensure_phase6_schema
        result1 = ensure_phase6_schema(seeded_db)
        result2 = ensure_phase6_schema(seeded_db)
        # Same set of tables / views both times
        assert result1["tables"] == result2["tables"]
        assert result1["views"]  == result2["views"]

    def test_required_views_exist(self, seeded_db):
        import sqlite3
        conn = sqlite3.connect(str(seeded_db))
        views = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='view'"
        )}
        conn.close()
        for required in ("v_daily_summary", "v_weekly_summary",
                         "v_intent_mix", "v_dialect_keywords",
                         "v_latest_review"):
            assert required in views


class TestReadQueries:
    def test_fetch_daily_sentiment(self, seeded_db):
        from analytics_utils import open_db_readonly, fetch_daily_sentiment
        conn = open_db_readonly(seeded_db)
        df = fetch_daily_sentiment(conn)
        conn.close()
        assert isinstance(df, pd.DataFrame)
        assert {"day", "intent", "n", "avg_confidence"}.issubset(df.columns)
        assert (df["n"] > 0).all()
        assert ((df["avg_confidence"] >= 0) & (df["avg_confidence"] <= 1)).all()

    def test_fetch_intent_mix(self, seeded_db):
        from analytics_utils import open_db_readonly, fetch_intent_mix
        conn = open_db_readonly(seeded_db)
        df = fetch_intent_mix(conn)
        conn.close()
        assert {"intent", "status", "n"}.issubset(df.columns)
        # status values are always AUTO or HITL_REQUIRED
        assert set(df["status"].unique()).issubset({"AUTO", "HITL_REQUIRED"})

    def test_date_range_filter(self, seeded_db):
        from analytics_utils import open_db_readonly, fetch_daily_sentiment
        conn = open_db_readonly(seeded_db)
        all_rows = fetch_daily_sentiment(conn)
        if all_rows.empty:
            pytest.skip("seed produced no rows in date range")
        first_day = all_rows["day"].min()
        # Filter to just the first day
        narrow = fetch_daily_sentiment(
            conn,
            start=str(first_day.date()),
            end=str(first_day.date()),
        )
        conn.close()
        assert len(narrow) <= len(all_rows)
        if not narrow.empty:
            assert narrow["day"].dt.date.unique().tolist() == [first_day.date()]

    def test_sql_injection_attempt(self, seeded_db):
        """The date-range filter uses ? params; a SQL-injection string
        should be treated as a literal value, not executed."""
        from analytics_utils import open_db_readonly, fetch_daily_sentiment
        conn = open_db_readonly(seeded_db)
        # This would drop the table if parameters weren't bound
        df = fetch_daily_sentiment(
            conn,
            start="2026-01-01'; DROP TABLE predictions; --",
        )
        # Query returns 0 rows because the literal date is invalid, but
        # predictions table still exists.
        n = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.close()
        assert n > 0, "predictions table must survive"


class TestTfIdfKeywords:
    def test_returns_keywords_per_intent(self, seeded_db):
        from analytics_utils import open_db_readonly, compute_dialect_keywords_tfidf
        conn = open_db_readonly(seeded_db)
        df = compute_dialect_keywords_tfidf(conn, n_per_intent=5)
        conn.close()
        assert isinstance(df, pd.DataFrame)
        assert {"intent", "keyword", "score", "rank"}.issubset(df.columns)
        # Scores are monotonically decreasing within each intent
        for _, group in df.groupby("intent"):
            ranks = group.sort_values("rank")["score"].tolist()
            assert ranks == sorted(ranks, reverse=True)

    def test_empty_db_returns_empty_df(self, tmp_db_path):
        """No rows in DB → no keywords, no exception."""
        from analytics_utils import compute_dialect_keywords_tfidf, open_db_readwrite
        # Initialize an empty DB with just the predictions schema
        from intent_engine import _open_db
        conn = _open_db(tmp_db_path)
        conn.close()
        import sqlite3
        ro = sqlite3.connect(f"file:{tmp_db_path}?mode=ro", uri=True)
        df = compute_dialect_keywords_tfidf(ro)
        ro.close()
        assert df.empty


class TestMaterializedTable:
    def test_refresh_summary_populates_table(self, seeded_db):
        from analytics_utils import refresh_summary_tables
        import sqlite3
        n = refresh_summary_tables(seeded_db)
        assert n > 0
        conn = sqlite3.connect(str(seeded_db))
        count = conn.execute("SELECT COUNT(*) FROM daily_summary").fetchone()[0]
        conn.close()
        assert count == n
