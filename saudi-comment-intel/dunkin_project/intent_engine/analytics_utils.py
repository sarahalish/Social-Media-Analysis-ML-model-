"""
analytics_utils.py — Phase 6 analytical layer for predictions.db
=================================================================

Provides the analytical-layer primitives that bi_dashboard.py renders:

  1. SCHEMA MIGRATION (one-shot, idempotent)
       ensure_phase6_schema()
           - human_reviews table (joined to predictions by prediction_id)
           - v_daily_summary, v_weekly_summary, v_intent_mix views
           - v_dialect_keywords view (intent-grouped freq, SQL-only)
           - refresh_summary_tables() helper if a future operator wants
             materialized tables for large datasets

  2. PARAMETERIZED QUERIES  (typed, read-only, pd.read_sql_query friendly)
       fetch_daily_sentiment(conn, start, end)
       fetch_weekly_sentiment(conn, start, end)
       fetch_intent_mix(conn, start, end)
       fetch_dialect_keywords_sql(conn, intent, limit)
       fetch_verified_for_retraining(conn)

  3. TF-IDF HELPER (Python-side, richer than freq view)
       compute_dialect_keywords_tfidf(conn, n_per_intent)
           Sklearn TfidfVectorizer grouped by predicted_intent on
           masked_text. Returns top-N tokens per intent.

The module does NOT duplicate calibration logic. It reads from the
SQLite DB the engine writes, and writes only to human_reviews +
materialized summary tables — never to predictions.

All queries enforce PII compliance: the dashboard-facing helpers
SELECT masked_text, NEVER text. The single exception is
fetch_verified_for_retraining() which is gated by the operator's
explicit choice (and even there, defaults to masked_text per
Q5 of the architecture review).
"""

from __future__ import annotations

import logging
import sqlite3
import unicodedata
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

log = logging.getLogger("analytics_utils")


# =============================================================================
# SCHEMA — extends the v2.2 predictions schema with Phase-6 objects.
# Idempotent: every CREATE uses IF NOT EXISTS.
# =============================================================================
_PHASE6_DDL = """
-- ---------------------------------------------------------------------
-- human_reviews: a separate table joined to predictions by prediction_id.
-- One prediction can accumulate multiple review events (rationale: a
-- reviewer can change their verdict; we keep history for audit).
-- The active learning sink reads the LATEST row per prediction.
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS human_reviews (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id   INTEGER NOT NULL,
    reviewer        TEXT,                    -- operator name / id
    human_status    TEXT NOT NULL,           -- VERIFIED | REJECTED | DEFERRED
    corrected_label TEXT,                    -- NULL unless reviewer reassigned
    notes           TEXT,                    -- free-form, also sanitized at insert
    reviewed_at     TEXT NOT NULL,           -- ISO-8601 UTC
    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
);
CREATE INDEX IF NOT EXISTS idx_review_pred   ON human_reviews(prediction_id);
CREATE INDEX IF NOT EXISTS idx_review_status ON human_reviews(human_status);
CREATE INDEX IF NOT EXISTS idx_review_time   ON human_reviews(reviewed_at);

-- ---------------------------------------------------------------------
-- v_latest_review: convenience view returning ONE row per prediction —
-- the most recent review event. Used by the retraining sink.
-- ---------------------------------------------------------------------
DROP VIEW IF EXISTS v_latest_review;
CREATE VIEW v_latest_review AS
SELECT hr.*
FROM   human_reviews hr
JOIN  (SELECT prediction_id, MAX(id) AS max_id
       FROM   human_reviews
       GROUP  BY prediction_id) latest
  ON   hr.id = latest.max_id;

-- ---------------------------------------------------------------------
-- v_daily_summary: per-day rollup of intent counts + average confidence.
-- The dashboard's sentiment-trend chart reads this.
--
-- Day source: COALESCE(source_posted_at, timestamp) — prefer the date the
-- comment was actually POSTED (from source_posted_at) over when the engine
-- happened to classify it (timestamp). Falls back to inference time for
-- rows lacking source metadata (e.g. demo seed, manually-typed inputs).
-- ---------------------------------------------------------------------
DROP VIEW IF EXISTS v_daily_summary;
CREATE VIEW v_daily_summary AS
SELECT
    DATE(COALESCE(source_posted_at, timestamp))  AS day,
    predicted_intent                             AS intent,
    COUNT(*)                                     AS n,
    ROUND(AVG(confidence), 4)                    AS avg_confidence,
    SUM(source_likes)                            AS total_likes,
    SUM(CASE WHEN status = 'AUTO'          THEN 1 ELSE 0 END) AS n_auto,
    SUM(CASE WHEN status = 'HITL_REQUIRED' THEN 1 ELSE 0 END) AS n_hitl
FROM   predictions
WHERE  COALESCE(source_posted_at, timestamp) IS NOT NULL
GROUP  BY day, intent;

-- ---------------------------------------------------------------------
-- v_weekly_summary: ISO-week granularity using the same posted-vs-inferred
-- preference as the daily view.
-- ---------------------------------------------------------------------
DROP VIEW IF EXISTS v_weekly_summary;
CREATE VIEW v_weekly_summary AS
SELECT
    STRFTIME('%Y-%W', COALESCE(source_posted_at, timestamp)) AS year_week,
    MIN(DATE(COALESCE(source_posted_at, timestamp)))         AS week_start,
    predicted_intent                                         AS intent,
    COUNT(*)                                                 AS n,
    ROUND(AVG(confidence), 4)                                AS avg_confidence,
    SUM(source_likes)                                        AS total_likes
FROM   predictions
WHERE  COALESCE(source_posted_at, timestamp) IS NOT NULL
GROUP  BY year_week, intent;

-- ---------------------------------------------------------------------
-- v_intent_mix: simple intent-distribution rollup (for sunburst/pie).
-- ---------------------------------------------------------------------
DROP VIEW IF EXISTS v_intent_mix;
CREATE VIEW v_intent_mix AS
SELECT
    predicted_intent          AS intent,
    status,
    COUNT(*)                  AS n,
    ROUND(AVG(confidence), 4) AS avg_confidence
FROM   predictions
GROUP  BY intent, status;

-- ---------------------------------------------------------------------
-- v_dialect_keywords: keyword frequency per intent (SQL-only path).
-- IMPORTANT: reads from masked_text, NEVER from text (PII compliance).
-- Single-token rollup; the Python TF-IDF helper produces a richer view.
-- ---------------------------------------------------------------------
-- SQLite has no built-in tokenizer / ngram, so this view is intentionally
-- coarse: it's a placeholder that surfaces the most active intents.
-- The richer keyword analysis lives in compute_dialect_keywords_tfidf().
DROP VIEW IF EXISTS v_dialect_keywords;
CREATE VIEW v_dialect_keywords AS
SELECT
    predicted_intent          AS intent,
    COUNT(*)                  AS volume,
    ROUND(AVG(LENGTH(masked_text)), 1) AS avg_text_length,
    SUM(CASE WHEN masked_text LIKE '%[EMAIL]%' THEN 1 ELSE 0 END) AS n_with_email,
    SUM(CASE WHEN masked_text LIKE '%[PHONE]%' THEN 1 ELSE 0 END) AS n_with_phone,
    SUM(CASE WHEN masked_text LIKE '%[SAUDI_ID]%' THEN 1 ELSE 0 END) AS n_with_id
FROM   predictions
WHERE  masked_text IS NOT NULL AND masked_text <> ''
GROUP  BY intent;

-- ---------------------------------------------------------------------
-- daily_summary materialized table (refreshed via refresh_summary_tables()).
-- Used only when v_daily_summary is too slow at scale.
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS daily_summary (
    day              TEXT NOT NULL,
    intent           TEXT NOT NULL,
    n                INTEGER NOT NULL,
    avg_confidence   REAL,
    n_auto           INTEGER NOT NULL DEFAULT 0,
    n_hitl           INTEGER NOT NULL DEFAULT 0,
    refreshed_at     TEXT NOT NULL,
    PRIMARY KEY (day, intent)
);
"""


# =============================================================================
# CONNECTION HELPERS
# =============================================================================
def open_db_readonly(db_path: Path) -> sqlite3.Connection:
    """Open the predictions DB for read-only access via URI mode."""
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def open_db_readwrite(db_path: Path) -> sqlite3.Connection:
    """Open for read-write (used by the schema migration + retraining sink)."""
    conn = sqlite3.connect(str(db_path), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


# =============================================================================
# SCHEMA MIGRATION
# =============================================================================
def ensure_phase6_schema(db_path: Path) -> Dict[str, Any]:
    """Create Phase-6 tables + views if missing. Idempotent.

    Returns a dict of what was found (for logging / verification).
    """
    if not db_path.exists():
        raise FileNotFoundError(
            f"predictions.db does not exist at {db_path}. "
            f"Run intent_engine.py to create it first (the engine's "
            f"_persist auto-creates predictions on first write)."
        )
    conn = open_db_readwrite(db_path)
    try:
        # Verify the engine's `predictions` table exists before we extend.
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'"
        ).fetchone()
        if row is None:
            raise RuntimeError(
                f"predictions table not found in {db_path}. "
                f"The engine has never written. "
                f"Run a classification first or use --seed-demo."
            )

        conn.executescript(_PHASE6_DDL)

        return {
            "tables": [r["name"] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )],
            "views":  [r["name"] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view' ORDER BY name"
            )],
        }
    finally:
        conn.close()


def refresh_summary_tables(db_path: Path) -> int:
    """Materialize v_daily_summary into the daily_summary table.

    Called by the dashboard's manual refresh button (or a future cron).
    Returns the number of rows in the materialized table afterward.
    """
    conn = open_db_readwrite(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute("DELETE FROM daily_summary;")
        conn.execute("""
            INSERT INTO daily_summary
                (day, intent, n, avg_confidence, n_auto, n_hitl, refreshed_at)
            SELECT day, intent, n, avg_confidence, n_auto, n_hitl,
                   STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now')
            FROM v_daily_summary;
        """)
        conn.execute("COMMIT;")
        n = conn.execute("SELECT COUNT(*) FROM daily_summary").fetchone()[0]
        return int(n)
    except sqlite3.Error:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


# =============================================================================
# PARAMETERIZED READ QUERIES
# All accept an optional [start, end] date range. All read from the views.
# All return pandas DataFrames for direct Plotly consumption.
# =============================================================================
def _date_param(d: Any) -> Optional[str]:
    """Normalize a date/datetime/str into a SQLite-comparable 'YYYY-MM-DD'."""
    if d is None:
        return None
    if isinstance(d, str):
        return d
    if isinstance(d, (datetime, date)):
        return d.isoformat()[:10]
    return str(d)


def fetch_daily_sentiment(
    conn: sqlite3.Connection,
    start: Any = None,
    end:   Any = None,
) -> pd.DataFrame:
    """Daily series of avg_confidence per intent.

    'Sentiment per day' in the brief maps to avg_confidence per day in
    our schema — the engine doesn't persist the upstream sentiment_score,
    it consumes it as a feature. Confidence is the closest proxy we
    have and it's what the calibration team already tracks.
    """
    # Use posted_at when present, fall back to inference time. Same column
    # expression used in the WHERE filter and the SELECT projection so the
    # day-range slider correctly bounds the same field the chart plots.
    day_expr = "DATE(COALESCE(source_posted_at, timestamp))"
    where, params = _build_where(day_expr, start, end)
    sql = f"""
        SELECT {day_expr} AS day,
               predicted_intent AS intent,
               COUNT(*) AS n,
               ROUND(AVG(confidence), 4) AS avg_confidence,
               SUM(source_likes)         AS total_likes
        FROM   predictions
        WHERE  COALESCE(source_posted_at, timestamp) IS NOT NULL {where}
        GROUP  BY day, intent
        ORDER  BY day, intent;
    """
    return pd.read_sql_query(sql, conn, params=params, parse_dates=["day"])


def fetch_weekly_sentiment(
    conn: sqlite3.Connection,
    start: Any = None,
    end:   Any = None,
) -> pd.DataFrame:
    """Weekly rollup (year_week + week_start). Uses posted date if available."""
    day_expr = "DATE(COALESCE(source_posted_at, timestamp))"
    where, params = _build_where(day_expr, start, end)
    sql = f"""
        SELECT STRFTIME('%Y-%W', COALESCE(source_posted_at, timestamp)) AS year_week,
               MIN({day_expr})              AS week_start,
               predicted_intent             AS intent,
               COUNT(*)                     AS n,
               ROUND(AVG(confidence), 4)    AS avg_confidence,
               SUM(source_likes)            AS total_likes
        FROM   predictions
        WHERE  COALESCE(source_posted_at, timestamp) IS NOT NULL {where}
        GROUP  BY year_week, intent
        ORDER  BY week_start, intent;
    """
    return pd.read_sql_query(sql, conn, params=params, parse_dates=["week_start"])


def fetch_intent_mix(
    conn: sqlite3.Connection,
    start: Any = None,
    end:   Any = None,
) -> pd.DataFrame:
    """Intent × status rollup for the sunburst / pie chart."""
    day_expr = "DATE(COALESCE(source_posted_at, timestamp))"
    where, params = _build_where(day_expr, start, end)
    sql = f"""
        SELECT predicted_intent          AS intent,
               status,
               COUNT(*)                  AS n,
               ROUND(AVG(confidence), 4) AS avg_confidence
        FROM   predictions
        WHERE  1=1 {where}
        GROUP  BY intent, status
        ORDER  BY intent, status;
    """
    return pd.read_sql_query(sql, conn, params=params)


def fetch_dialect_keywords_sql(
    conn: sqlite3.Connection,
) -> pd.DataFrame:
    """SQL-only dialect summary (coarse — frequency + PII presence)."""
    return pd.read_sql_query(
        "SELECT * FROM v_dialect_keywords ORDER BY volume DESC;",
        conn,
    )


def fetch_verified_for_retraining(
    conn: sqlite3.Connection,
    include_rejected: bool = False,
) -> pd.DataFrame:
    """Pull rows where the LATEST human_review marks them as
    VERIFIED (or optionally REJECTED — for hard-negative mining).

    Returns predictions.masked_text + corrected_label (if any) + the
    original predicted_intent. The training script decides whether to
    use predicted_intent or corrected_label as the gold label.

    PII compliance: SELECT masked_text only (per Phase-6 brief).
    """
    statuses = "('VERIFIED', 'REJECTED')" if include_rejected else "('VERIFIED')"
    sql = f"""
        SELECT
            p.id                                        AS prediction_id,
            p.timestamp                                 AS predicted_at,
            p.masked_text                               AS text,
            p.predicted_intent                          AS predicted_intent,
            COALESCE(r.corrected_label, p.predicted_intent) AS gold_label,
            p.confidence                                AS confidence,
            r.human_status                              AS human_status,
            r.reviewer                                  AS reviewer,
            r.reviewed_at                               AS reviewed_at
        FROM   predictions   p
        JOIN   v_latest_review r ON r.prediction_id = p.id
        WHERE  r.human_status IN {statuses}
        ORDER  BY r.reviewed_at ASC;
    """
    return pd.read_sql_query(sql, conn)


def _build_where(col: str, start: Any, end: Any) -> Tuple[str, List[str]]:
    """Compose a safe parameterized WHERE clause for a date range."""
    fragments: List[str] = []
    params:    List[str] = []
    s = _date_param(start)
    e = _date_param(end)
    if s is not None:
        fragments.append(f" AND {col} >= ?")
        params.append(s)
    if e is not None:
        fragments.append(f" AND {col} <= ?")
        params.append(e)
    return ("".join(fragments), params)


# =============================================================================
# TF-IDF dialect keyword extraction (Python-side, sklearn-backed)
# =============================================================================
# Conservative Arabic + English stoplist — short, high-frequency function
# words. NOT exhaustive; the dashboard surfaces the keyword + count so
# operators can spot stop-word noise and we can iterate the list.
_AR_STOPWORDS = {
    "من", "في", "على", "إلى", "عن", "هو", "هي", "هم", "هن", "أنا", "أنت",
    "نحن", "كان", "كانت", "هذا", "هذه", "ذلك", "تلك", "ما", "لا", "لم", "لن",
    "قد", "كل", "بعض", "أو", "و", "ثم", "أن", "إن", "كما", "بين", "حتى",
    "مع", "لكن", "بل", "غير", "قبل", "بعد", "عند", "اليوم", "والله", "بصراحة",
    "يا", "يعني", "كذا", "هلا", "شو", "ايش", "وش",
}
_EN_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "is", "are", "was",
    "were", "be", "been", "being", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "this", "that", "these", "those", "it", "its", "i",
    "you", "he", "she", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "our", "their", "very", "just", "really", "also",
    "no", "not", "so", "too", "can", "will", "would", "should", "could",
    "have", "has", "had", "do", "does", "did", "get", "got", "make", "made",
    "like", "want", "need", "know", "think", "say", "said", "see", "saw",
    "go", "went", "come", "came", "good", "bad", "ok", "okay",
}


def _strip_arabic_diacritics(text: str) -> str:
    """Remove tashkeel for keyword aggregation only (NOT used for inference)."""
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if unicodedata.category(c) != "Mn")


def _simple_tokenize(text: str) -> List[str]:
    """Whitespace tokenize + drop PII placeholders + lowercase ASCII + drop
    1-char tokens. Arabic tokens are length-2+ also; tashkeel stripped.
    """
    if not isinstance(text, str):
        return []
    # Drop our own redaction placeholders so they don't dominate
    cleaned = (text.replace("[EMAIL]", " ")
                   .replace("[PHONE]", " ")
                   .replace("[SAUDI_ID]", " "))
    cleaned = _strip_arabic_diacritics(cleaned)
    out = []
    for raw in cleaned.split():
        # Strip leading/trailing punctuation
        tok = raw.strip("،؛؟!.,:؟()[]{}\"'`-—–")
        if not tok:
            continue
        if len(tok) < 2:
            continue
        # Lowercase ASCII letters only
        if tok.isascii():
            tok = tok.lower()
        if tok in _AR_STOPWORDS or tok in _EN_STOPWORDS:
            continue
        out.append(tok)
    return out


def compute_dialect_keywords_tfidf(
    conn: sqlite3.Connection,
    n_per_intent: int = 10,
    min_intent_volume: int = 5,
) -> pd.DataFrame:
    """Compute top-N keywords per intent using TF-IDF over masked_text.

    Falls back to raw frequency if sklearn isn't available. Returns a
    long-format DataFrame: [intent, keyword, score, rank].

    Important: this function reads masked_text — never text — and works
    on whatever is in the DB at call time. Re-runnable, no caching, no
    state.
    """
    df = pd.read_sql_query(
        """
        SELECT predicted_intent AS intent,
               masked_text       AS text
        FROM   predictions
        WHERE  masked_text IS NOT NULL AND masked_text <> ''
        """,
        conn,
    )
    if df.empty:
        return pd.DataFrame(columns=["intent", "keyword", "score", "rank"])

    # Drop intents with too few examples (TF-IDF unstable)
    counts = df["intent"].value_counts()
    eligible = counts[counts >= min_intent_volume].index.tolist()
    if not eligible:
        # Surface SOMETHING in the dashboard even if every intent is sparse.
        eligible = counts.index.tolist()
    df = df[df["intent"].isin(eligible)]

    # Group masked_text into one corpus per intent
    grouped = (df.groupby("intent")["text"]
                 .apply(lambda s: " ".join(s.astype(str).tolist()))
                 .reset_index())

    # Tokenize each group and compute term frequencies
    grouped["tokens"] = grouped["text"].apply(_simple_tokenize)
    grouped = grouped[grouped["tokens"].map(len) > 0]

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        # Re-join cleaned tokens (the vectorizer needs space-joined strings)
        corpus = grouped["tokens"].apply(lambda toks: " ".join(toks)).tolist()
        vec = TfidfVectorizer(
            token_pattern=r"\S+",          # we already tokenized
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
        )
        M = vec.fit_transform(corpus)
        terms = vec.get_feature_names_out()
        rows: List[Dict[str, Any]] = []
        for i, intent in enumerate(grouped["intent"].tolist()):
            scores = M[i].toarray()[0]
            top_idx = scores.argsort()[::-1][:n_per_intent]
            for rank, idx in enumerate(top_idx, start=1):
                if scores[idx] <= 0:
                    break
                rows.append({
                    "intent":  intent,
                    "keyword": terms[idx],
                    "score":   round(float(scores[idx]), 4),
                    "rank":    rank,
                })
        return pd.DataFrame(rows)
    except ImportError:
        # Fallback: pure-Python frequency-only ranking
        rows = []
        for _, r in grouped.iterrows():
            for rank, (tok, n) in enumerate(
                Counter(r["tokens"]).most_common(n_per_intent), start=1
            ):
                rows.append({
                    "intent":  r["intent"],
                    "keyword": tok,
                    "score":   float(n),
                    "rank":    rank,
                })
        return pd.DataFrame(rows)


# =============================================================================
# DEMO SEED  (Phase-6 brief Q6 — gated behind --seed-demo CLI in caller)
# =============================================================================
def seed_demo_data(db_path: Path, n_days: int = 14) -> int:
    """Insert ~N rows spread across the past `n_days` so the BI dashboard
    has something to render on a fresh deployment. Marked as demo via a
    stamp in the reason field. Idempotent in the sense of safe to re-run,
    but each call adds another batch — use only on a clean DB.
    """
    import random
    from datetime import timedelta
    random.seed(42)

    SAMPLES = [
        ("والله قهوة دانكن تجنون", "Praise", 0.92),
        ("Latte اليوم was perfect", "Praise", 0.88),
        ("القهوة فيها طعم غريب اليوم", "Complaint", 0.78),
        ("Service was slow but coffee good", "Complaint", 0.55),
        ("هل عندكم وظائف؟", "Job_Request", 0.85),
        ("متى ينزل السيزونال الجديد؟", "Inquiry", 0.81),
        ("Do you have decaf options?", "Inquiry", 0.79),
        ("بصراحة الطعم تغير شوي في فرع جدة", "Complaint", 0.62),
        ("ahmad@example.com بخصوص شكوى الفرع", "Complaint", 0.55),
        ("call me on 0551234567 about catering", "Inquiry", 0.52),
        ("Best donuts in Riyadh هلا والله", "Praise", 0.94),
        ("متى تفتحون فرع في الخبر؟", "Inquiry", 0.83),
        ("الموظف ما رحب فيني", "Complaint", 0.71),
        ("Excellent customer service today!", "Praise", 0.95),
        ("Are you hiring baristas?", "Job_Request", 0.89),
    ]

    conn = open_db_readwrite(db_path)
    inserted = 0
    try:
        now = datetime.now(timezone.utc)
        conn.execute("BEGIN IMMEDIATE;")
        for day_offset in range(n_days):
            day = now - timedelta(days=n_days - day_offset - 1)
            # 3-7 rows per day, varied
            for _ in range(random.randint(3, 7)):
                text, intent, base_conf = random.choice(SAMPLES)
                # Jitter the confidence so the chart isn't flat
                conf = max(0.10, min(0.99, base_conf + random.uniform(-0.10, 0.05)))
                status = "AUTO" if conf > 0.70 else "HITL_REQUIRED"
                ts = day.replace(
                    hour=random.randint(7, 22),
                    minute=random.randint(0, 59),
                ).isoformat(timespec="seconds")
                # `now` is already tz-aware (datetime.now(timezone.utc))
                # so isoformat() already produces "...+00:00" — no manual
                # suffix appended.
                # Compute masked_text inline (avoid importing the engine
                # here — keeps analytics_utils a pure SQLite module)
                masked = (text.replace("ahmad@example.com", "[EMAIL]")
                              .replace("0551234567", "[PHONE]"))
                conn.execute("""
                    INSERT INTO predictions
                        (timestamp, text, masked_text, normalized_text,
                         predicted_intent, confidence, status, reason,
                         engine_version, model_version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (ts, text, masked, text, intent, conf, status,
                      "DEMO_SEED", "2.2", "3.0"))
                inserted += 1
        conn.execute("COMMIT;")
    except sqlite3.Error:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
    return inserted


# =============================================================================
# CLI  (operator-facing utilities)
# =============================================================================
def _main() -> int:
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from intent_engine import DEFAULT_DB_PATH

    p = argparse.ArgumentParser(
        description="analytics_utils — Phase 6 analytical layer maintenance",
    )
    p.add_argument("--db-path", default=str(DEFAULT_DB_PATH),
                   help=f"Path to predictions.db (default: {DEFAULT_DB_PATH})")
    p.add_argument("--ensure-schema", action="store_true",
                   help="Create Phase-6 tables/views if missing (idempotent)")
    p.add_argument("--refresh-summary", action="store_true",
                   help="Re-materialize daily_summary from v_daily_summary")
    p.add_argument("--seed-demo", action="store_true",
                   help="Insert ~60 demo predictions spanning 14 days. "
                        "Use only on a clean DB; production safety hatch.")
    p.add_argument("--seed-days", type=int, default=14,
                   help="Days of demo data to seed (with --seed-demo)")

    args = p.parse_args()
    db = Path(args.db_path)

    if args.seed_demo:
        # Need the predictions table; rely on the engine for first-time creation
        # by importing it lazily.
        if not db.exists():
            print(f"✓ {db} does not exist — bootstrapping schema via engine")
            try:
                from intent_engine import _open_db
                conn = _open_db(db)
                conn.close()
            except Exception as e:
                print(f"  failed to bootstrap: {e}")
                return 2
        n = seed_demo_data(db, n_days=args.seed_days)
        print(f"✓ seeded {n} demo rows into {db}")

    if args.ensure_schema:
        result = ensure_phase6_schema(db)
        print(f"✓ schema ensured. tables: {result['tables']}")
        print(f"  views: {result['views']}")

    if args.refresh_summary:
        n = refresh_summary_tables(db)
        print(f"✓ refreshed daily_summary: {n} rows")

    if not any([args.ensure_schema, args.refresh_summary, args.seed_demo]):
        p.print_help()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main())
