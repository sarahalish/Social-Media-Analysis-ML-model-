"""
bi_dashboard.py — Executive BI Dashboard (Phase 6)
====================================================

A separate Streamlit app (NOT a page inside run_dashboard.py) that
serves the executive audience with three core visuals:

  1. TREND CHART     — interactive time-series of confidence (sentiment
                       proxy) per intent, daily or weekly granularity.
  2. INTENT MIX      — sunburst showing the volume of each intent split
                       by routing status (AUTO vs HITL).
  3. DIALECT INSIGHTS — TF-IDF-ranked keywords per intent, with the
                       SQL-only frequency view as a fallback / sanity check.

Plus a small ACTIVE LEARNING panel listing recent HITL rows the
operator can mark as VERIFIED / REJECTED in-app — those reviews flow
into human_reviews and then into export_for_retraining.py.

Visual identity: Albayan light theme, slate-50 background, blue/pink/
yellow pastel cards, Inter + Cairo. Same CSS class language as the
calibration dashboard for visual continuity.

Data path:
  predictions.db (read-only URI for chart queries; read-write for
  inserting reviewer verdicts into human_reviews).

PII compliance:
  Every drill-down / table that surfaces predicted text uses
  `masked_text`. The raw `text` column is never read from this app.

Launch:
  streamlit run bi_dashboard.py
"""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from intent_engine import ENGINE_VERSION, MODEL_CONTRACT_VERSION, DEFAULT_DB_PATH
from analytics_utils import (                                    # noqa: E402
    open_db_readonly, open_db_readwrite,
    ensure_phase6_schema, refresh_summary_tables,
    fetch_daily_sentiment, fetch_weekly_sentiment,
    fetch_intent_mix, compute_dialect_keywords_tfidf,
    fetch_dialect_keywords_sql,
)

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="Intent Engine · Executive BI",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# ALBAYAN CSS (same language as run_dashboard.py)
# =============================================================================
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg:           #f8fafc;  --bg-card:     #ffffff;  --bg-soft: #f1f5f9;
    --border:       #e2e8f0;  --border-2:    #cbd5e1;
    --text:         #0f172a;  --text-soft:   #334155;
    --text-mute:    #64748b;  --text-faint:  #94a3b8;
    --blue-50:      #eff6ff;  --blue-200:    #bfdbfe;
    --blue-600:     #2563eb;  --blue-700:    #1d4ed8;
    --red-50:       #fef2f2;  --red-200:     #fecaca;
    --red-600:      #dc2626;  --red-700:     #b91c1c;
    --amber-50:     #fffbeb;  --amber-200:   #fde68a;
    --amber-600:    #d97706;  --amber-700:   #b45309;
    --emerald-50:   #ecfdf5;  --emerald-200: #a7f3d0;
    --emerald-700:  #047857;
}
* { box-sizing: border-box; }
.stApp { background: var(--bg) !important; color: var(--text); font-family: "Inter", system-ui, sans-serif; }
html[dir=rtl] body, [lang="ar"] { font-family: "Cairo", system-ui, sans-serif !important; }
.block-container { padding-top: 2rem !important; padding-bottom: 4rem !important; max-width: 1400px !important; }

h1, h2, h3, h4 { font-family: "Inter", system-ui, sans-serif !important; color: var(--text) !important; letter-spacing: -0.015em !important; font-weight: 700 !important; }
p, .stMarkdown p { color: var(--text-soft) !important; }

.bi-header { display: flex; align-items: flex-start; justify-content: space-between; gap: 24px; margin-bottom: 28px; }
.bi-header .title { font-size: 32px; font-weight: 700; color: var(--text); letter-spacing: -0.015em; margin-bottom: 4px; }
.bi-header .subtitle { font-size: 14px; color: var(--text-mute); }
.bi-header .badge {
    display: inline-flex; align-items: center; gap: 6px;
    border-radius: 6px; padding: 6px 12px;
    font-size: 11px; font-weight: 600; margin-left: 6px;
}
.bi-header .ver-badge { background: var(--bg-card); border: 1px solid var(--border); color: var(--text-mute); font-weight: 500; }
.bi-header .db-badge  { background: var(--blue-50); border: 1px solid var(--blue-200); color: var(--blue-700); }
.bi-header .pii-badge { background: var(--emerald-50); border: 1px solid var(--emerald-200); color: var(--emerald-700); }

.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px; }
.kpi-card { border-radius: 10px; padding: 18px 22px; border: 1px solid; }
.kpi-card.blue   { background: var(--blue-50);  border-color: var(--blue-200); }
.kpi-card.blue   .kpi-value { color: var(--blue-700); }
.kpi-card.pink   { background: var(--red-50);   border-color: var(--red-200); }
.kpi-card.pink   .kpi-value { color: var(--red-700); }
.kpi-card.yellow { background: var(--amber-50); border-color: var(--amber-200); }
.kpi-card.yellow .kpi-value { color: var(--amber-700); }
.kpi-card.emerald{ background: var(--emerald-50); border-color: var(--emerald-200); }
.kpi-card.emerald .kpi-value { color: var(--emerald-700); }
.kpi-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-mute); margin-bottom: 10px; }
.kpi-value { font-size: 32px; font-weight: 700; color: var(--text); line-height: 1; margin-bottom: 2px; }
.kpi-unit  { font-size: 13px; color: var(--text-soft); font-weight: 500; margin-left: 4px; }
.kpi-sub   { font-size: 13px; color: var(--text-soft); margin-top: 10px; }

.panel-title { font-size: 17px; font-weight: 700; color: var(--text); margin-bottom: 4px; }
.panel-subtitle { font-size: 13px; color: var(--text-mute); margin-bottom: 18px; }

.stButton button {
    background: var(--blue-600) !important; color: white !important;
    border: 1px solid var(--blue-600) !important; border-radius: 6px !important;
    font-family: "Inter", sans-serif !important;
    font-size: 13px !important; font-weight: 600 !important;
    padding: 8px 18px !important;
}
.stButton button:hover { background: var(--blue-700) !important; border-color: var(--blue-700) !important; }

.stSelectbox > div > div, .stDateInput > div > div {
    background: white !important; border: 1px solid var(--border-2) !important;
}

div[data-testid="stDataFrame"] {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px;
}

#MainMenu, footer, .stDeployButton, header[data-testid="stHeader"] { visibility: hidden; }
.rtl { direction: rtl; text-align: right; font-family: "Cairo", sans-serif; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


# =============================================================================
# CACHED DATA LOADERS  (fingerprint-keyed; same idea as v2.2 calibration UI)
# =============================================================================
def _db_fingerprint(db_path: str) -> Tuple[float, int, int]:
    p = Path(db_path)
    if not p.exists():
        return (0.0, 0, 0)
    stat = p.stat()
    n = 0
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            n = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        pass
    return (stat.st_mtime, stat.st_size, n)


@st.cache_data(show_spinner="Querying daily sentiment …")
def cached_daily_sentiment(db_path: str, fp: Tuple[float, int, int],
                            start: str, end: str) -> pd.DataFrame:
    _ = fp
    conn = open_db_readonly(Path(db_path))
    try:
        return fetch_daily_sentiment(conn, start=start, end=end)
    finally:
        conn.close()


@st.cache_data(show_spinner="Querying weekly sentiment …")
def cached_weekly_sentiment(db_path: str, fp: Tuple[float, int, int],
                             start: str, end: str) -> pd.DataFrame:
    _ = fp
    conn = open_db_readonly(Path(db_path))
    try:
        return fetch_weekly_sentiment(conn, start=start, end=end)
    finally:
        conn.close()


@st.cache_data(show_spinner="Querying intent mix …")
def cached_intent_mix(db_path: str, fp: Tuple[float, int, int],
                       start: str, end: str) -> pd.DataFrame:
    _ = fp
    conn = open_db_readonly(Path(db_path))
    try:
        return fetch_intent_mix(conn, start=start, end=end)
    finally:
        conn.close()


@st.cache_data(show_spinner="Computing dialect keywords …")
def cached_dialect_keywords(db_path: str, fp: Tuple[float, int, int],
                             n_per_intent: int) -> pd.DataFrame:
    _ = fp
    conn = open_db_readonly(Path(db_path))
    try:
        return compute_dialect_keywords_tfidf(conn, n_per_intent=n_per_intent)
    finally:
        conn.close()


@st.cache_data(show_spinner="Loading HITL queue …")
def cached_hitl_for_review(db_path: str, fp: Tuple[float, int, int],
                            limit: int = 50) -> pd.DataFrame:
    """Recent HITL predictions that have NO review yet OR whose latest
    review is anything other than VERIFIED. The active-learning panel
    surfaces these for operator decisions."""
    _ = fp
    conn = open_db_readonly(Path(db_path))
    try:
        return pd.read_sql_query(
            """
            SELECT p.id, p.timestamp, p.masked_text, p.predicted_intent,
                   p.confidence, p.reason,
                   r.human_status AS last_review
            FROM   predictions p
            LEFT   JOIN v_latest_review r ON r.prediction_id = p.id
            WHERE  p.status = 'HITL_REQUIRED'
              AND  (r.human_status IS NULL OR r.human_status <> 'VERIFIED')
            ORDER  BY p.id DESC
            LIMIT  ?;
            """,
            conn, params=(int(limit),),
        )
    finally:
        conn.close()


def _albayan_plotly():
    return dict(
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Inter, system-ui, sans-serif", color="#334155", size=12),
        margin=dict(l=50, r=20, t=30, b=50),
    )


# =============================================================================
# SETUP — ensure the Phase-6 schema is in place
# =============================================================================
DB_PATH = str(DEFAULT_DB_PATH)
db_exists = Path(DB_PATH).exists()

if db_exists:
    try:
        ensure_phase6_schema(Path(DB_PATH))
    except Exception as e:
        st.error(f"Failed to ensure Phase-6 schema: {e}")
        st.stop()
else:
    st.error(
        f"**predictions.db not found at {DB_PATH}.**\n\n"
        f"This dashboard reads from the calibration engine's database. "
        f"To get started:\n\n"
        f"```\n"
        f"# 1. Bootstrap the engine's trust anchor (one-time)\n"
        f"python intent_engine.py --generate-checksums\n\n"
        f"# 2. Either run inference, or seed demo data:\n"
        f"python analytics_utils.py --seed-demo\n"
        f"```"
    )
    st.stop()


# =============================================================================
# HEADER
# =============================================================================
st.markdown(
    f"""
    <div class="bi-header">
        <div>
            <div class="title">Executive BI</div>
            <div class="subtitle">
                Strategic view of intent classification volume and sentiment
                across time, intent mix, and dialect keywords.
            </div>
        </div>
        <div>
            <span class="badge ver-badge">EN · engine v{ENGINE_VERSION} · model v{MODEL_CONTRACT_VERSION}</span>
            <span class="badge db-badge">🗄 SQLite analytics</span>
            <span class="badge pii-badge">🛡 PII-masked only</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# FILTER BAR
# =============================================================================
fp = _db_fingerprint(DB_PATH)

# Determine the data's date range to default the filter window.
# Prefer posted_at (real conversation date) over inference time when available.
conn = open_db_readonly(Path(DB_PATH))
try:
    bounds = conn.execute(
        "SELECT MIN(DATE(COALESCE(source_posted_at, timestamp))) AS lo, "
        "       MAX(DATE(COALESCE(source_posted_at, timestamp))) AS hi "
        "FROM predictions "
        "WHERE COALESCE(source_posted_at, timestamp) IS NOT NULL"
    ).fetchone()
    total_rows = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    total_likes = conn.execute(
        "SELECT COALESCE(SUM(source_likes), 0) FROM predictions"
    ).fetchone()[0]
    n_with_likes = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE source_likes IS NOT NULL"
    ).fetchone()[0]
finally:
    conn.close()

if bounds is None or bounds["lo"] is None:
    st.warning(
        "predictions.db has no rows with timestamps. Run some inferences or "
        "seed demo data: `python analytics_utils.py --seed-demo`"
    )
    st.stop()

lo_date = datetime.fromisoformat(bounds["lo"]).date()
hi_date = datetime.fromisoformat(bounds["hi"]).date()

with st.container(border=True):
    fc1, fc2, fc3, fc4 = st.columns([1.2, 1.2, 1, 1])
    with fc1:
        start_date = st.date_input("Date range — start",
                                    value=lo_date, min_value=lo_date,
                                    max_value=hi_date, key="bi_start")
    with fc2:
        end_date = st.date_input("Date range — end",
                                  value=hi_date, min_value=lo_date,
                                  max_value=hi_date, key="bi_end")
    with fc3:
        granularity = st.selectbox("Granularity", ["Daily", "Weekly"],
                                     index=0, key="bi_granularity")
    with fc4:
        st.markdown(" ")
        st.markdown(" ")
        if st.button("↻  Refresh data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

start_str = start_date.isoformat()
end_str   = end_date.isoformat()


# =============================================================================
# KPI ROW — high-level summary for execs
# =============================================================================
intent_mix_df = cached_intent_mix(DB_PATH, fp, start_str, end_str)
window_total = int(intent_mix_df["n"].sum()) if not intent_mix_df.empty else 0
window_auto  = int(intent_mix_df.loc[intent_mix_df["status"]=="AUTO", "n"].sum()) if not intent_mix_df.empty else 0
window_hitl  = int(intent_mix_df.loc[intent_mix_df["status"]=="HITL_REQUIRED", "n"].sum()) if not intent_mix_df.empty else 0
avg_conf = float(
    (intent_mix_df["n"] * intent_mix_df["avg_confidence"]).sum() / window_total
) if window_total else 0.0

# Dominant intent
if not intent_mix_df.empty:
    by_intent = intent_mix_df.groupby("intent")["n"].sum().sort_values(ascending=False)
    dominant_intent = by_intent.index[0]
    dominant_share = 100 * by_intent.iloc[0] / window_total
else:
    dominant_intent = "—"
    dominant_share = 0.0

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card blue">
            <div class="kpi-label">VOLUME IN WINDOW</div>
            <div class="kpi-value">{window_total:,}</div>
            <div class="kpi-sub">{start_str} → {end_str} · {total_rows:,} total in DB</div>
        </div>
        <div class="kpi-card yellow">
            <div class="kpi-label">AVG CONFIDENCE</div>
            <div class="kpi-value">{avg_conf:.2f}<span class="kpi-unit">/ 1.00</span></div>
            <div class="kpi-sub">Volume-weighted average across all intents.</div>
        </div>
        <div class="kpi-card pink">
            <div class="kpi-label">HITL RATE</div>
            <div class="kpi-value">{(100*window_hitl/window_total if window_total else 0):.0f}<span class="kpi-unit">%</span></div>
            <div class="kpi-sub">{window_hitl:,} of {window_total:,} routed to human review.</div>
        </div>
        <div class="kpi-card emerald">
            <div class="kpi-label">DOMINANT INTENT</div>
            <div class="kpi-value">{dominant_share:.0f}<span class="kpi-unit">%</span></div>
            <div class="kpi-sub">{dominant_intent} leads the window.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# TREND CHART (full-width)
# =============================================================================
with st.container(border=True):
    st.markdown('<div class="panel-title">Sentiment trend</div>',
                unsafe_allow_html=True)
    st.markdown(
        f'<div class="panel-subtitle">'
        f'Average model confidence per {granularity.lower()} bucket. '
        f'Used here as a sentiment proxy — the engine consumes upstream '
        f'sentiment_score as a feature and emits confidence as the calibration signal.'
        f'</div>',
        unsafe_allow_html=True,
    )

    if granularity == "Daily":
        trend_df = cached_daily_sentiment(DB_PATH, fp, start_str, end_str)
        x_col = "day"
    else:
        trend_df = cached_weekly_sentiment(DB_PATH, fp, start_str, end_str)
        x_col = "week_start"

    if trend_df.empty:
        st.info("No predictions in the selected window.")
    else:
        # Albayan palette: pastel blue, red, amber, emerald — one per intent
        intent_palette = {
            "Praise":      "#2563eb",
            "Complaint":   "#dc2626",
            "Inquiry":     "#d97706",
            "Job_Request": "#047857",
            "UNKNOWN":     "#94a3b8",
        }
        line = px.line(
            trend_df, x=x_col, y="avg_confidence",
            color="intent",
            color_discrete_map=intent_palette,
            markers=True,
            hover_data={"n": True, "avg_confidence": ":.4f", "intent": False},
        )
        line.update_traces(line=dict(width=2.5), marker=dict(size=8))
        line.update_layout(**_albayan_plotly(), height=360,
                            xaxis=dict(title="", gridcolor="#e2e8f0"),
                            yaxis=dict(title="avg confidence",
                                       gridcolor="#e2e8f0",
                                       range=[0, 1.05]),
                            legend=dict(orientation="h", yanchor="bottom",
                                         y=1.02, xanchor="left", x=0,
                                         font=dict(size=12), title=""))
        line.add_hline(
            y=0.70,
            line=dict(color="#0f766e", width=1, dash="dash"),
            annotation_text="routing threshold 0.70",
            annotation_position="bottom right",
            annotation_font=dict(size=11, color="#0f766e"),
        )
        st.plotly_chart(line, use_container_width=True,
                         config={"displayModeBar": False})


# =============================================================================
# LIKE-WEIGHTED SCATTER (Q4: bigger circles = more likes, X = posted_at)
# Only renders if the DB has engagement metadata.
# =============================================================================
if n_with_likes > 0:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Engagement scatter</div>',
                    unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-subtitle">'
            'Each circle is one comment. X-axis = post date (real). '
            'Size = like count (square-root scaled so a 30k-like comment '
            'doesn\'t swallow the chart). Color = predicted intent. '
            'Hover any circle to see the masked text.'
            '</div>',
            unsafe_allow_html=True,
        )
        conn_sc = open_db_readonly(Path(DB_PATH))
        try:
            scatter_df = pd.read_sql_query(
                """
                SELECT  id,
                        source_posted_at  AS posted_at,
                        source_likes      AS likes,
                        predicted_intent  AS intent,
                        confidence,
                        status,
                        source_author     AS author,
                        masked_text       AS text
                FROM    predictions
                WHERE   source_likes IS NOT NULL
                  AND   source_posted_at IS NOT NULL
                ORDER  BY source_likes DESC;
                """,
                conn_sc,
                parse_dates=["posted_at"],
            )
        finally:
            conn_sc.close()

        # Date-range filter from the top of the dashboard
        if not scatter_df.empty:
            mask = (
                (scatter_df["posted_at"].dt.date >= start_date) &
                (scatter_df["posted_at"].dt.date <= end_date)
            )
            scatter_df = scatter_df[mask]

        if scatter_df.empty:
            st.info("No engagement data in the selected window.")
        else:
            # Truncate text for hover readability
            scatter_df["text"] = scatter_df["text"].fillna("").str.slice(0, 70)
            # sqrt scaling so a few viral comments don't dominate; keep zero-
            # like rows visible with a floor of 1 before the sqrt.
            scatter_df["size_marker"] = (scatter_df["likes"].fillna(0) + 1) ** 0.5

            scatter = px.scatter(
                scatter_df,
                x="posted_at", y="likes",
                size="size_marker",
                size_max=60,
                color="intent",
                color_discrete_map={
                    "Praise":      "#2563eb",
                    "Complaint":   "#dc2626",
                    "Inquiry":     "#d97706",
                    "Job_Request": "#047857",
                    "UNKNOWN":     "#94a3b8",
                },
                hover_data={
                    "posted_at": True,
                    "likes":     ":,",
                    "intent":    True,
                    "author":    True,
                    "confidence": ":.2f",
                    "status":    True,
                    "text":      True,
                    "size_marker": False,
                },
            )
            scatter.update_traces(
                marker=dict(opacity=0.7, line=dict(width=0.5, color="white")),
            )
            scatter.update_layout(
                **_albayan_plotly(),
                height=420,
                xaxis=dict(title="post date", gridcolor="#e2e8f0"),
                yaxis=dict(title="likes", gridcolor="#e2e8f0",
                           type="log" if scatter_df["likes"].max() > 100 else "linear"),
                legend=dict(orientation="h", yanchor="bottom",
                             y=1.02, xanchor="left", x=0, title=""),
            )
            st.plotly_chart(scatter, use_container_width=True,
                             config={"displayModeBar": False})


# =============================================================================
# INTENT MIX (sunburst) + DIALECT KEYWORDS (table)  — side by side
# =============================================================================
col_l, col_r = st.columns([1, 1.1])

with col_l, st.container(border=True):
    st.markdown('<div class="panel-title">Intent distribution</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-subtitle">'
        'Volume of each intent, split by routing status (AUTO vs HITL).'
        '</div>',
        unsafe_allow_html=True,
    )

    if intent_mix_df.empty:
        st.info("No data.")
    else:
        sunburst_df = intent_mix_df.copy()
        # Plotly's sunburst wants parent/labels columns
        sunburst = px.sunburst(
            sunburst_df,
            path=["intent", "status"],
            values="n",
            color="intent",
            color_discrete_map={
                "Praise":      "#bfdbfe",
                "Complaint":   "#fecaca",
                "Inquiry":     "#fde68a",
                "Job_Request": "#a7f3d0",
                "UNKNOWN":     "#cbd5e1",
            },
        )
        sunburst.update_traces(
            textinfo="label+percent entry",
            insidetextorientation="auto",
        )
        # Override margin via dict spread (avoid double-passing the kwarg)
        layout = _albayan_plotly()
        layout["margin"] = dict(l=10, r=10, t=10, b=10)
        sunburst.update_layout(**layout, height=420)
        st.plotly_chart(sunburst, use_container_width=True,
                         config={"displayModeBar": False})


with col_r, st.container(border=True):
    st.markdown('<div class="panel-title">Dialect &amp; keyword insights</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-subtitle">'
        'Top TF-IDF keywords per intent (Arabic + English), computed over '
        '<code>masked_text</code>. Region tracking is not yet in the schema — '
        'these are intent-grouped, not region-grouped. See caveat in the report.'
        '</div>',
        unsafe_allow_html=True,
    )

    kw_df = cached_dialect_keywords(DB_PATH, fp, n_per_intent=8)
    if kw_df.empty:
        st.info("Not enough data per intent to compute keywords. "
                 "Aim for ≥5 predictions per intent.")
    else:
        # Pivot to side-by-side columns per intent
        wide = (kw_df.assign(display=lambda d: d["keyword"] + "  (" + d["score"].round(2).astype(str) + ")")
                       .pivot(index="rank", columns="intent", values="display")
                       .fillna("—"))
        st.dataframe(wide, use_container_width=True, height=380)

    # Per-intent top-liked comments — sub-panel inside the keywords container.
    # Only renders if at least some rows have engagement metadata.
    if n_with_likes > 0:
        st.markdown(
            '<div class="panel-subtitle" style="margin-top:18px;">'
            'Most-liked comment per intent (masked text). Surfaces what '
            'drove engagement, intent-by-intent.'
            '</div>',
            unsafe_allow_html=True,
        )
        conn_pi = open_db_readonly(Path(DB_PATH))
        try:
            # Top 1 per intent — window function would be cleaner but SQLite
            # support varies; this correlated-subquery form works everywhere.
            per_intent_top = pd.read_sql_query(
                """
                SELECT  p.predicted_intent AS intent,
                        p.source_likes     AS likes,
                        p.source_posted_at AS posted_at,
                        p.source_author    AS author,
                        p.masked_text      AS text
                FROM    predictions p
                WHERE   p.source_likes = (
                            SELECT MAX(p2.source_likes)
                            FROM   predictions p2
                            WHERE  p2.predicted_intent = p.predicted_intent
                              AND  p2.source_likes IS NOT NULL
                        )
                GROUP   BY p.predicted_intent
                ORDER   BY p.source_likes DESC;
                """,
                conn_pi,
            )
        finally:
            conn_pi.close()

        if per_intent_top.empty:
            st.info("No engagement data for intents yet.")
        else:
            per_intent_top["text"] = per_intent_top["text"].fillna("").str.slice(0, 60)
            per_intent_top["posted_at"] = per_intent_top["posted_at"].astype(str).str.slice(0, 10)
            styled_pi = per_intent_top.style.format({"likes": "{:,}"})
            st.dataframe(styled_pi, use_container_width=True,
                          hide_index=True, height=170)

    with st.expander("SQL-only view (frequency + PII presence per intent)"):
        sql_df = fetch_dialect_keywords_sql(open_db_readonly(Path(DB_PATH)))
        st.dataframe(sql_df, use_container_width=True, hide_index=True)


# =============================================================================
# TOP ENGAGEMENT PANEL (only renders if the DB has source_likes data)
# =============================================================================
if n_with_likes > 0:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Top engagement</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="panel-subtitle">'
            f'Most-liked comments in the window. PII-masked text. '
            f'{n_with_likes:,} of {total_rows:,} rows have engagement metadata.'
            f'</div>',
            unsafe_allow_html=True,
        )
        # Pull top-N most-liked rows, masked text only, joined with the engine's
        # intent prediction. Independent of the filter bar because executive
        # users typically want to see "what blew up" regardless of date range.
        conn_top = open_db_readonly(Path(DB_PATH))
        try:
            top_df = pd.read_sql_query(
                """
                SELECT  source_likes      AS likes,
                        source_posted_at  AS posted_at,
                        source_author     AS author,
                        predicted_intent  AS intent,
                        status,
                        ROUND(confidence, 3) AS confidence,
                        masked_text       AS text
                FROM    predictions
                WHERE   source_likes IS NOT NULL
                ORDER  BY source_likes DESC
                LIMIT 15;
                """,
                conn_top,
            )
        finally:
            conn_top.close()

        if top_df.empty:
            st.info("No engagement data yet.")
        else:
            # Truncate text for display readability
            top_df["text"] = top_df["text"].fillna("").str.slice(0, 80)
            top_df["posted_at"] = top_df["posted_at"].astype(str).str.slice(0, 10)
            # Format likes with thousands separators via styling
            styled = top_df.style.format({"likes": "{:,}", "confidence": "{:.3f}"})
            st.dataframe(styled, use_container_width=True,
                          hide_index=True, height=420)


# =============================================================================
# ACTIVE LEARNING PANEL
# =============================================================================
with st.container(border=True):
    st.markdown('<div class="panel-title">Active learning — HITL queue</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-subtitle">'
        'HITL predictions awaiting review. Mark a row VERIFIED to send it '
        'into the next training cycle, REJECTED to flag a model error. '
        'Reviews are written to <code>human_reviews</code>; '
        '<code>export_for_retraining.py</code> extracts them as CSV.'
        '</div>',
        unsafe_allow_html=True,
    )

    queue_df = cached_hitl_for_review(DB_PATH, fp, limit=30)

    if queue_df.empty:
        st.success("Queue is empty — no HITL predictions awaiting first review.")
    else:
        # Show the queue, masked_text only
        queue_view = pd.DataFrame({
            "id":          queue_df["id"],
            "ts":          queue_df["timestamp"].astype(str).str.slice(0, 16),
            "masked_text": queue_df["masked_text"].fillna("").str.slice(0, 80),
            "intent":      queue_df["predicted_intent"],
            "conf":        queue_df["confidence"].round(3),
            "last_review": queue_df["last_review"].fillna("—"),
        })
        st.dataframe(queue_view, use_container_width=True, height=240, hide_index=True)

        review_cols = st.columns([1.3, 1.3, 1.5, 1.2, 1.5])
        with review_cols[0]:
            review_id = st.number_input(
                "Prediction ID", min_value=1,
                value=int(queue_df["id"].iloc[0]),
                step=1, key="bi_review_id",
            )
        with review_cols[1]:
            verdict = st.selectbox("Verdict",
                                     ["VERIFIED", "REJECTED", "DEFERRED"],
                                     key="bi_verdict")
        with review_cols[2]:
            corrected = st.text_input(
                "Corrected label (optional)",
                value="", key="bi_corrected",
                help="Leave blank to keep the model's predicted_intent.",
            )
        with review_cols[3]:
            reviewer = st.text_input("Reviewer", value="operator",
                                      key="bi_reviewer")
        with review_cols[4]:
            st.markdown(" ")
            st.markdown(" ")
            submit = st.button("✓  Submit review", use_container_width=True)

        if submit:
            try:
                conn = open_db_readwrite(Path(DB_PATH))
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO human_reviews
                        (prediction_id, reviewer, human_status, corrected_label,
                         notes, reviewed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(review_id),
                        reviewer or None,
                        verdict,
                        corrected.strip() or None,
                        f"submitted via BI dashboard at {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
                conn.execute("COMMIT;")
                conn.close()
                st.success(
                    f"✓ Recorded {verdict} for prediction {review_id} "
                    f"(reviewer: {reviewer}). Run "
                    f"`python export_for_retraining.py` to export verified rows."
                )
                st.cache_data.clear()
            except sqlite3.Error as e:
                st.error(f"Failed to record review: {e}")

    # Bottom-of-panel: refresh helper
    with st.expander("⚙  Operator tools"):
        ot_l, ot_r = st.columns(2)
        with ot_l:
            if st.button("Refresh daily_summary table", use_container_width=True):
                n = refresh_summary_tables(Path(DB_PATH))
                st.success(f"daily_summary materialized: {n} rows")
        with ot_r:
            st.markdown(
                "**CLI shortcuts:**\n\n"
                "```\n"
                "python export_for_retraining.py            # verified-only\n"
                "python export_for_retraining.py --include-rejected\n"
                "python analytics_utils.py --refresh-summary\n"
                "```"
            )


# =============================================================================
# FOOTER
# =============================================================================
st.markdown(
    f"""
    <div style="margin-top:40px; padding-top:20px; border-top:1px solid var(--border);
                display:flex; justify-content:space-between;
                font-size:12px; color:var(--text-mute);">
        <span>Intent Engine v{ENGINE_VERSION} · Phase 6 BI · SQLite analytics · PII-masked</span>
        <span class="rtl">لوحة الأعمال التنفيذيّة · تحليلات SQLite · إخفاء البيانات الشخصيّة</span>
    </div>
    """,
    unsafe_allow_html=True,
)
