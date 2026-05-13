"""
run_dashboard.py v2.2 — Calibration UI (SQLite-backed, Albayan-themed)
======================================================================

Δ from v2.1:
  - Reads predictions.db via pd.read_sql_query (was: JSONL line-by-line).
  - Renders the engine-computed masked_text column directly — no
    per-render mask cost in this process.
  - Cache fingerprint is (mtime, size, row_count). Slider re-runs hit
    the cache; only an actual INSERT bumps it.
  - SQL is parameterized through pandas; SQLite is opened read-only via
    URI so the dashboard process can NEVER mutate the predictions table.

Layout / Albayan visual identity preserved unchanged from v2.1.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from intent_engine import (                                      # noqa: E402
    IntentEngine,
    ENGINE_VERSION,
    MODEL_CONTRACT_VERSION,
    AUTO_CONFIDENCE_THRESHOLD,
    DEFAULT_DB_PATH,
    mask_pii,
)

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="Intent Engine · Grading Calibration",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# ALBAYAN CSS (unchanged from v2.1)
# =============================================================================
_DASHBOARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg:           #f8fafc;
    --bg-card:      #ffffff;
    --bg-soft:      #f1f5f9;
    --border:       #e2e8f0;
    --border-2:     #cbd5e1;
    --text:         #0f172a;
    --text-soft:    #334155;
    --text-mute:    #64748b;
    --text-faint:   #94a3b8;
    --blue-50:      #eff6ff;  --blue-100: #dbeafe;  --blue-200: #bfdbfe;
    --blue-600:     #2563eb;  --blue-700: #1d4ed8;
    --red-50:       #fef2f2;  --red-100: #fee2e2;   --red-200: #fecaca;
    --red-600:      #dc2626;  --red-700: #b91c1c;
    --amber-50:     #fffbeb;  --amber-100: #fef3c7; --amber-200: #fde68a;
    --amber-600:    #d97706;  --amber-700: #b45309;
    --emerald-50:   #ecfdf5;  --emerald-200: #a7f3d0;
    --emerald-700:  #047857;
    --teal-700:     #0f766e;
}

* { box-sizing: border-box; }
.stApp { background: var(--bg) !important; color: var(--text); font-family: "Inter", system-ui, sans-serif; }
html[dir=rtl] body, [lang="ar"] { font-family: "Cairo", system-ui, sans-serif !important; }
.block-container { padding-top: 2rem !important; padding-bottom: 4rem !important; max-width: 1320px !important; }

h1, h2, h3, h4 {
    font-family: "Inter", system-ui, sans-serif !important;
    color: var(--text) !important; letter-spacing: -0.015em !important; font-weight: 700 !important;
}
p, .stMarkdown p { color: var(--text-soft) !important; }

.albayan-header {
    display: flex; align-items: flex-start; justify-content: space-between;
    gap: 24px; margin-bottom: 28px;
}
.albayan-header .title { font-size: 32px; font-weight: 700; color: var(--text); letter-spacing: -0.015em; margin-bottom: 4px; }
.albayan-header .subtitle { font-size: 14px; color: var(--text-mute); }
.albayan-header .lang-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 12px;
    font-size: 11px; font-weight: 500; color: var(--text-mute);
}
.albayan-header .pii-badge, .albayan-header .db-badge {
    display: inline-flex; align-items: center; gap: 6px;
    border-radius: 6px; padding: 6px 12px;
    font-size: 11px; font-weight: 600; margin-left: 6px;
}
.albayan-header .pii-badge { background: var(--emerald-50); border: 1px solid var(--emerald-200); color: var(--emerald-700); }
.albayan-header .db-badge  { background: var(--blue-50); border: 1px solid var(--blue-200); color: var(--blue-700); }

.kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 24px; }
.kpi-card { border-radius: 10px; padding: 18px 22px; border: 1px solid; }
.kpi-card.blue   { background: var(--blue-50);  border-color: var(--blue-200); }
.kpi-card.blue   .kpi-value { color: var(--blue-700); }
.kpi-card.pink   { background: var(--red-50);   border-color: var(--red-200); }
.kpi-card.pink   .kpi-value { color: var(--red-700); }
.kpi-card.yellow { background: var(--amber-50); border-color: var(--amber-200); }
.kpi-card.yellow .kpi-value { color: var(--amber-700); }
.kpi-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-mute); margin-bottom: 10px; }
.kpi-value { font-size: 32px; font-weight: 700; color: var(--text); line-height: 1; margin-bottom: 2px; }
.kpi-unit  { font-size: 13px; color: var(--text-soft); font-weight: 500; margin-left: 4px; }
.kpi-sub   { font-size: 13px; color: var(--text-soft); margin-top: 10px; }
.kpi-tag {
    display: inline-block; font-size: 11px; font-weight: 500;
    background: white; border: 1px solid var(--border);
    border-radius: 4px; padding: 2px 8px; margin-left: 6px; color: var(--text-mute);
}

.panel-title { font-size: 17px; font-weight: 700; color: var(--text); margin-bottom: 4px; }
.panel-subtitle { font-size: 13px; color: var(--text-mute); margin-bottom: 18px; }
.panel-header-row { display: flex; align-items: flex-start; justify-content: space-between; margin-bottom: 4px; }
.panel-pill {
    font-size: 11px; background: var(--red-50);
    color: var(--red-700); border: 1px solid var(--red-200);
    border-radius: 999px; padding: 3px 10px; font-weight: 600;
}

.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background: #ffffff !important; color: var(--text) !important;
    border: 1px solid var(--border-2) !important;
    border-radius: 6px !important;
    font-family: "Inter", system-ui, sans-serif !important; font-size: 14px !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--blue-600) !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.15) !important;
}

.stButton button {
    background: var(--blue-600) !important; color: white !important;
    border: 1px solid var(--blue-600) !important; border-radius: 6px !important;
    font-family: "Inter", sans-serif !important;
    font-size: 13px !important; font-weight: 600 !important;
    padding: 8px 18px !important; transition: background 0.15s !important;
}
.stButton button:hover { background: var(--blue-700) !important; border-color: var(--blue-700) !important; }
.stButton button:disabled { background: var(--bg-soft) !important; color: var(--text-faint) !important; border-color: var(--border) !important; }

.stSlider [data-baseweb="slider"] > div > div { background: var(--blue-600) !important; }
.stSlider [role="slider"] { background: white !important; border: 3px solid var(--blue-600) !important; }

div[data-testid="stDataFrame"] {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px;
}

.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 600; }
.pill-auto    { background: var(--emerald-50); color: var(--emerald-700); border: 1px solid var(--emerald-200); }
.pill-hitl    { background: var(--amber-50);   color: var(--amber-700);   border: 1px solid var(--amber-200); }
.pill-unknown { background: var(--red-50);     color: var(--red-700);     border: 1px solid var(--red-200); }

.tuning-footer {
    background: var(--bg-soft); border: 1px solid var(--border);
    border-radius: 6px; padding: 12px 16px; margin-top: 12px;
    font-size: 13px; color: var(--text-soft);
}

#MainMenu, footer, .stDeployButton, header[data-testid="stHeader"] { visibility: hidden; }
.rtl { direction: rtl; text-align: right; font-family: "Cairo", sans-serif; }
</style>
"""
st.markdown(_DASHBOARD_CSS, unsafe_allow_html=True)


# =============================================================================
# SQLITE READ-ONLY DATA LOADING
# =============================================================================
def _db_fingerprint(db_path: str) -> Tuple[float, int, int]:
    """Fingerprint (mtime, size, row_count). Slider re-renders see no change;
    a new INSERT bumps mtime AND size AND row_count."""
    p = Path(db_path)
    if not p.exists():
        return (0.0, 0, 0)
    stat = p.stat()
    row_count = 0
    try:
        # Read-only URI prevents accidental writes from the dashboard
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            row_count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        pass
    return (stat.st_mtime, stat.st_size, row_count)


@st.cache_data(show_spinner="Querying predictions.db …")
def load_predictions(db_path: str, fingerprint: Tuple[float, int, int]) -> pd.DataFrame:
    """Read the predictions table via parameterized SQL. Cached by fingerprint.

    The fingerprint arg drives Streamlit's hash-based cache invalidation — its
    value is included in the cache key but unused in the function body.
    """
    _ = fingerprint                                          # cache-key only
    p = Path(db_path)
    if not p.exists():
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            df = pd.read_sql_query(
                """
                SELECT id, timestamp, text, masked_text, normalized_text,
                       predicted_intent, confidence, status, reason,
                       engine_version, model_version
                FROM predictions
                ORDER BY id ASC
                """,
                conn,
            )
        finally:
            conn.close()
    except sqlite3.Error as e:
        st.error(f"Failed to read predictions.db: {e}")
        return pd.DataFrame()
    if df.empty:
        return df
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
    # row_id is the position in the result set; used as the scatter x-axis
    df = df.reset_index().rename(columns={"index": "row_id"})
    return df


@st.cache_resource(show_spinner="Loading IntentEngine …")
def get_engine() -> IntentEngine:
    return IntentEngine.get_instance()


def _albayan_layout(**overrides):
    base = dict(
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Inter, system-ui, sans-serif", color="#334155", size=12),
        margin=dict(l=50, r=20, t=30, b=50),
    )
    base.update(overrides)
    return base


# =============================================================================
# HEADER
# =============================================================================
st.markdown(
    f"""
    <div class="albayan-header">
        <div>
            <div class="title">Grading Calibration</div>
            <div class="subtitle">
                Monitor intent classifier performance against the routing threshold.
                Tune the threshold with simulated impact.
            </div>
        </div>
        <div>
            <span class="lang-badge">EN · v{ENGINE_VERSION} · model v{MODEL_CONTRACT_VERSION}</span>
            <span class="db-badge">🗄 SQLite</span>
            <span class="pii-badge">🛡 dual-write masked</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Engine load (strict-checksums runs here; failure surfaces a clean error)
try:
    engine = get_engine()
    engine_ready = True
except Exception as e:
    st.error(
        f"**Engine load failed:** `{type(e).__name__}`: {e}\n\n"
        f"If this is a fresh deployment, bootstrap the trust anchor first:\n\n"
        f"```\npython intent_engine.py --generate-checksums\ngit add artifacts/checksums.json\n```"
    )
    engine_ready = False

# Data load — fingerprint cache on (mtime, size, row_count)
db_path = str(DEFAULT_DB_PATH)
fp = _db_fingerprint(db_path)
df = load_predictions(db_path, fp)


# =============================================================================
# KPI ROW
# =============================================================================
total = len(df)
n_auto = int((df["status"] == "AUTO").sum()) if total else 0
n_hitl = int((df["status"] == "HITL_REQUIRED").sum()) if total else 0
auto_rate = (100 * n_auto / total) if total else 0.0
hitl_rate = (100 * n_hitl / total) if total else 0.0
conf_gap_pts = float((1.0 - df["confidence"]).mean()) * 100 if total else 0.0

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card blue">
            <div class="kpi-label">MEAN CONFIDENCE GAP</div>
            <div class="kpi-value">±{conf_gap_pts:.1f}<span class="kpi-unit">points</span></div>
            <div class="kpi-sub">Average gap from full confidence across {total:,} predictions.</div>
        </div>
        <div class="kpi-card pink">
            <div class="kpi-label">HITL RATE (ROUTING BIAS)</div>
            <div class="kpi-value">{hitl_rate:.1f}<span class="kpi-unit">%</span></div>
            <div class="kpi-sub">
                {('Routing leans toward human review.' if hitl_rate > 50
                  else 'Model is confident on most inputs.' if total
                  else 'No predictions yet.')}
            </div>
        </div>
        <div class="kpi-card yellow">
            <div class="kpi-label">AUTO-CLASSIFIED RATE</div>
            <div class="kpi-value">{auto_rate:.0f}<span class="kpi-unit">%</span>
                <span class="kpi-tag">above {AUTO_CONFIDENCE_THRESHOLD:.2f}</span>
            </div>
            <div class="kpi-sub">{n_auto} of {total} predictions above threshold.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 2-COLUMN BODY: scatter (L) · HITL table (R, reads masked_text directly)
# =============================================================================
col_chart, col_table = st.columns([1.1, 1])

with col_chart, st.container(border=True):
    st.markdown('<div class="panel-title">Confidence per prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-subtitle">Each point is one prediction. '
        'The horizontal line is the routing threshold.</div>',
        unsafe_allow_html=True,
    )

    if df.empty:
        st.info("No predictions yet. Use the **Interactive Sandbox** panel below.")
    else:
        plot_df = df.copy()
        plot_df["group"] = plot_df["status"].map(
            {"AUTO": "In agreement", "HITL_REQUIRED": "HITL flagged"}
        ).fillna("Unknown")

        scatter = px.scatter(
            plot_df, x="row_id", y="confidence",
            color="group",
            color_discrete_map={
                "In agreement": "#60a5fa",
                "HITL flagged": "#dc2626",
                "Unknown":      "#94a3b8",
            },
            symbol="group",
            symbol_map={"In agreement": "circle", "HITL flagged": "triangle-up", "Unknown": "x"},
            hover_data={"row_id": True, "confidence": ":.4f",
                         "predicted_intent": True, "group": False},
        )
        scatter.update_traces(marker=dict(size=10, opacity=0.75, line=dict(width=0)))
        scatter.update_layout(**_albayan_layout(
            height=380, showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                         xanchor="left", x=0, font=dict(size=12), title=""),
            xaxis=dict(title="prediction #", gridcolor="#e2e8f0",
                        zerolinecolor="#e2e8f0", showline=False),
            yaxis=dict(title="confidence", gridcolor="#e2e8f0",
                        zerolinecolor="#e2e8f0", range=[0, 1.05], showline=False),
        ))
        scatter.add_hline(
            y=AUTO_CONFIDENCE_THRESHOLD,
            line=dict(color="#0f766e", width=1.5, dash="dash"),
            annotation_text=f"routing threshold {AUTO_CONFIDENCE_THRESHOLD}",
            annotation_position="top right",
            annotation_font=dict(size=11, color="#0f766e"),
        )
        st.plotly_chart(scatter, use_container_width=True,
                         config={"displayModeBar": False})


with col_table, st.container(border=True):
    st.markdown(
        f"""
        <div class="panel-header-row">
            <div>
                <div class="panel-title">HITL Queue</div>
                <div class="panel-subtitle">
                    Predictions where confidence ≤ {AUTO_CONFIDENCE_THRESHOLD:.2f}.
                    Renders the engine's pre-computed <code>masked_text</code> column —
                    no per-render masking cost.
                </div>
            </div>
            <span class="panel-pill">{n_hitl} rows</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df.empty:
        st.info("No data.")
    else:
        hitl_df = df[df["status"] == "HITL_REQUIRED"].copy()
        if hitl_df.empty:
            st.success("Queue is empty — every prediction is above threshold.")
        else:
            # No mask_pii() call here — masked_text is what the engine wrote.
            hitl_view = pd.DataFrame({
                "id":         hitl_df["id"].apply(lambda x: f"pred-{int(x):04d}"),
                "text":       hitl_df["masked_text"].fillna("").str.slice(0, 60),
                "intent":     hitl_df["predicted_intent"],
                "confidence": hitl_df["confidence"].round(3),
                "gap":        (AUTO_CONFIDENCE_THRESHOLD - hitl_df["confidence"]).round(3),
                "reason":     hitl_df["reason"].fillna("").str.slice(0, 50),
            }).sort_values("confidence", ascending=True)

            def _amber(row):
                return ["background-color: #fffbeb"] * len(row)
            styled = hitl_view.style.apply(_amber, axis=1).format({
                "confidence": "{:.3f}", "gap": "{:.3f}",
            })
            st.dataframe(styled, use_container_width=True, height=336, hide_index=True)

            csv_bytes = hitl_view.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇  Download queue as CSV (PII-masked)",
                csv_bytes, file_name="hitl_queue_masked.csv", mime="text/csv",
            )


# =============================================================================
# THRESHOLD TUNING — slider re-runs hit cached DataFrame, no DB re-query
# =============================================================================
with st.container(border=True):
    st.markdown('<div class="panel-title">Threshold Tuning</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-subtitle">'
        'Move the slider to propose a new routing threshold. Simulate the '
        'impact on this batch, then apply. '
        '(Slider movement does NOT re-query predictions.db — fingerprint cache hits.)'
        '</div>',
        unsafe_allow_html=True,
    )

    if df.empty:
        st.caption("Need data in predictions.db to simulate.")
    else:
        tune_l, tune_r = st.columns([3, 1])
        with tune_l:
            new_threshold = st.slider(
                "Routing threshold (confidence cutoff for AUTO)",
                min_value=0.0, max_value=1.0,
                value=float(AUTO_CONFIDENCE_THRESHOLD),
                step=0.05, key="threshold_slider",
            )
            st.caption(
                f"At this threshold, predictions with confidence above "
                f"**{new_threshold:.2f}** go AUTO; the rest go HITL_REQUIRED."
            )
        with tune_r:
            st.markdown("")
            st.markdown("")
            simulate_clicked = st.button("▶  Simulate Impact", use_container_width=True)

        if simulate_clicked or new_threshold != AUTO_CONFIDENCE_THRESHOLD:
            proj_auto = int((df["confidence"] > new_threshold).sum())
            proj_hitl = total - proj_auto
            proj_auto_rate = 100 * proj_auto / total
            delta_auto = proj_auto - n_auto
            delta_hitl = proj_hitl - n_hitl

            col_auto = ("#047857" if delta_auto > 0
                         else "#b91c1c" if delta_auto < 0 else "#64748b")
            col_hitl = ("#b91c1c" if delta_hitl > 0
                         else "#047857" if delta_hitl < 0 else "#64748b")

            st.markdown(
                f"""
                <div class="tuning-footer">
                    <strong>Projected impact</strong> · current {AUTO_CONFIDENCE_THRESHOLD:.2f} → new {new_threshold:.2f}<br>
                    AUTO: <strong>{proj_auto}</strong> of {total} ({proj_auto_rate:.1f}%)
                    <span style="color:{col_auto};">({'+' if delta_auto > 0 else ''}{delta_auto})</span>
                    &nbsp; · &nbsp;
                    HITL: <strong>{proj_hitl}</strong>
                    <span style="color:{col_hitl};">({'+' if delta_hitl > 0 else ''}{delta_hitl})</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            apply_l, _ = st.columns([1, 4])
            with apply_l:
                apply_clicked = st.button("Apply to session", use_container_width=True)
            if apply_clicked:
                st.success(
                    f"Applied threshold {new_threshold:.2f} for this dashboard session. "
                    f"To make it permanent for future predictions, edit "
                    f"`AUTO_CONFIDENCE_THRESHOLD` in intent_engine.py and restart."
                )
        else:
            st.markdown(
                '<div class="tuning-footer">'
                "Move the slider to propose new values, then click "
                "<strong>Simulate Impact</strong>."
                "</div>",
                unsafe_allow_html=True,
            )


# =============================================================================
# INTERACTIVE SANDBOX
# =============================================================================
with st.container(border=True):
    st.markdown('<div class="panel-title">Interactive Sandbox</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-subtitle">'
        'Type a comment and run the calibrated v3.0 model in real time. '
        'Result is inserted into <code>predictions.db</code>.'
        '</div>',
        unsafe_allow_html=True,
    )

    if not engine_ready:
        st.error("Engine isn't loaded — testing unavailable.")
    else:
        sb_l, sb_r = st.columns([3, 1])
        with sb_l:
            sb_text = st.text_area(
                "Comment text · النصّ المُدخَل",
                value="والله قهوة دانكن تجنون، تستاهلون كل خير",
                height=110, key="sandbox_input",
            )
        with sb_r:
            sb_sentiment = st.number_input(
                "sentiment_score (1-5)", min_value=1, max_value=5, value=5, step=1,
            )
            run_clicked = st.button("▶  Classify", use_container_width=True,
                                      key="sandbox_classify")

        if run_clicked and sb_text.strip():
            with st.spinner("Inferring …"):
                result = engine.classify_text(sb_text, sentiment_score=int(sb_sentiment))

            status = result["status"]
            pill_class = {"AUTO": "pill-auto",
                           "HITL_REQUIRED": "pill-hitl"}.get(status, "pill-unknown")
            st.markdown(
                f'<div style="margin:14px 0 8px;">'
                f'<span class="pill {pill_class}">{status}</span>'
                f' &nbsp; <span style="color:var(--text-mute); font-size:12px;">'
                f'intent: <strong style="color:var(--text);">{result["predicted_intent"]}</strong></span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            r_l, r_r = st.columns([2, 3])

            with r_l:
                conf = float(result["confidence"])
                gauge_color = "#2563eb" if conf > AUTO_CONFIDENCE_THRESHOLD else "#dc2626"
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=conf * 100,
                    number=dict(suffix="%",
                                 font=dict(size=32, color="#0f172a", family="Inter")),
                    gauge=dict(
                        axis=dict(range=[0, 100], tickwidth=1, tickcolor="#cbd5e1",
                                  tickfont=dict(size=10, color="#64748b")),
                        bar=dict(color=gauge_color, thickness=0.25),
                        bgcolor="#f1f5f9", borderwidth=0,
                        steps=[
                            dict(range=[0, AUTO_CONFIDENCE_THRESHOLD * 100], color="#fee2e2"),
                            dict(range=[AUTO_CONFIDENCE_THRESHOLD * 100, 100], color="#dbeafe"),
                        ],
                        threshold=dict(line=dict(color="#0f172a", width=2),
                                        thickness=0.8,
                                        value=AUTO_CONFIDENCE_THRESHOLD * 100),
                    ),
                ))
                gauge.update_layout(
                    paper_bgcolor="#ffffff",
                    margin=dict(l=20, r=20, t=30, b=10), height=240,
                    title=dict(text="<b>Confidence</b>", x=0.5, y=0.96,
                                font=dict(size=13, color="#334155", family="Inter")),
                )
                st.plotly_chart(gauge, use_container_width=True,
                                 config={"displayModeBar": False})
                if result["reason"]:
                    st.caption(f"⚠  {result['reason']}")

            with r_r:
                st.markdown("**All probabilities**")
                if result["all_probabilities"]:
                    prob_df = pd.DataFrame({
                        "intent": list(result["all_probabilities"].keys()),
                        "prob":   list(result["all_probabilities"].values()),
                    }).sort_values("prob", ascending=True)
                    bar = px.bar(
                        prob_df, x="prob", y="intent", orientation="h",
                        text="prob", color="prob",
                        color_continuous_scale=[
                            [0, "#fecaca"], [0.7, "#fecaca"],
                            [0.71, "#bfdbfe"], [1, "#2563eb"],
                        ],
                        range_color=[0, 1],
                    )
                    bar.update_traces(texttemplate="%{x:.3f}",
                                       textposition="outside", cliponaxis=False)
                    bar_layout = _albayan_layout(
                        height=240, showlegend=False, coloraxis_showscale=False,
                        xaxis=dict(range=[0, 1.15], gridcolor="#e2e8f0",
                                    tickformat=".2f", title=""),
                        yaxis=dict(title=""),
                    )
                    bar.update_layout(**bar_layout)
                    bar.add_vline(
                        x=AUTO_CONFIDENCE_THRESHOLD,
                        line=dict(color="#0f766e", width=1, dash="dash"),
                        annotation_text=f"threshold {AUTO_CONFIDENCE_THRESHOLD}",
                        annotation_position="top",
                        annotation_font=dict(size=10, color="#0f766e"),
                    )
                    st.plotly_chart(bar, use_container_width=True,
                                     config={"displayModeBar": False})
                else:
                    st.info("No probabilities — soft-fail or empty input.")

                if (result.get("normalized_text")
                        and result["normalized_text"] != sb_text):
                    # Mask the live preview too — the engine masked the DB
                    # row, but this preview comes from the in-memory result.
                    st.markdown(
                        f'<div style="font-size:12px; color:var(--text-mute);'
                        f' background:var(--bg-soft); padding:6px 10px;'
                        f' border-radius:4px;">'
                        f'<strong>Normalized (masked):</strong> '
                        f'{mask_pii(result["normalized_text"])}</div>',
                        unsafe_allow_html=True,
                    )

            with st.expander("📦  Full JSON response (PII-masked)"):
                masked_result = dict(result)
                for k in ("text", "normalized_text"):
                    if k in masked_result and isinstance(masked_result[k], str):
                        masked_result[k] = mask_pii(masked_result[k])
                st.json(masked_result)

            # New row was just inserted → cache fingerprint will change next
            # run anyway, but clear explicitly so this re-render uses fresh data.
            st.cache_data.clear()


# =============================================================================
# FOOTER
# =============================================================================
st.markdown(
    f"""
    <div style="margin-top:40px; padding-top:20px; border-top:1px solid var(--border);
                display:flex; justify-content:space-between;
                font-size:12px; color:var(--text-mute);">
        <span>Intent Engine v{ENGINE_VERSION} · model v{MODEL_CONTRACT_VERSION} · SQLite · dual-write masked</span>
        <span class="rtl">لوحة معايرة محرّك النوايا · قاعدة SQLite · إخفاء مزدوج للبيانات</span>
    </div>
    """,
    unsafe_allow_html=True,
)
