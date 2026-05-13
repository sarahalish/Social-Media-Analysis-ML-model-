"""
comment_intelligence.py — v1.1
==============================
The 'Intelligence Core' annotation layer for Dunkin' KSA TikTok comments.

UPGRADES IN v1.1 (over v1.0)
----------------------------
[1] Regex-based LLM-prose hardening
        `parse_llm_output()` now extracts the JSON block with a compiled
        regex (`_LLM_JSON_OBJECT_RE`) that grabs from the first `{` to
        the last `}`. Conversational preamble / postamble emitted by
        Hugging Face instruction models is ignored.

[2] Multi-intent priority resolution
        `_classify_intent()` no longer stops at the first match. It scans
        EVERY applicable intent label, then picks the winner by an
        explicit business-priority order (`INTENT_PRIORITY`):
            Sarcasm > Complaint > Job_Request > Suggestion > Inquiry > Praise
        When more than one label matches, the comment_id is added to
        the analyzer's internal `_mixed_intent_ids` side-channel —
        retrievable via `analyzer.mixed_intent_ids()`. The output schema
        is UNCHANGED.

[3] Batch chunking (memory guard)
        `analyze_batch()` now processes the DataFrame in chunks of
        `chunk_size` (default 10) when an LLM backend is configured.
        Between chunks, `gc.collect()` is called to bound memory and
        respect Hugging Face context-window limits. Rule-based path is
        single-pass (no benefit). Optional `progress_callback(done, total)`
        for incremental progress reporting.

The output JSON schema is byte-identical to v1.0 — the Dashboard contract
is preserved.

PIPELINE PLACEMENT
------------------
This module REPLACES the generic 'annotate' stage. It IS the annotation layer.

    01 Scrape  →  02 Scrub (v3)  →  03 INTELLIGENCE CORE  →  04 Train  →  05 Infer
                                       ↑↑↑ this module

INPUT  : DataFrame of cleaned comments (from data_scrubbing.v3, raw text
         preserved by the Safety Rule)
OUTPUT : JSON-serializable list of records matching the strict 'Intelligence
         Core' schema (see SCHEMA_REFERENCE below).

TWO BACKENDS
------------
1. LLM_PROMPT_TEMPLATE — a production-ready zero-shot prompt for any
   HuggingFace / open-source instruction-tuned model. Render via
   `build_prompt(text, comment_id)` and pipe the model's output back
   through `parse_llm_output(raw)`.

2. RuleBasedAnalyzer — a deterministic, no-dependency baseline that
   produces the same schema. Useful for:
     * unit tests
     * dataset bootstrapping while you wait for LLM access
     * a sanity baseline against which the LLM's accuracy is measured

USAGE
-----
    from comment_intelligence import CommentIntelligenceAnalyzer

    # Rule-based (no LLM needed)
    analyzer = CommentIntelligenceAnalyzer()
    records  = analyzer.analyze_batch(clean_df)

    # LLM-backed (pass any callable: prompt str -> response str)
    analyzer = CommentIntelligenceAnalyzer(llm_callable=my_hf_pipeline)
    records  = analyzer.analyze_batch(clean_df)

    # Serialize
    import json
    print(json.dumps(records, ensure_ascii=False, indent=2))

SCHEMA_REFERENCE
----------------
    {
      "comment_id": "string",
      "metadata": {
        "dialect": "Najdi" | "Hijazi" | "Southern" | "Eastern" | "General Saudi",
        "is_sarcastic": true | false,
        "visual_context_weight": "Low" | "Medium" | "High"
      },
      "analysis": {
        "sentiment_score": 1..5,
        "primary_intent": "Complaint" | "Praise" | "Inquiry"
                        | "Suggestion" | "Job_Request" | "Sarcasm",
        "urgency_level": "Critical" | "Normal" | "Low"
      },
      "confidence_score": 0.0..1.0
    }

When confidence_score < 0.6 the record is a candidate for Human-in-the-Loop
review per Phase 5 of the roadmap. The threshold is configurable via
`hitl_threshold`; the analyzer exposes `is_low_confidence(record)` to make
the boundary explicit for downstream pipelines without polluting the schema.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

log = logging.getLogger(__name__)


# =============================================================================
# SCHEMA ENUMS
# =============================================================================
DIALECTS = ("Najdi", "Hijazi", "Southern", "Eastern", "General Saudi")
INTENTS  = ("Complaint", "Praise", "Inquiry", "Suggestion", "Job_Request", "Sarcasm")
URGENCY  = ("Critical", "Normal", "Low")
VISUAL_W = ("Low", "Medium", "High")

# Business priority for multi-intent resolution (v1.1).
# Lower number = HIGHER priority — picked first when several intents fire.
# Rationale:
#   1 Sarcasm     — PR-damage signal, surface-positive but actually negative
#   2 Complaint   — core CX / operations issue, revenue-affecting
#   3 Job_Request — HR routing, specific actionable
#   4 Suggestion  — product / roadmap input
#   5 Inquiry     — customer service ticket
#   6 Praise      — marketing / sentiment positive (least action-urgent)
INTENT_PRIORITY: Dict[str, int] = {
    "Sarcasm":     1,
    "Complaint":   2,
    "Job_Request": 3,
    "Suggestion":  4,
    "Inquiry":     5,
    "Praise":      6,
}


# =============================================================================
# RULE-BASED LEXICONS
# Linguistic resources for the deterministic baseline. The same vocabulary
# also informs the LLM prompt under the "CULTURAL VOCABULARY" section.
# =============================================================================

# Lexical markers per dialect. Detection scores each candidate; highest wins.
DIALECT_MARKERS: Dict[str, List[str]] = {
    "Najdi": [
        "وش", "ابي", "أبي", "احس", "أحس", "العليا", "الرياض",
        "مرة ", "مره ", "خاصة الآيس", "تجنون",
    ],
    "Hijazi": [
        "ايش", "كده", "كدا", "تمام", "جدة", "مكة", "المدينه",
        "بصراحه", "بصراحة", "جربته صدق", "نقول لكم",
    ],
    "Eastern": [
        "الدمام", "الخبر", "الأحساء", "الاحساء", "القطيف",
        "الجبيل", "في الشرقية",
    ],
    "Southern": [
        "أبها", "ابها", "خميس", "نجران", "جازان", "النماص",
        "ابو عريش", "شرورة", "بيشة",
    ],
}

# Sentiment lexicon. Strong words count double.
POS_STRONG = [
    "يجنن", "يخبل", "خرافي", "خرافيه", "خرافية", "روعة", "روعه",
    "تستاهلون", "احسن من", "أحسن من", "افضل من", "أفضل من",
    "مية مية", "بيض الله", "تجنون", "خياااال", "خيال",
    "الأفضل", "اشطر", "أشطر", "اطعم", "اطيب", "أطعم",
]
POS_MILD = [
    "لذيذ", "لذيذه", "لذيذة", "حلو", "حلوه", "حلوة", "زين", "طيب",
    "جميل", "جميله", "جميلة", "طازج", "طازجه", "طازة", "ذوق",
    "ممتاز", "ممتازه", "شكرا", "شكراً", "احب", "أحب", "حبيت",
    "تمام", "ذوقكم", "نظافه", "نظافة", "راقي", "راقيه",
    "يعطيكم العافية", "يستاهل", "تستاهل",
    # Additional Saudi positive descriptors
    "لطيف", "لطيفه", "لطيفة", "احترافي", "احترافيه", "احترافية",
    "صبر", "خدمه ممتازه", "ييجي بسرعة", "استمروا", "كلش لطيف",
    "تنعش", "نعش", "وصل قبل",
]
NEG_STRONG = [
    "كارثة", "كارثه", "زبالة", "زباله", "فاشل", "فاشله", "مقرف",
    "مقرفه", "الله يخرب", "ما يستاهل ابد", "أسوأ", "اسوأ",
    "شينه", "شينة", "بخس",
]
NEG_MILD = [
    "ما عجبني", "بايخ", "بايخه", "للأسف", "للاسف", "متأخر", "مزعج",
    "غالي", "غالية", "ما لقيت", "صار اسوأ", "صار أسوأ", "ضعيف",
    "ما يستاهل", "محتاجين تحسين", "ما يفتح", "بطيء",
    # Common Saudi negative descriptors observed in real comments
    "يابس", "يابسه", "يابسة", "بايت", "بايته", "بايتة",
    "يهنق", "يعلق", "ما تجي", "ما توصل", "تغيرت", "تغير الطعم",
    "حسبي الله", "نحس انفسنا", "منسيين", "ما اقدر اكمل",
    "مجبوره", "مجبورة", "ما ترد سلام", "مو نفس الاول", "مو نفس الأول",
]
# Negation tokens — when adjacent to a positive word, flip sentiment.
NEGATION_TOKENS = ["ما ", "مو ", "مش ", "لا ", "غير ", "بدون "]

# Intent triggers
INQUIRY_MARKERS = [
    "؟", "?", "متى", "وين", "ايش", "ايش", "وش", "ليش", "كم سعر",
    "كم سعره", "كيف", "أين", "اين", "متوفر", "موجود",
]
SUGGESTION_MARKERS = [
    "ليش ما", "ليش لا", "ليتكم", "اقترح", "أقترح", "تمنى", "أتمنى",
    "ياليت", "يا ليت", "ممكن تـ", "ابغى لو", "أبغى لو", "اتمنى",
    "ياريت", "يا ريت", "اقتراح",
]
JOB_MARKERS = [
    # "شغل" alone is too generic — used for "work" in many non-employment senses.
    # Match only employment-specific phrasing.
    "وظيفة", "وظيفه", "وظائف", "توظيف", "تقديم وظيفة",
    "اشتغل عندكم", "أشتغل عندكم", "دوام", "راتب", "مقابلة عمل",
    "السيرة الذاتية", " cv", "موظف جديد", "نريد العمل",
    "ابغى اشتغل", "ابغى أشتغل",
]
# Sarcasm hints — these alone are weak signals; combined with positive
# sentiment they indicate sarcasm.
SARCASM_HINTS = [
    "ها يا", "تصدق", "أحلى", "ما شاء الله ع", "تخيل", "هههه",
    "هاهاها", "بسرعة كانها", "ايوه يا", "اكيد", "أكيد",
]
SARCASM_EMOJIS = ["🙃", "🤡", "😒", "🙄"]

# Urgency triggers — only escalate complaints.
CRITICAL_TRIGGERS = [
    "عاجل", "مستعجل", "ضروري", "مشكلة كبيرة", "فاسد", "فاسده",
    "مرض", "مسموم", "تعفن", "ذبابة", "حشره", "حشرة", "شعر في",
    "تالف", "تالفه", "خطر", "ابلغوا", "أبلغوا",
]

# Sticker token — accepts both raw [Sticker] (v3 raw output) and the
# v2 legacy [VISUAL_STICKER] placeholder if any survives.
_STICKER_TOKEN_RE = re.compile(r"\[Sticker\]|\[VISUAL_STICKER\]", flags=re.IGNORECASE)

# Time-exaggeration pattern (sarcasm): a number / large word + time unit.
_TIME_EXAG_RE = re.compile(
    r"(?:\d+|مية|مائة|الف|ألف|مليون)\s*(?:سنة|سنوات|قرن|قرون|ساعة|ساعات|يوم|ايام|أيام)",
    flags=re.UNICODE,
)


# =============================================================================
# LLM PROMPT TEMPLATE
# Zero-shot, schema-anchored, instruction-tuned-model-friendly.
# Tested mental model: Llama-3 / Qwen-2 / AceGPT-Arabic / Jais.
# =============================================================================
LLM_PROMPT_TEMPLATE = """You are a Saudi Dialect Expert & Business Intelligence Analyst working with Arabic TikTok comments for Dunkin' KSA.

Your task: analyze ONE Arabic comment and return STRICT JSON matching the schema below. No prose. JSON only.

────── SCHEMA ──────
{{
  "comment_id": "<the id passed below>",
  "metadata": {{
    "dialect": "Najdi" | "Hijazi" | "Southern" | "Eastern" | "General Saudi",
    "is_sarcastic": true | false,
    "visual_context_weight": "Low" | "Medium" | "High"
  }},
  "analysis": {{
    "sentiment_score": <integer 1 to 5>,
    "primary_intent": "Complaint" | "Praise" | "Inquiry" | "Suggestion" | "Job_Request" | "Sarcasm",
    "urgency_level": "Critical" | "Normal" | "Low"
  }},
  "confidence_score": <float 0.0 to 1.0>
}}

────── RULES ──────
1. DIALECT — identify the specific Saudi sub-dialect from lexical markers.
   - Najdi (Riyadh/central): "وش", "ابي", "احس", "مره" as intensifier
   - Hijazi (Jeddah/Mecca/Medina): "ايش", "كده", "بصراحه", softer phrasing
   - Eastern (Dammam/Khobar/Ahsa): Gulf-influenced vocabulary
   - Southern (Asir/Najran/Jazan): regional place names, dialect words
   - "General Saudi" when ambiguous or pan-Saudi vocabulary. NEVER use other dialect names.

2. SENTIMENT_SCORE (1-5):
   - 5: enthusiastic positive ("يجنن", "خرافي", "تستاهلون", "بيض الله")
   - 4: positive ("لذيذ", "حلو", "ممتاز")
   - 3: neutral / informational
   - 2: negative ("ما عجبني", "بايخ", "للأسف")
   - 1: strongly negative ("كارثة", "زبالة", "فاشل")

3. PRIMARY_INTENT — exactly one of the six labels:
   - Complaint    : dissatisfaction about product / service / staff
   - Praise       : appreciation, compliment
   - Inquiry      : a question (when, where, what, how, price, availability)
   - Suggestion   : recommendation, wish, "ليتكم", "اقترح"
   - Job_Request  : asking about employment, "وظيفة", "تقديم", "راتب"
   - Sarcasm      : surface compliment that conveys complaint (set is_sarcastic=true)

4. SARCASM DETECTION (Critical) — compare WORD sentiment with CONTEXT.
   - "Fast delivery, only took 3 years" → positive words + impossible time → sarcasm.
   - When sarcastic, ALWAYS set is_sarcastic=true AND sentiment_score in {{1, 2}}.
   - If sarcasm is the dominant intent, primary_intent="Sarcasm". If sarcasm is incidental, primary_intent="Complaint".

5. VISUAL_CONTEXT_WEIGHT:
   - "Low"    : no [Sticker] / [VISUAL_STICKER] tokens
   - "Medium" : one sticker token
   - "High"   : multiple sticker tokens, OR a sticker that intensifies a complaint

6. URGENCY_LEVEL:
   - "Critical" : complaint + (food-safety / contamination words / "عاجل" / "مستعجل") OR (complaint + High visual weight)
   - "Normal"   : standard complaint, inquiry, suggestion
   - "Low"      : praise, casual neutral remark

7. CONFIDENCE_SCORE (0.0 - 1.0):
   - ≥ 0.8 : strong, multiple confirming signals
   - 0.6 - 0.8 : clear single signal
   - < 0.6 : ambiguous / mixed → will be queued for human review

8. CULTURAL VOCABULARY (use this knowledge):
   - "يجنن" / "يخبل" → strongly positive
   - "تستاهلون" / "بيض الله وجهكم" → high praise
   - "كارثة" / "زبالة" → strongly negative
   - "تكفون" → urgent plea
   - "وش" / "ايش" → "what" (dialect marker)
   - "ياليت" → wish / suggestion
   - "بيض الله" → expression of pride/praise

────── INPUT ──────
Comment ID: {comment_id}
Comment text: {comment_text}

────── OUTPUT ──────
JSON only. No prose. No code fences. No commentary.
"""


def build_prompt(comment_text: str, comment_id: str) -> str:
    """Render the LLM prompt for a single comment."""
    # We use str.format with doubled braces in the template above
    return LLM_PROMPT_TEMPLATE.format(
        comment_id=comment_id,
        comment_text=comment_text,
    )


# Compiled once at module load: greedy match from the first `{` to the last
# `}` (DOTALL so it spans newlines). This is the canonical "extract the JSON
# block, ignore any prose around it" pattern for LLM responses.
_LLM_JSON_OBJECT_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
# Optional: strip Markdown code fences that some HF instruct models wrap with.
_CODE_FENCE_OPEN_RE  = re.compile(r"^\s*```(?:json|JSON)?\s*", flags=re.MULTILINE)
_CODE_FENCE_CLOSE_RE = re.compile(r"\s*```\s*$", flags=re.MULTILINE)


def parse_llm_output(raw: str, fallback_cid: str = "unknown") -> Dict[str, Any]:
    """
    Extract a schema-conformant JSON object from an LLM response.

    v1.1 — REGEX-BASED EXTRACTION (LLM-prose hardened).
    Searches for the first `{` and the last `}` via a single compiled regex
    (`_LLM_JSON_OBJECT_RE`) so any conversational text the model emits before
    or after the JSON is ignored.

    Survives:
        * Conversational preamble: "Sure, here's the analysis: {...}"
        * Conversational postamble: "{...}  Hope this helps!"
        * Markdown code fences: ```json ... ```
        * Mixed whitespace, leading/trailing newlines
        * Nested braces inside the JSON itself (greedy match handles this)

    Returns a default low-confidence record if no valid JSON is found —
    the schema is preserved so downstream callers never crash on a record
    they can't decode.
    """
    if not isinstance(raw, str):
        log.warning("parse_llm_output: non-string input (%s)", type(raw).__name__)
        return _default_record(fallback_cid)

    # Strip any Markdown code fences first (regex, no string scans).
    cleaned = _CODE_FENCE_OPEN_RE.sub("", raw, count=1)
    cleaned = _CODE_FENCE_CLOSE_RE.sub("", cleaned, count=1)

    # Regex extraction: first '{' → last '}', spanning newlines.
    match = _LLM_JSON_OBJECT_RE.search(cleaned)
    if match is None:
        log.warning("parse_llm_output: no JSON object found in LLM response")
        return _default_record(fallback_cid)

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        log.warning("parse_llm_output: JSON decode failed (%s)", e)
        return _default_record(fallback_cid)

    # Ensure comment_id is set; LLMs occasionally omit or null it.
    if not parsed.get("comment_id"):
        parsed["comment_id"] = fallback_cid
    return parsed


def _default_record(cid: str) -> Dict[str, Any]:
    """Schema-shaped record with zero confidence (used on LLM failure)."""
    return {
        "comment_id": cid,
        "metadata": {
            "dialect": "General Saudi",
            "is_sarcastic": False,
            "visual_context_weight": "Low",
        },
        "analysis": {
            "sentiment_score": 3,
            "primary_intent": "Inquiry",
            "urgency_level": "Normal",
        },
        "confidence_score": 0.0,
    }


# =============================================================================
# THE ANALYZER
# =============================================================================
class CommentIntelligenceAnalyzer:
    """
    Two-mode comment analyzer that produces records matching the Intelligence
    Core schema.

    Parameters
    ----------
    llm_callable : Callable[[str], str], optional
        If provided, used for analysis: takes the rendered prompt and
        returns the LLM's raw text response. The response is parsed via
        `parse_llm_output`. If None (default), the rule-based baseline is
        used — zero external dependencies.
    hitl_threshold : float, default 0.6
        Records with `confidence_score` below this are candidates for
        Human-in-the-Loop review. Used by `is_low_confidence()`.
    """

    def __init__(
        self,
        llm_callable: Optional[Callable[[str], str]] = None,
        hitl_threshold: float = 0.6,
        chunk_size: int = 10,
    ):
        self.llm_callable = llm_callable
        self.hitl_threshold = hitl_threshold
        self.chunk_size = chunk_size
        # Internal side-channel: comment_ids whose rule-based intent
        # classification matched MORE THAN ONE intent label. The primary
        # was selected by INTENT_PRIORITY but the comment is "mixed".
        # The output schema is unchanged — this is consultative-only.
        self._mixed_intent_ids: set = set()

    # ------------------------------------------------------------------ #
    # PUBLIC API
    # ------------------------------------------------------------------ #
    def analyze_one(
        self,
        comment_text: str,
        comment_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze a single comment and return a schema-conformant record."""
        cid = comment_id if comment_id is not None else "c_anon"
        if self.llm_callable is not None:
            return self._analyze_via_llm(comment_text, cid)
        return self._analyze_via_rules(comment_text, cid)

    def analyze_batch(
        self,
        df: pd.DataFrame,
        text_col: str = "Comment",
        id_col: Optional[str] = None,
        chunk_size: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Analyze every row of `df`. Returns a list of schema records in
        input order. If `id_col` is None, IDs are auto-generated as
        `c_000001`, `c_000002`, …

        v1.1 — BATCH CHUNKING (memory guard).
        When `llm_callable` is set, the DataFrame is processed in chunks
        of `chunk_size` (default 10, override via the parameter or the
        analyzer's `chunk_size` attribute). Between chunks, `gc.collect()`
        is called to bound memory growth and respect Hugging Face model
        context-window limits. The rule-based path is single-pass (it has
        no memory pressure and no per-call state).

        Parameters
        ----------
        df : pd.DataFrame
            Cleaned comments (typically v3-scrubber output).
        text_col : str, default "Comment"
            Column holding the comment text.
        id_col : str, optional
            Column to use as `comment_id`. Auto-generated if None.
        chunk_size : int, optional
            Override the analyzer's default `chunk_size`. Only effective
            when `llm_callable` is set. Set to 0 to disable chunking.
        progress_callback : Callable[[int, int], None], optional
            Called after each record with `(done, total)`. Useful for
            progress bars during LLM batches.

        Returns
        -------
        records : List[Dict]
            Schema-conformant records, length and order match df.
        """
        if text_col not in df.columns:
            raise KeyError(
                f"text_col '{text_col}' not in DataFrame. "
                f"Columns: {list(df.columns)}"
            )

        # Fresh batch → clear the mixed-intent side-channel
        self._mixed_intent_ids.clear()

        results: List[Dict[str, Any]] = []
        n = len(df)
        effective_chunk = chunk_size if chunk_size is not None else self.chunk_size
        use_chunks = self.llm_callable is not None and effective_chunk > 0

        def _process_row(global_idx: int) -> None:
            row = df.iloc[global_idx]
            cid = str(row[id_col]) if id_col else f"c_{global_idx + 1:06d}"
            results.append(self.analyze_one(row[text_col], cid))
            if progress_callback is not None:
                progress_callback(global_idx + 1, n)

        if not use_chunks:
            # Rule-based or chunking disabled → single pass, no GC needed.
            for i in range(n):
                _process_row(i)
            return results

        # LLM path → chunked with explicit memory hygiene between chunks.
        import gc
        for chunk_start in range(0, n, effective_chunk):
            chunk_end = min(chunk_start + effective_chunk, n)
            for i in range(chunk_start, chunk_end):
                _process_row(i)
            # Free per-chunk references the LLM library may still hold.
            gc.collect()
            log.debug(
                "analyze_batch: completed chunk %d-%d / %d",
                chunk_start, chunk_end, n,
            )

        return results

    # ------------------------------------------------------------------ #
    # MIXED-INTENT SIDE-CHANNEL (schema unchanged; this is consultative)
    # ------------------------------------------------------------------ #
    def is_mixed_intent(self, comment_id: str) -> bool:
        """True if this comment had > 1 intent label match in scanning."""
        return comment_id in self._mixed_intent_ids

    def mixed_intent_ids(self) -> List[str]:
        """All comment_ids flagged as mixed during the last analyze_batch."""
        return sorted(self._mixed_intent_ids)

    def reset_mixed_intent_state(self) -> None:
        """Clear the mixed-intent tracker. Auto-called by analyze_batch."""
        self._mixed_intent_ids.clear()

    def to_json(
        self,
        records: List[Dict[str, Any]],
        indent: int = 2,
    ) -> str:
        """Serialize records to a JSON array."""
        return json.dumps(records, ensure_ascii=False, indent=indent)

    def is_low_confidence(self, record: Dict[str, Any]) -> bool:
        """True if this record should be queued for Human-in-the-Loop review."""
        return record.get("confidence_score", 0.0) < self.hitl_threshold

    def low_confidence_subset(
        self,
        records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Return only the records below the HITL threshold."""
        return [r for r in records if self.is_low_confidence(r)]

    # ------------------------------------------------------------------ #
    # LLM-BACKED PATH
    # ------------------------------------------------------------------ #
    def _analyze_via_llm(self, text: str, cid: str) -> Dict[str, Any]:
        prompt = build_prompt(text, cid)
        try:
            raw = self.llm_callable(prompt)
        except Exception as e:                                        # noqa
            log.warning("LLM call failed (%s); falling back to rules", e)
            return self._analyze_via_rules(text, cid)
        return parse_llm_output(raw, fallback_cid=cid)

    # ------------------------------------------------------------------ #
    # RULE-BASED PATH
    # ------------------------------------------------------------------ #
    def _analyze_via_rules(self, text: str, cid: str) -> Dict[str, Any]:
        if not isinstance(text, str):
            text = ""

        dialect            = self._detect_dialect(text)
        sentiment, s_signal = self._compute_sentiment(text)
        is_sarcastic, sarc = self._detect_sarcasm(text, sentiment)
        visual             = self._visual_weight(text)
        # v1.1: multi-intent priority resolution. Returns the winning
        # intent AND an is_mixed flag (True when > 1 intent matched).
        intent, is_mixed   = self._classify_intent(text, sentiment, is_sarcastic)
        if is_mixed:
            # Internal side-channel — schema unchanged.
            self._mixed_intent_ids.add(cid)

        # Sarcasm correction — sentiment must be Negative when sarcastic
        if is_sarcastic and sentiment >= 3:
            sentiment = 2

        urgency    = self._compute_urgency(text, intent, visual)
        confidence = self._compute_confidence(
            text, dialect, s_signal, intent, is_sarcastic, sarc
        )

        return {
            "comment_id": cid,
            "metadata": {
                "dialect": dialect,
                "is_sarcastic": bool(is_sarcastic),
                "visual_context_weight": visual,
            },
            "analysis": {
                "sentiment_score": int(sentiment),
                "primary_intent": intent,
                "urgency_level": urgency,
            },
            "confidence_score": round(confidence, 2),
        }

    # ------------------------------------------------------------------ #
    # RULE-BASED HEURISTICS
    # ------------------------------------------------------------------ #
    def _detect_dialect(self, text: str) -> str:
        scores = {d: 0 for d in DIALECT_MARKERS}
        for d, markers in DIALECT_MARKERS.items():
            for m in markers:
                if m in text:
                    scores[d] += 1
        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return "General Saudi"
        return best

    def _compute_sentiment(self, text: str):
        pos_strong = sum(1 for w in POS_STRONG if w in text)
        pos_mild   = sum(1 for w in POS_MILD   if w in text)
        neg_strong = sum(1 for w in NEG_STRONG if w in text)
        neg_mild   = sum(1 for w in NEG_MILD   if w in text)

        # Food-safety / urgency triggers carry inherently negative weight —
        # contamination or "عاجل" is, by definition, a strongly negative signal
        # even when no other sentiment lexicon hit fires.
        crit_hits = sum(1 for t in CRITICAL_TRIGGERS if t in text)
        neg_strong += crit_hits

        # Negation handling: a negation token immediately before a positive
        # word counts as a negative signal.
        for neg in NEGATION_TOKENS:
            for pos in POS_MILD + POS_STRONG:
                if neg + pos in text:
                    neg_mild += 1
                    pos_mild = max(0, pos_mild - 1)

        pos = pos_strong * 2 + pos_mild
        neg = neg_strong * 2 + neg_mild

        if pos > neg:
            score  = 5 if pos >= 3 else 4
            signal = min(1.0, pos / 4)
        elif neg > pos:
            score  = 1 if neg >= 3 else 2
            signal = min(1.0, neg / 4)
        else:
            score  = 3
            signal = 0.3 if (pos + neg) == 0 else 0.5
        return score, signal

    def _detect_sarcasm(self, text: str, sentiment: int):
        score = 0.0
        for h in SARCASM_HINTS:
            if h in text:
                score += 0.25
        for e in SARCASM_EMOJIS:
            if e in text:
                score += 0.2
        # Impossibly long time references signal sarcasm even when the
        # surrounding sentiment is neutral (the exaggeration itself is the cue).
        if _TIME_EXAG_RE.search(text):
            score += 0.4 if sentiment >= 3 else 0.2
        # Compliment immediately followed by complaint marker
        if any(p in text for p in POS_MILD + POS_STRONG):
            if any(n in text for n in NEG_MILD + NEG_STRONG):
                score += 0.15
        is_sarcastic = score >= 0.4
        return is_sarcastic, min(1.0, score)

    def _visual_weight(self, text: str) -> str:
        count = len(_STICKER_TOKEN_RE.findall(text))
        if count == 0:
            return "Low"
        if count == 1:
            return "Medium"
        return "High"

    def _classify_intent(
        self,
        text: str,
        sentiment: int,
        is_sarcastic: bool,
    ) -> "tuple[str, bool]":
        """
        Multi-intent priority resolution (v1.1).

        Unlike the v1.0 if/elif chain that stopped at the first match,
        this method:
            (1) SCANS every intent label, collecting all that match.
            (2) Selects the winner by INTENT_PRIORITY (lowest number wins).
            (3) Flags the comment as "mixed" when more than one matched.

        Returns
        -------
        (primary_intent, is_mixed) : tuple[str, bool]
            - primary_intent ∈ INTENTS
            - is_mixed = True iff at least two intent labels matched
        """
        candidates: List[str] = []

        # ── scan ALL applicable labels (no early-exit) ────────────────
        if is_sarcastic:
            candidates.append("Sarcasm")
        if any(j in text for j in JOB_MARKERS):
            candidates.append("Job_Request")
        if any(s in text for s in SUGGESTION_MARKERS):
            candidates.append("Suggestion")
        if any(q in text for q in INQUIRY_MARKERS):
            candidates.append("Inquiry")
        if sentiment >= 4:
            candidates.append("Praise")
        if sentiment <= 2:
            candidates.append("Complaint")

        if not candidates:
            # truly neutral, no markers — fall back to Inquiry as before.
            return "Inquiry", False

        # ── priority resolution: lowest INTENT_PRIORITY wins ──────────
        candidates.sort(key=lambda c: INTENT_PRIORITY[c])
        primary = candidates[0]
        is_mixed = len(candidates) > 1
        return primary, is_mixed

    def _compute_urgency(self, text: str, intent: str, visual: str) -> str:
        if intent in ("Complaint", "Sarcasm"):
            if any(t in text for t in CRITICAL_TRIGGERS):
                return "Critical"
            if visual == "High":
                return "Critical"
            return "Normal"
        if intent in ("Inquiry", "Suggestion", "Job_Request"):
            return "Normal"
        return "Low"  # Praise

    def _compute_confidence(
        self,
        text: str,
        dialect: str,
        sentiment_signal: float,
        intent: str,
        is_sarcastic: bool,
        sarcasm_signal: float,
    ) -> float:
        score = 0.40                                     # base
        if len(text) > 30:
            score += 0.10
        elif len(text) < 10:
            score -= 0.10
        if dialect != "General Saudi":
            score += 0.15
        score += min(0.25, sentiment_signal * 0.3)
        if intent in ("Job_Request", "Inquiry"):
            score += 0.15
        elif intent in ("Praise", "Complaint", "Suggestion"):
            score += 0.10
        elif intent == "Sarcasm":
            score += sarcasm_signal * 0.2 - 0.10
        return max(0.0, min(1.0, score))


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================
def analyze_dataframe(
    df: pd.DataFrame,
    text_col: str = "Comment",
    id_col: Optional[str] = None,
    llm_callable: Optional[Callable[[str], str]] = None,
    hitl_threshold: float = 0.6,
    chunk_size: int = 10,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[Dict[str, Any]]:
    """One-shot helper. Forwards args to CommentIntelligenceAnalyzer."""
    return CommentIntelligenceAnalyzer(
        llm_callable=llm_callable,
        hitl_threshold=hitl_threshold,
        chunk_size=chunk_size,
    ).analyze_batch(
        df,
        text_col=text_col,
        id_col=id_col,
        progress_callback=progress_callback,
    )


def hitl_queue(records: List[Dict[str, Any]], threshold: float = 0.6) -> List[Dict[str, Any]]:
    """Filter records that need Human-in-the-Loop review."""
    return [r for r in records if r.get("confidence_score", 0.0) < threshold]


# =============================================================================
# CLI / DEMO
# =============================================================================
if __name__ == "__main__":
    # End-to-end smoke test: generate → scrub → analyze → JSON
    from dunkin_data_generator import DunkinSyntheticDataGenerator
    from data_scrubbing import CommentScrubber

    gen        = DunkinSyntheticDataGenerator(seed=42)
    raw_df     = gen.generate(50)
    scrubber   = CommentScrubber()
    clean_df, _ = scrubber.clean(raw_df)
    print(f"[demo] {len(raw_df)} raw → {len(clean_df)} cleaned\n")

    # Take 8 comments for compact CLI output
    sample = clean_df.head(8)
    analyzer = CommentIntelligenceAnalyzer()
    records = analyzer.analyze_batch(sample, id_col="Unique ID")

    print("=== INTELLIGENCE CORE OUTPUT ===\n")
    print(analyzer.to_json(records))

    low = analyzer.low_confidence_subset(records)
    print(f"\n[hitl] {len(low)}/{len(records)} records flagged for review "
          f"(confidence < {analyzer.hitl_threshold})")
