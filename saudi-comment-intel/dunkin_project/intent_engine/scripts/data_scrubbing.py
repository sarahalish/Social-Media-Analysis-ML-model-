"""
data_scrubbing.py — v3.0
========================
Local data scrubbing for raw TikTok-style Arabic comments.

UPGRADES IN v3 (over v2.0)
--------------------------
[1] Strict normalization (hash only)
        ALL non-alphanumeric characters except emojis are replaced with
        spaces, then runs of whitespace collapse to one.  "Coffee.Good"
        and "Coffee Good" now produce the same hash.

[2] Context-aware char squashing
        The 3+→2 squash now applies ONLY to Arabic-script characters.
        Latin text and technical IDs are preserved as-is:
            cooool          stays as cooool        (Latin, untouched)
            AAA-1234        stays as AAA-1234      (Latin/digits, untouched)
            لذيييييذ        →  لذييذ              (Arabic, squashed)

[3] Stable emoji fingerprinting (sorted multiset)
        The fingerprint is now a sorted MULTISET (not a set), so:
            "❤️🔥"  and  "🔥❤️"   → same fingerprint  (order ignored)
            "❤️"    and  "❤️❤️"   → DIFFERENT          (counts matter)
        Order-insensitive AND count-sensitive — closer to actual user
        intent than v2's set-based fingerprint.

[4] Performance: ±15% length-tolerance blocking
        Fuzzy now compares each comment ONLY against kept comments whose
        normalized length is within ±length_tolerance of its own length.
        This replaces v2's fixed integer bucketing with a soft, percentage-
        based window that scales naturally.

SAFETY RULE (v3, MANDATORY)
---------------------------
ALL transformations above happen **only during the hashing / comparison
phase**. The text returned in the cleaned DataFrame is the original raw
user expression — never mutated. This protects downstream LLM training
from artifacts introduced by the scrubber. v2's sticker text replacement
is therefore retired: `sticker_strategy="replace"` is now a deprecated
alias that warns and behaves like "keep".

PurityReport remains backward-compatible: every field from v1 / v2 is
preserved. v3 adds one diagnostic field:

    * fuzzy_comparisons_performed — count of actual similarity calls
      made during fuzzy dedup. With blocking on, this is far below
      N·(N-1)/2; the ratio is the speedup.

Pipeline order:
    1. Empty / null text
    2. Sticker handling           ─ drop OR keep (no text mutation)
    3. Length below threshold
    4. Emoji-only (no letters or digits)
    5. Deduplication              ─ exact / normalized_hash / fuzzy

Usage:
    from data_scrubbing import CommentScrubber
    scrubber = CommentScrubber()                  # v3 defaults
    clean_df, report = scrubber.clean(raw_df)
    print(report)
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import warnings
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

# --- Optional fast fuzzy backend ---------------------------------------------
try:
    from rapidfuzz import fuzz as _rapidfuzz                  # type: ignore
    _FUZZ_BACKEND = "rapidfuzz"
    def _similarity(a: str, b: str) -> float:
        return _rapidfuzz.ratio(a, b)
except ImportError:
    from difflib import SequenceMatcher
    _FUZZ_BACKEND = "difflib"
    def _similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio() * 100.0


log = logging.getLogger(__name__)


# =============================================================================
# UNICODE CONSTANTS
# =============================================================================
# Arabic script ranges — used by the Arabic-only character-squash regex.
# Covers: Arabic main block, Supplement, Extended-A, Presentation Forms-A/B.
_ARABIC_RANGES = (
    "\u0600-\u06FF"   # Arabic
    "\u0750-\u077F"   # Arabic Supplement
    "\u08A0-\u08FF"   # Arabic Extended-A
    "\uFB50-\uFDFF"   # Arabic Presentation Forms-A
    "\uFE70-\uFEFF"   # Arabic Presentation Forms-B
)

# Emoji ranges — broad coverage of Unicode emoji blocks.
_EMOJI_RANGES = (
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"  # supplemental
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000026FF"  # misc symbols
    "\U00002700-\U000027BF"  # dingbats
    "\u2640-\u2642"
    "\u200D"
    "\uFE0F"
)


# =============================================================================
# REGEX (built once at module load)
# =============================================================================
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")  # tashkeel + tatweel
_ALIF_VARIANTS_RE     = re.compile(r"[إأآ]")
_HAMZA_VARIANTS_RE    = re.compile(r"[ؤئء]")

# v3 ★ context-aware squash: 3+ identical Arabic chars → 2 (Latin/digits ignored)
_ARABIC_REPEATED_RE   = re.compile(f"([{_ARABIC_RANGES}])\\1{{2,}}")

# v3 ★ strict normalization: anything that is NOT alphanumeric, whitespace,
# or an emoji becomes a single space.
_PUNCT_TO_SPACE_RE    = re.compile(f"[^\\w\\s{_EMOJI_RANGES}]", flags=re.UNICODE)

_WHITESPACE_RE        = re.compile(r"\s+")
_STICKER_RE           = re.compile(r"\[Sticker\]", flags=re.IGNORECASE)

_EMOJI_RE = re.compile(f"[{_EMOJI_RANGES}]", flags=re.UNICODE)

# "Letter or digit in any script": NOT non-word AND NOT underscore.
_ALNUM_RE = re.compile(r"[^\W_]", flags=re.UNICODE)


# =============================================================================
# TEXT UTILITIES
# =============================================================================
def strip_emojis(text: str) -> str:
    """Remove emoji characters from text."""
    return _EMOJI_RE.sub("", text)


def has_letters_or_digits(text: str) -> bool:
    """True if text contains any letter/digit in any script."""
    return bool(_ALNUM_RE.search(text))


def extract_emojis(text: str) -> List[str]:
    """Return all emoji characters in text, in original order (duplicates kept)."""
    if not isinstance(text, str):
        return []
    return _EMOJI_RE.findall(text)


def normalize_arabic(text: str) -> str:
    """
    Normalize a comment for deduplication purposes only.
    Never applied to the output DataFrame text (v3 Safety Rule).

    Order of operations:
        1. drop Arabic diacritics (tashkeel) and tatweel
        2. unify alif variants:  إ أ آ → ا
        3. unify ta-marbuta:      ة → ه
        4. unify ya:              ى → ي
        5. strip stand-alone hamza variants:  ؤ ئ ء
        6. squash 3+ identical ARABIC chars → 2  (v3: Arabic-only)
        7. strict normalization: replace non-alnum-non-emoji punctuation
           with spaces  (v3: NEW)
        8. strip emojis (they go into the fingerprint via build_dedup_key)
        9. lowercase, collapse whitespace
    """
    if not isinstance(text, str):
        return ""
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    text = _ALIF_VARIANTS_RE.sub("ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    text = _HAMZA_VARIANTS_RE.sub("", text)
    text = _ARABIC_REPEATED_RE.sub(r"\1\1", text)           # v3: Arabic-only
    text = _PUNCT_TO_SPACE_RE.sub(" ", text)                # v3: strict norm
    text = strip_emojis(text)
    text = text.lower()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def build_dedup_key(text: str, *, emoji_sensitive: bool = True) -> str:
    """
    Build the deduplication key for a comment.

    With emoji_sensitive=True (v3 default), the SORTED MULTISET of
    emojis in the original text is appended after `|`. Order is
    ignored (sorting makes it stable); counts are preserved.

        "❤️🔥"           →  "...|❤️🔥"     ┐
        "🔥❤️"           →  "...|❤️🔥"     ┴ same fingerprint (order)
        "❤️"             →  "...|❤️"      ┐
        "❤️❤️"           →  "...|❤️❤️"    ┴ DIFFERENT fingerprints (count)
    """
    base = normalize_arabic(text)
    if not emoji_sensitive:
        return base
    # v3 ★ sorted multiset — not a set. Order ignored, counts preserved.
    emojis_sorted = "".join(sorted(extract_emojis(text)))
    return base + "|" + emojis_sorted


# =============================================================================
# PURITY REPORT — backward-compatible with v1 and v2 (all fields preserved)
# =============================================================================
@dataclass
class PurityReport:
    """
    Structured report on what the scrubber removed and why.
    """
    # v1 fields
    input_records:  int = 0
    output_records: int = 0

    removed_empty:               int = 0
    removed_too_short:           int = 0
    removed_emoji_only:          int = 0
    removed_sticker_placeholder: int = 0
    removed_duplicates:          int = 0

    total_removed: int   = 0
    removal_rate:  float = 0.0

    dedup_strategy: str = ""
    fuzzy_backend:  str = ""
    config:         Dict = field(default_factory=dict)
    samples_removed: Dict[str, List[str]] = field(default_factory=dict)

    # v2 additions (preserved)
    stickers_replaced:      int  = 0
    dedup_emoji_sensitive:  bool = False
    fuzzy_blocks_used:      int  = 0       # kept for v2 callers (= 0 in v3)

    # v3 additions
    fuzzy_comparisons_performed: int = 0

    # ------------------------------------------------------------------ #
    def finalize(self) -> "PurityReport":
        """Compute derived fields once input/output counts are set."""
        self.total_removed = self.input_records - self.output_records
        self.removal_rate = (
            self.total_removed / self.input_records if self.input_records else 0.0
        )
        return self

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            ("input_records",                 self.input_records,                 "raw input"),
            ("removed_empty",                 self.removed_empty,                 "null / whitespace-only text"),
            ("removed_too_short",             self.removed_too_short,             "length < threshold"),
            ("removed_emoji_only",            self.removed_emoji_only,            "no letters or digits in any script"),
            ("removed_sticker_placeholder",   self.removed_sticker_placeholder,   "sticker_strategy=drop only"),
            ("removed_duplicates",            self.removed_duplicates,            f"strategy={self.dedup_strategy}"),
            ("fuzzy_comparisons_performed",   self.fuzzy_comparisons_performed,  "actual similarity calls (v3)"),
            ("total_removed",                 self.total_removed,                 f"removal rate = {self.removal_rate:.2%}"),
            ("output_records",                self.output_records,                "clean dataset"),
        ]
        return pd.DataFrame(rows, columns=["metric", "count", "note"])

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def __str__(self) -> str:
        return self._pretty()

    def _pretty(self) -> str:
        lines = [
            "╔══════════════════════════════════════════════════════════╗",
            "║              DATA PURITY REPORT  (v3)                    ║",
            "╠══════════════════════════════════════════════════════════╣",
            f"║  input_records              : {self.input_records:>6}                  ║",
            f"║  output_records             : {self.output_records:>6}                  ║",
            f"║  total_removed              : {self.total_removed:>6}                  ║",
            f"║  removal_rate               : {self.removal_rate*100:>6.2f}%                 ║",
            "╠══════════════════════════════════════════════════════════╣",
            f"║  removed_empty              : {self.removed_empty:>6}                  ║",
            f"║  removed_too_short          : {self.removed_too_short:>6}                  ║",
            f"║  removed_emoji_only         : {self.removed_emoji_only:>6}                  ║",
            f"║  removed_sticker_placeholder: {self.removed_sticker_placeholder:>6}                  ║",
            f"║  removed_duplicates         : {self.removed_duplicates:>6}                  ║",
            "╠══════════════════════════════════════════════════════════╣",
            f"║  dedup_strategy             : {self.dedup_strategy:<26}║",
            f"║  dedup_emoji_sensitive (v2) : {str(self.dedup_emoji_sensitive):<26}║",
            f"║  fuzzy_backend              : {self.fuzzy_backend:<26}║",
            f"║  fuzzy_comparisons_perf (v3): {self.fuzzy_comparisons_performed:<26}║",
            "╚══════════════════════════════════════════════════════════╝",
        ]
        if self.samples_removed:
            lines.append("")
            lines.append("Sample removals (up to 3 per category):")
            for cat, examples in self.samples_removed.items():
                if examples:
                    lines.append(f"  • {cat}:")
                    for ex in examples[:3]:
                        preview = ex if len(ex) <= 60 else ex[:57] + "..."
                        lines.append(f"      ↳ {preview!r}")
        return "\n".join(lines)


# =============================================================================
# THE SCRUBBER
# =============================================================================
class CommentScrubber:
    """
    Modular cleaning pipeline.

    v3 Safety Rule: this class never modifies the text in the output
    DataFrame. All normalizations are computed for hashing / comparison
    only. Rows may be DROPPED (filtered), but never rewritten.

    Parameters
    ----------
    text_column : str = "Comment"
    min_length : int = 10
    dedup_strategy : {"exact", "normalized_hash", "fuzzy"} = "normalized_hash"
    fuzzy_threshold : float = 90.0
    sticker_strategy : {"keep", "drop"} = "keep"                         ★ v3
        "keep" preserves rows AND text. "drop" removes rows whose only
        content is [Sticker]+emojis.
        Note: the v2 value "replace" is accepted for backward compat but
        emits a deprecation warning and is treated as "keep" — v2's
        text mutation violated the new Safety Rule.
    sticker_placeholder : str = "[VISUAL_STICKER]"
        Retained for API back-compat. v3 never writes it to the output;
        kept in the report's config for callers that read it.
    emoji_sensitive_dedup : bool = True
    fuzzy_length_tolerance : float = 0.15                                ★ v3
        Fraction of length difference allowed when fuzzy-comparing two
        comments. Two comments of length L1 and L2 are compared iff
            |L1 - L2| / max(L1, L2) <= fuzzy_length_tolerance.
        Default 0.15 means "within ±15% of each other".
        Set to 1.0 (or higher) to disable blocking entirely.
    fuzzy_block_size : int | None = None    [DEPRECATED v2 param]
    fuzzy_block_neighbors : int | None = None [DEPRECATED v2 param]
        These v2 parameters are accepted (and a deprecation warning is
        issued) so v2 callers don't crash. They are ignored in v3.
    sample_count : int = 5
    """

    VALID_STRATEGIES         = ("exact", "normalized_hash", "fuzzy")
    VALID_STICKER_STRATEGIES = ("keep", "drop")
    _DEPRECATED_STICKER      = {"replace"}

    def __init__(
        self,
        text_column:           str = "Comment",
        min_length:            int = 10,
        dedup_strategy:        str = "normalized_hash",
        fuzzy_threshold:       float = 90.0,
        sticker_strategy:      str = "keep",
        sticker_placeholder:   str = "[VISUAL_STICKER]",
        emoji_sensitive_dedup: bool = True,
        fuzzy_length_tolerance: float = 0.15,
        # Deprecated v2 params — silently accepted for back-compat
        fuzzy_block_size:      Optional[int] = None,
        fuzzy_block_neighbors: Optional[int] = None,
        sample_count:          int = 5,
    ):
        # ─── validation ───────────────────────────────────────────────
        if dedup_strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"dedup_strategy must be one of {self.VALID_STRATEGIES}, "
                f"got {dedup_strategy!r}"
            )

        if sticker_strategy in self._DEPRECATED_STICKER:
            warnings.warn(
                "sticker_strategy='replace' is deprecated in v3 because it "
                "modifies output text (violates the Safety Rule). "
                "Falling back to 'keep'.",
                DeprecationWarning,
                stacklevel=2,
            )
            sticker_strategy = "keep"

        if sticker_strategy not in self.VALID_STICKER_STRATEGIES:
            raise ValueError(
                f"sticker_strategy must be one of {self.VALID_STICKER_STRATEGIES}, "
                f"got {sticker_strategy!r}"
            )

        if not 0 <= fuzzy_threshold <= 100:
            raise ValueError(f"fuzzy_threshold must be in [0, 100], got {fuzzy_threshold}")
        if min_length < 0:
            raise ValueError(f"min_length must be >= 0, got {min_length}")
        if fuzzy_length_tolerance < 0:
            raise ValueError(
                f"fuzzy_length_tolerance must be >= 0, got {fuzzy_length_tolerance}"
            )

        if fuzzy_block_size is not None or fuzzy_block_neighbors is not None:
            warnings.warn(
                "fuzzy_block_size and fuzzy_block_neighbors are deprecated in v3. "
                "Use fuzzy_length_tolerance instead (default 0.15 = ±15%).",
                DeprecationWarning,
                stacklevel=2,
            )

        # ─── store ────────────────────────────────────────────────────
        self.text_column            = text_column
        self.min_length             = min_length
        self.dedup_strategy         = dedup_strategy
        self.fuzzy_threshold        = fuzzy_threshold
        self.sticker_strategy       = sticker_strategy
        self.sticker_placeholder    = sticker_placeholder
        self.emoji_sensitive_dedup  = emoji_sensitive_dedup
        self.fuzzy_length_tolerance = fuzzy_length_tolerance
        self.sample_count           = sample_count

    # ------------------------------------------------------------------ #
    # PUBLIC API
    # ------------------------------------------------------------------ #
    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, PurityReport]:
        """
        Run the full cleaning pipeline.
        Output DataFrame text is identical to input — only rows are filtered.
        """
        if self.text_column not in df.columns:
            raise KeyError(
                f"text_column '{self.text_column}' not found in DataFrame. "
                f"Available columns: {list(df.columns)}"
            )

        report = PurityReport(
            input_records=len(df),
            dedup_strategy=self.dedup_strategy,
            fuzzy_backend=_FUZZ_BACKEND if self.dedup_strategy == "fuzzy" else "n/a",
            dedup_emoji_sensitive=(
                self.emoji_sensitive_dedup and self.dedup_strategy != "exact"
            ),
            config={
                "text_column":             self.text_column,
                "min_length":              self.min_length,
                "dedup_strategy":          self.dedup_strategy,
                "fuzzy_threshold":         self.fuzzy_threshold,
                "sticker_strategy":        self.sticker_strategy,
                "sticker_placeholder":     self.sticker_placeholder,
                "emoji_sensitive_dedup":   self.emoji_sensitive_dedup,
                "fuzzy_length_tolerance":  self.fuzzy_length_tolerance,
            },
        )

        df = df.copy()
        df, report = self._remove_empty(df, report)
        df, report = self._handle_stickers(df, report)
        df, report = self._remove_too_short(df, report)
        df, report = self._remove_emoji_only(df, report)
        df, report = self._remove_duplicates(df, report)

        df = df.reset_index(drop=True)
        report.output_records = len(df)
        return df, report.finalize()

    # ------------------------------------------------------------------ #
    # FILTER STEPS — each returns (df, report). NO TEXT IS MUTATED.
    # ------------------------------------------------------------------ #
    def _remove_empty(self, df: pd.DataFrame, report: PurityReport):
        text = df[self.text_column].fillna("").astype(str).str.strip()
        mask_remove = text.eq("")
        removed = df.loc[mask_remove, self.text_column].astype(str).tolist()
        report.removed_empty = len(removed)
        self._capture_samples(report, "empty", removed)
        return df.loc[~mask_remove], report

    def _handle_stickers(self, df: pd.DataFrame, report: PurityReport):
        """
        v3: 'keep' is a no-op (Safety Rule). 'drop' filters sticker-only rows
        without ever modifying text.
        """
        if self.sticker_strategy == "keep":
            return df, report

        # sticker_strategy == "drop"
        text = df[self.text_column].fillna("").astype(str)
        contains_sticker = text.apply(lambda t: bool(_STICKER_RE.search(t)))

        def is_sticker_only(t: str) -> bool:
            stripped = _STICKER_RE.sub("", str(t))
            return not has_letters_or_digits(stripped)

        sticker_only = text.apply(is_sticker_only)
        mask_remove = contains_sticker & sticker_only
        removed = df.loc[mask_remove, self.text_column].astype(str).tolist()
        report.removed_sticker_placeholder = len(removed)
        self._capture_samples(report, "sticker_placeholder", removed)
        return df.loc[~mask_remove], report

    def _remove_too_short(self, df: pd.DataFrame, report: PurityReport):
        text = df[self.text_column].fillna("").astype(str).str.strip()
        mask_remove = text.str.len() < self.min_length
        removed = df.loc[mask_remove, self.text_column].astype(str).tolist()
        report.removed_too_short = len(removed)
        self._capture_samples(report, "too_short", removed)
        return df.loc[~mask_remove], report

    def _remove_emoji_only(self, df: pd.DataFrame, report: PurityReport):
        text = df[self.text_column].fillna("").astype(str)
        mask_remove = ~text.apply(has_letters_or_digits)
        removed = df.loc[mask_remove, self.text_column].astype(str).tolist()
        report.removed_emoji_only = len(removed)
        self._capture_samples(report, "emoji_only", removed)
        return df.loc[~mask_remove], report

    def _remove_duplicates(self, df: pd.DataFrame, report: PurityReport):
        strategy = self.dedup_strategy
        if strategy == "exact":
            df, removed = self._dedup_by_key(df, key_fn=lambda t: t)
        elif strategy == "normalized_hash":
            df, removed = self._dedup_by_key(
                df,
                key_fn=lambda t: build_dedup_key(
                    t, emoji_sensitive=self.emoji_sensitive_dedup
                ),
            )
        else:                                       # fuzzy
            df, removed, n_compared = self._dedup_fuzzy(df)
            report.fuzzy_comparisons_performed = n_compared
        report.removed_duplicates = len(removed)
        self._capture_samples(report, "duplicates", removed)
        return df, report

    # ------------------------------------------------------------------ #
    # DEDUP IMPLEMENTATIONS
    # ------------------------------------------------------------------ #
    def _dedup_by_key(
        self,
        df: pd.DataFrame,
        key_fn: Callable[[str], str],
    ) -> Tuple[pd.DataFrame, List[str]]:
        text = df[self.text_column].fillna("").astype(str)
        keys = text.apply(lambda t: hashlib.md5(key_fn(t).encode("utf-8")).hexdigest())
        keep_mask = ~keys.duplicated(keep="first")
        removed = df.loc[~keep_mask, self.text_column].astype(str).tolist()
        return df.loc[keep_mask], removed

    def _dedup_fuzzy(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, List[str], int]:
        """
        v3 ±length-tolerance blocking.

        Each comment is compared against already-kept comments whose
        normalized length satisfies:
            |L_new - L_kept| / max(L_new, L_kept) <= fuzzy_length_tolerance

        Preserves "first-kept wins" ordering identical to v1/v2.
        Returns (kept_df, removed_texts, n_comparisons).
        """
        texts = df[self.text_column].fillna("").astype(str).tolist()
        normalized = [
            build_dedup_key(t, emoji_sensitive=self.emoji_sensitive_dedup)
            for t in texts
        ]

        tol = self.fuzzy_length_tolerance
        kept: List[Tuple[str, int]] = []          # (normalized_text, length)
        keep_idx: List[int] = []
        removed: List[str] = []
        n_compared = 0

        for i, norm_i in enumerate(normalized):
            len_i = len(norm_i)
            is_dup = False
            for kept_norm, kept_len in kept:
                # ±tol % length pruning — relative to the longer of the two
                denom = max(len_i, kept_len)
                if denom == 0:
                    rel_diff = 0.0
                else:
                    rel_diff = abs(len_i - kept_len) / denom
                if rel_diff > tol:
                    continue                       # skip — too different in length
                n_compared += 1
                if _similarity(norm_i, kept_norm) >= self.fuzzy_threshold:
                    is_dup = True
                    break
            if is_dup:
                removed.append(texts[i])
            else:
                keep_idx.append(i)
                kept.append((norm_i, len_i))

        return df.iloc[keep_idx], removed, n_compared

    # ------------------------------------------------------------------ #
    # INTERNAL
    # ------------------------------------------------------------------ #
    def _capture_samples(
        self,
        report: PurityReport,
        category: str,
        items: List[str],
    ) -> None:
        if not items:
            return
        report.samples_removed[category] = items[: self.sample_count]


# =============================================================================
# CONVENIENCE TOP-LEVEL FUNCTION
# =============================================================================
def clean_comments(
    df: pd.DataFrame,
    **kwargs,
) -> Tuple[pd.DataFrame, PurityReport]:
    """One-shot wrapper. All kwargs forwarded to CommentScrubber()."""
    return CommentScrubber(**kwargs).clean(df)


# =============================================================================
# CLI / DEMO — exercises every v3 upgrade
# =============================================================================
if __name__ == "__main__":
    demo = pd.DataFrame({
        "Comment": [
            # [1] Strict normalization → both hash to same
            "Coffee.Good is back",
            "Coffee Good is back",
            "قهوة لذيذة جداً!!!",
            "قهوة لذيذة جداً",

            # [2] Context-aware squashing — Arabic squashed, Latin/IDs preserved
            "لذيييييذ والله صراحة",            # Arabic 5ي → 2ي
            "لذييذ والله صراحة",               # already 2ي → same hash
            "cooool drink for sure",            # Latin: NOT squashed
            "Batch AAA-1234 arrived",           # ID: NOT squashed

            # [3] Stable emoji fingerprint — order-insensitive, count-sensitive
            "احب القهوة كثيراً 🔥❤️",
            "احب القهوة كثيراً ❤️🔥",          # same fingerprint (order)
            "احب القهوة كثيراً 🔥❤️❤️",        # different (extra ❤️)

            # noise
            "ok",
            "",
        ]
    })
    print(f"Input: {len(demo)} rows\n")
    clean_df, report = clean_comments(demo)
    print(report)
    print("\nKept rows (note: text is IDENTICAL to input — Safety Rule):")
    for _, row in clean_df.iterrows():
        print(f"  • {row['Comment']!r}")
