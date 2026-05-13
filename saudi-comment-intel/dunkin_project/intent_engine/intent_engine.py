"""
intent_engine.py  v2.2 — Production-Hardened Intelligence Core
==============================================================

Δ from v2.1 (per the operator's explicit answers):

  1. PERSISTENCE → SQLite
       JSONL is replaced by predictions.db. The engine uses the stdlib
       sqlite3 module with BEGIN IMMEDIATE / WAL mode for safe concurrent
       writes — no portalocker, no external lock library. The dashboard
       reads via pd.read_sql_query for indexed scans.

       An old predictions_log.jsonl is NOT auto-migrated. Run
       `python intent_engine.py --migrate-jsonl <path>` once to import
       legacy data.

  2. INTEGRITY → strict-require
       The engine refuses to start unless artifacts/checksums.json
       already exists. To bootstrap a fresh deployment, run
       `python intent_engine.py --generate-checksums` ONCE per artifact
       set, then commit checksums.json to version control.

  3. PII MASKING → dual-write
       Every persisted row stores BOTH `text` (sanitized) AND
       `masked_text` (PII-redacted AND sanitized). The dashboard
       renders masked_text directly — no per-render masking cost.
       JSONL semantics of "raw remains recoverable" are preserved.

  4. STRICT TYPING — pydantic ClassifyRequest unchanged from v2.1
  5. LOG SANITIZATION    — _sanitize_for_log() unchanged from v2.1
  6. GRACEFUL PARTIAL FAILURE — unchanged from v2.1
  7. gc.collect() + try/finally — unchanged from v2.1

Public API (backward-compatible — same dict shape, same methods).

Bootstrap on a fresh deploy:
    python intent_engine.py --generate-checksums
    git add artifacts/checksums.json
    git commit -m 'Add v3.0 artifact trust anchor'
    streamlit run run_dashboard.py
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import re
import sqlite3
import string
import sys
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator


# =============================================================================
# CONSTANTS
# =============================================================================
ENGINE_VERSION             = "2.2"
MODEL_CONTRACT_VERSION     = "3.0"

DEFAULT_ARTIFACTS_DIR      = Path(__file__).parent / "artifacts"
DEFAULT_MODEL_FILE         = "intent_classifier_lr.joblib"
DEFAULT_ENCODER_FILE       = "intent_label_encoder.joblib"
DEFAULT_METADATA_FILE      = "training_metadata.json"
DEFAULT_CHECKSUMS_FILE     = "checksums.json"
DEFAULT_DB_PATH            = Path(__file__).parent / "data" / "predictions.db"

AUTO_CONFIDENCE_THRESHOLD  = 0.70
MAX_TEXT_LENGTH            = 10_000

# Unicode poisoning guard (input validation, normalize-then-block)
_BIDI_OVERRIDE_CODEPOINTS = {
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
    0x2066, 0x2067, 0x2068, 0x2069,
}
_BOM = 0xFEFF
_DANGEROUS_FORMAT_CATEGORIES = {"Cc", "Cf"}
_ALLOWED_FORMAT_CODEPOINTS = {0x200C, 0x200D, 0x200E, 0x200F, 0x00AD}
_BENIGN_CONTROL_CODEPOINTS = {0x09, 0x0A, 0x0D}

# Log sanitization (defense in depth, applied to EVERY persisted string)
_LOG_REPLACE_CHAR = "\uFFFD"
_LOG_STRIP_CODEPOINTS = (
    _BIDI_OVERRIDE_CODEPOINTS
    | {_BOM}
    | set(range(0x00, 0x20))
    | set(range(0x7F, 0xA0))
)
_LOG_KEEP_DESPITE_RANGE = {0x09}

# Arabic normalization
_TATWEEL_CODEPOINT = 0x0640
_WHITESPACE_RUN_RE = re.compile(r"\s+", flags=re.UNICODE)

# Feature regexes (mirror train_model.py v3.0)
_EMOJI_RE = re.compile(
    "[" "\U0001F300-\U0001F5FF" "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF" "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF" "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF" "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF" "\u2600-\u26FF" "\u2700-\u27BF" "]",
    flags=re.UNICODE,
)
_PUNCT_CHARS = set(string.punctuation) | set("،؛؟…«»""''‐‑‒–—")

# PII patterns — Saudi consumer-data focused. Order matters: most specific first.
_PII_PATTERNS: Tuple[Tuple[str, "re.Pattern", str], ...] = (
    ("EMAIL",
     re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
     "[EMAIL]"),
    ("SAUDI_ID",
     re.compile(r"\b[12]\d{9}\b"),
     "[SAUDI_ID]"),
    ("PHONE_SA",
     re.compile(r"(?<!\d)(?:\+?966[\s-]?|00966[\s-]?|0)?5\d[\s-]?\d{3}[\s-]?\d{4}(?!\d)"),
     "[PHONE]"),
    ("PHONE_INTL",
     re.compile(r"\+\d{1,3}[\s-]?\d{3,4}[\s-]?\d{3,4}[\s-]?\d{3,4}\b"),
     "[PHONE]"),
)


# =============================================================================
# LOGGING
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-7s intent_engine :: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("intent_engine")


# =============================================================================
# EXCEPTIONS
# =============================================================================
class ArtifactMissingError(RuntimeError):
    """Required artifact file not found at construction."""


class VersionMismatchError(RuntimeError):
    """Model metadata version != engine contract version."""


class IntegrityError(RuntimeError):
    """SHA-256 mismatch OR checksums.json missing under strict-require."""


# =============================================================================
# PYDANTIC INPUT SCHEMA
# =============================================================================
class ClassifyRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)
    sentiment_score: int = Field(default=3, ge=1, le=5)

    @field_validator("text")
    @classmethod
    def _text_not_empty_after_strip(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return v


# =============================================================================
# SANITIZATION + PII MASKING (module-level so dashboard can import)
# =============================================================================
def sanitize_for_log(value: Any) -> Any:
    """Strip control chars, line breaks, BiDi overrides before any sink."""
    if not isinstance(value, str) or not value:
        return value
    out = []
    for ch in value:
        cp = ord(ch)
        if cp in _LOG_KEEP_DESPITE_RANGE:
            out.append(ch)
        elif cp in _LOG_STRIP_CODEPOINTS:
            out.append(_LOG_REPLACE_CHAR)
        else:
            cat = unicodedata.category(ch)
            if cat in _DANGEROUS_FORMAT_CATEGORIES and cp not in _ALLOWED_FORMAT_CODEPOINTS:
                out.append(_LOG_REPLACE_CHAR)
            else:
                out.append(ch)
    return "".join(out)


def mask_pii(text: Any) -> str:
    """Redact email, Saudi mobile, Saudi national ID, intl phone patterns."""
    if not isinstance(text, str):
        return "" if text is None else str(text)
    out = text
    for _label, pattern, replacement in _PII_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


# =============================================================================
# SOFT-FAIL CANONICAL SHAPES
# =============================================================================
def _make_soft_fail(text: Any, reason: str) -> Dict[str, Any]:
    return {
        "text":              text if isinstance(text, str) else repr(text)[:1000],
        "predicted_intent":  "UNKNOWN",
        "confidence":        0.0,
        "status":            "HITL_REQUIRED",
        "hitl_status":       "HITL_REQUIRED",
        "reason":            reason,
        "all_probabilities": {},
        "normalized_text":   None,
        "engine_version":    ENGINE_VERSION,
        "model_version":     MODEL_CONTRACT_VERSION,
        "timestamp":         datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _make_success(text: str, normalized: str, predicted_intent: str,
                  confidence: float, all_probabilities: Dict[str, float],
                  model_version: str) -> Dict[str, Any]:
    status = "AUTO" if confidence > AUTO_CONFIDENCE_THRESHOLD else "HITL_REQUIRED"
    return {
        "text":              text,
        "normalized_text":   normalized,
        "predicted_intent":  predicted_intent,
        "confidence":        round(float(confidence), 4),
        "status":            status,
        "hitl_status":       status,
        "reason":            None if status == "AUTO" else (
            f"confidence {confidence:.4f} <= threshold {AUTO_CONFIDENCE_THRESHOLD}"
        ),
        "all_probabilities": {k: round(float(v), 4) for k, v in all_probabilities.items()},
        "engine_version":    ENGINE_VERSION,
        "model_version":     model_version,
        "timestamp":         datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# =============================================================================
# SHA-256 INTEGRITY — strict-require posture
# =============================================================================
def _sha256_of_file(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_artifact_integrity_strict(
    artifacts_dir: Path,
    files_to_check: Sequence[str],
    checksums_filename: str = DEFAULT_CHECKSUMS_FILE,
) -> Dict[str, str]:
    """Strict-require: checksums.json MUST exist. Engine refuses to start
    if it is missing, corrupt, or has an entry mismatching the actual file.

    To bootstrap, run `python intent_engine.py --generate-checksums` once,
    then commit the generated file to version control.
    """
    checksums_path = artifacts_dir / checksums_filename
    if not checksums_path.exists():
        raise IntegrityError(
            f"REFUSING TO START: trust anchor {checksums_path} is missing.\n"
            f"This is the strict-require security posture: the engine never "
            f"auto-generates checksums at runtime.\n"
            f"To bootstrap a new deployment:\n"
            f"    python {Path(__file__).name} --generate-checksums\n"
            f"Then commit {checksums_filename} to version control. "
            f"All future loads will verify against it."
        )
    try:
        with checksums_path.open(encoding="utf-8") as f:
            trusted = json.load(f)
    except json.JSONDecodeError as e:
        raise IntegrityError(
            f"checksums.json is corrupt: {e}. "
            f"Delete it and regenerate with --generate-checksums, "
            f"then re-commit to VCS."
        ) from e
    if not isinstance(trusted, dict):
        raise IntegrityError(
            f"checksums.json must be a JSON object {{filename: sha256}}, "
            f"got {type(trusted).__name__}"
        )

    verified: Dict[str, str] = {}
    for fname in files_to_check:
        fpath = artifacts_dir / fname
        if not fpath.exists():
            raise IntegrityError(f"Required artifact missing on disk: {fpath}")
        actual = _sha256_of_file(fpath)
        expected = trusted.get(fname)
        if expected is None:
            raise IntegrityError(
                f"Artifact {fname!r} has no entry in checksums.json. "
                f"Possible model-swap attack — refusing to load. "
                f"If this is a legitimate update, regenerate checksums.json "
                f"with --generate-checksums and commit it to VCS."
            )
        if actual.lower() != str(expected).lower():
            raise IntegrityError(
                f"SHA-256 mismatch for {fname!r}:\n"
                f"  expected: {expected}\n"
                f"  actual:   {actual}\n"
                f"Possible tampering or Pickle Injection attack — refusing to load."
            )
        verified[fname] = actual

    log.info("✓ Integrity verified — %d artifact(s) match checksums.json",
             len(verified))
    return verified


def _generate_checksums_manifest(
    artifacts_dir: Path,
    files_to_check: Sequence[str],
    checksums_filename: str = DEFAULT_CHECKSUMS_FILE,
) -> Path:
    """One-shot bootstrap: compute SHA-256 of each artifact and write
    checksums.json. Only called by the --generate-checksums CLI flag —
    NEVER by the engine's load path."""
    checksums_path = artifacts_dir / checksums_filename
    if checksums_path.exists():
        log.warning(
            "checksums.json already exists at %s — overwriting. "
            "Make sure you intend to re-establish the trust anchor.",
            checksums_path,
        )
    generated: Dict[str, str] = {}
    for fname in files_to_check:
        fpath = artifacts_dir / fname
        if not fpath.exists():
            raise ArtifactMissingError(
                f"Cannot generate checksum: {fpath} does not exist"
            )
        generated[fname] = _sha256_of_file(fpath)

    manifest = {
        "_comment": (
            "Trust anchor for intent_engine SHA-256 integrity verification. "
            "Generated via --generate-checksums. COMMIT THIS FILE TO VCS."
        ),
        "_generated_at":   datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "_engine_version": ENGINE_VERSION,
        **generated,
    }
    checksums_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return checksums_path


# =============================================================================
# SQLITE PERSISTENCE LAYER
# =============================================================================
_SCHEMA_VERSION = 2

_DDL = f"""
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp        TEXT    NOT NULL,              -- inference time (when engine ran)
    text             TEXT,                          -- sanitized, raw (with PII)
    masked_text      TEXT,                          -- sanitized + PII-redacted
    normalized_text  TEXT,                          -- sanitized
    predicted_intent TEXT    NOT NULL,
    confidence       REAL    NOT NULL,
    status           TEXT    NOT NULL,              -- AUTO | HITL_REQUIRED
    reason           TEXT,                          -- sanitized
    engine_version   TEXT    NOT NULL,
    model_version    TEXT    NOT NULL,
    -- v2: source-data metadata (optional; NULL if input had no such column)
    source_likes     INTEGER,                       -- engagement count from source
    source_posted_at TEXT,                          -- when the comment was POSTED (vs. classified)
    source_author    TEXT,                          -- sanitized author handle / display name
    source_id        TEXT                           -- stable upstream ID (e.g. TikTok comment_id)
);
CREATE INDEX IF NOT EXISTS idx_pred_timestamp     ON predictions(timestamp);
CREATE INDEX IF NOT EXISTS idx_pred_status        ON predictions(status);
CREATE INDEX IF NOT EXISTS idx_pred_confidence    ON predictions(confidence);
CREATE INDEX IF NOT EXISTS idx_pred_posted_at     ON predictions(source_posted_at);
CREATE INDEX IF NOT EXISTS idx_pred_source_id     ON predictions(source_id);

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT OR REPLACE INTO schema_meta(key, value) VALUES
    ('schema_version', '{_SCHEMA_VERSION}'),
    ('created_at',     CURRENT_TIMESTAMP);
"""

# Columns that may be missing from a v1 (pre-Phase-6.5) predictions table.
# _open_db runs ALTER TABLE ADD COLUMN for each one, idempotently.
_V2_MIGRATION_COLUMNS = [
    ("source_likes",     "INTEGER"),
    ("source_posted_at", "TEXT"),
    ("source_author",    "TEXT"),
    ("source_id",        "TEXT"),
]


def _open_db(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection configured for safe concurrent writes.

    Uses WAL mode (writers don't block readers), BEGIN IMMEDIATE on every
    write (acquires the lock up front so two writers serialize cleanly
    instead of one rolling back), and busy_timeout for graceful waits.

    Idempotent migration:
      - executescript(_DDL) creates the table with v2 columns if it doesn't exist
      - For pre-existing v1 tables, ALTER TABLE ADD COLUMN backfills the v2
        metadata columns (source_likes, source_posted_at, source_author,
        source_id). Existing rows get NULL for these — the dashboard treats
        NULL as "no metadata available".
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(db_path),
        isolation_level=None,             # we manage transactions explicitly
        timeout=10.0,
        check_same_thread=False,          # singleton may be hit from threads
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")  # ms
    conn.executescript(_DDL)

    # v1 → v2 migration: add any columns that are missing from the
    # predictions table. PRAGMA table_info returns current columns; we
    # diff against the v2 set and run ALTER TABLE for each gap.
    existing_cols = {row["name"] for row in
                     conn.execute("PRAGMA table_info(predictions)")}
    for col_name, col_type in _V2_MIGRATION_COLUMNS:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type}")
            log.info("Schema migration: added column predictions.%s (%s)",
                     col_name, col_type)
    # Make sure schema_meta records the bump
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
        ("schema_version", str(_SCHEMA_VERSION)),
    )
    return conn


# =============================================================================
# THE SINGLETON ENGINE
# =============================================================================
class IntentEngine:
    """Process-wide singleton, hardened for production.

    Construction order:
      1. Validate artifact paths.
      2. STRICT-REQUIRE SHA-256 integrity check (raises if checksums.json
         is missing).
      3. joblib.load() — only after integrity passes.
      4. Open the SQLite predictions database (creates if absent).
    """

    _instance: Optional["IntentEngine"] = None
    _singleton_lock = threading.Lock()

    _shared_pipeline = None
    _shared_encoder  = None
    _shared_metadata: Dict[str, Any] = {}
    _shared_labels:   List[str]      = []
    _shared_checksums: Dict[str, str] = {}

    def __init__(
        self,
        artifacts_dir:  Union[str, Path] = DEFAULT_ARTIFACTS_DIR,
        model_file:     str = DEFAULT_MODEL_FILE,
        encoder_file:   str = DEFAULT_ENCODER_FILE,
        metadata_file:  str = DEFAULT_METADATA_FILE,
        checksums_file: str = DEFAULT_CHECKSUMS_FILE,
        db_path:        Union[str, Path] = DEFAULT_DB_PATH,
    ) -> None:
        self.artifacts_dir  = Path(artifacts_dir)
        self.model_file     = model_file
        self.encoder_file   = encoder_file
        self.metadata_file  = metadata_file
        self.checksums_file = checksums_file
        self.db_path        = Path(db_path)
        self._inference_lock = threading.RLock()

        if IntentEngine._instance is not None:
            log.warning(
                "Direct IntentEngine() construction. "
                "Use IntentEngine.get_instance()."
            )

        self._validate_artifact_paths()
        self._verify_integrity_and_load()
        # DB is opened lazily per write; the connection is not held by the
        # singleton because sqlite3 connections aren't well-suited to long
        # multi-thread lifetimes. Each _persist() call opens, writes,
        # closes — overhead is microseconds with WAL mode.

    @classmethod
    def get_instance(cls, **kwargs) -> "IntentEngine":
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    cls._instance = cls(**kwargs)
        elif kwargs:
            log.warning("get_instance() called with kwargs after init; ignored: %s",
                        list(kwargs.keys()))
        return cls._instance

    @classmethod
    def reset_singleton(cls) -> None:
        with cls._singleton_lock:
            cls._instance         = None
            cls._shared_pipeline  = None
            cls._shared_encoder   = None
            cls._shared_metadata  = {}
            cls._shared_labels    = []
            cls._shared_checksums = {}
            gc.collect()

    # ------------------------------------------------------------------
    #  Construction-time
    # ------------------------------------------------------------------
    def _validate_artifact_paths(self) -> None:
        for fname in (self.model_file, self.encoder_file, self.metadata_file):
            p = self.artifacts_dir / fname
            if not p.exists():
                raise ArtifactMissingError(
                    f"Required artifact missing: {p}. "
                    f"Run train_model.py first (v{MODEL_CONTRACT_VERSION})."
                )

    def _verify_integrity_and_load(self) -> None:
        if IntentEngine._shared_pipeline is not None:
            log.info("Re-using cached singleton artifacts.")
            return
        t0 = time.perf_counter()
        files_to_check = [self.model_file, self.encoder_file, self.metadata_file]

        # STRICT: raises IntegrityError if checksums.json is missing.
        IntentEngine._shared_checksums = _verify_artifact_integrity_strict(
            self.artifacts_dir, files_to_check, self.checksums_file,
        )

        log.info("Loading artifacts from %s …", self.artifacts_dir)
        IntentEngine._shared_pipeline = joblib.load(
            self.artifacts_dir / self.model_file
        )
        IntentEngine._shared_encoder = joblib.load(
            self.artifacts_dir / self.encoder_file
        )
        with (self.artifacts_dir / self.metadata_file).open() as f:
            IntentEngine._shared_metadata = json.load(f)
        IntentEngine._shared_labels = list(IntentEngine._shared_encoder.classes_)

        model_version = str(IntentEngine._shared_metadata.get("version", "unknown"))
        if model_version != MODEL_CONTRACT_VERSION:
            IntentEngine._shared_pipeline  = None
            IntentEngine._shared_encoder   = None
            IntentEngine._shared_metadata  = {}
            IntentEngine._shared_labels    = []
            IntentEngine._shared_checksums = {}
            raise VersionMismatchError(
                f"Model artifact version {model_version!r} != engine contract "
                f"version {MODEL_CONTRACT_VERSION!r}. Refusing to start."
            )

        log.info("Loaded in %.2fs · labels=%s · version=%s",
                 time.perf_counter() - t0,
                 IntentEngine._shared_labels, model_version)

    # ------------------------------------------------------------------
    #  Arabic normalization
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_arabic(text: str) -> str:
        if not text:
            return text
        normalized = unicodedata.normalize("NFC", text)
        if chr(_TATWEEL_CODEPOINT) in normalized:
            normalized = normalized.replace(chr(_TATWEEL_CODEPOINT), "")
        return _WHITESPACE_RUN_RE.sub(" ", normalized).strip()

    # ------------------------------------------------------------------
    #  Input validation (normalize-then-block)
    # ------------------------------------------------------------------
    def _validate_input(self, text: Any) -> Tuple[Optional[str], Optional[str]]:
        if text is None:
            return None, "Input is null"
        if not isinstance(text, str):
            return None, f"Expected str, got {type(text).__name__}"

        normalized = self._normalize_arabic(text)
        if len(normalized) > MAX_TEXT_LENGTH:
            return None, f"Normalized length {len(normalized)} exceeds cap {MAX_TEXT_LENGTH}"
        if not normalized:
            return None, "Input is empty after normalization"

        for ch in normalized:
            cp = ord(ch)
            if cp in _BIDI_OVERRIDE_CODEPOINTS:
                return None, f"Contains BiDi override (U+{cp:04X}) — possible spoofing"
            if cp == _BOM:
                return None, f"Contains byte-order mark (U+{cp:04X})"
            if cp in _ALLOWED_FORMAT_CODEPOINTS or cp in _BENIGN_CONTROL_CODEPOINTS:
                continue
            cat = unicodedata.category(ch)
            if cat in _DANGEROUS_FORMAT_CATEGORIES:
                return None, (
                    f"Contains disallowed control/format char "
                    f"(U+{cp:04X}, category {cat})"
                )
        return normalized, None

    # ------------------------------------------------------------------
    #  Feature extractors
    # ------------------------------------------------------------------
    @staticmethod
    def _count_emojis(text: str) -> int:
        return len(_EMOJI_RE.findall(text))

    @staticmethod
    def _punctuation_density(text: str) -> float:
        if not text:
            return 0.0
        return sum(1 for c in text if c in _PUNCT_CHARS) / len(text)

    @staticmethod
    def _lexical_diversity(text: str) -> float:
        if not text:
            return 0.0
        return len(set(text)) / len(text)

    def _build_feature_row(self, text: str, sentiment_score: int) -> pd.DataFrame:
        return pd.DataFrame([{
            "text":                text,
            "comment_length":      len(text),
            "emoji_count":         self._count_emojis(text),
            "punctuation_density": self._punctuation_density(text),
            "lexical_diversity":   self._lexical_diversity(text),
            "sentiment_score":     int(sentiment_score),
        }])

    # ------------------------------------------------------------------
    #  SQLite persistence (replaces v2.1 portalocker JSONL writer)
    # ------------------------------------------------------------------
    def _persist(self, result: Dict[str, Any]) -> None:
        """Insert one row into predictions.db with BEGIN IMMEDIATE so
        concurrent writers serialize cleanly instead of racing.

        Stores BOTH `text` (sanitized) AND `masked_text` (PII-redacted +
        sanitized) per the dual-write contract.

        Optional source metadata (likes/posted_at/author/source_id) is
        copied from result['_meta'] when present; absent → NULL columns.
        """
        # Sanitize THEN mask: sanitization runs first so PII regexes don't
        # try to interpret control bytes as part of an email/phone token.
        sanitized_text       = sanitize_for_log(result.get("text"))
        sanitized_normalized = sanitize_for_log(result.get("normalized_text"))
        sanitized_reason     = sanitize_for_log(result.get("reason"))
        sanitized_intent     = sanitize_for_log(result.get("predicted_intent"))
        sanitized_status     = sanitize_for_log(result.get("status"))

        # Apply PII mask to the user-visible text only (operator's choice:
        # reason is engine-generated and can't carry user PII).
        masked_text = mask_pii(sanitized_text) if isinstance(sanitized_text, str) else sanitized_text

        # Source metadata — optional. Sanitize the strings (author can carry
        # weird unicode), keep likes as int, posted_at as ISO string.
        meta = result.get("_meta") or {}
        source_likes     = meta.get("source_likes")
        source_posted_at = sanitize_for_log(meta.get("source_posted_at"))
        source_author    = sanitize_for_log(meta.get("source_author"))
        source_id        = sanitize_for_log(meta.get("source_id"))
        # Defensive int conversion — input may be float/str from pandas
        try:
            source_likes = int(source_likes) if source_likes is not None else None
        except (TypeError, ValueError):
            source_likes = None

        conn: Optional[sqlite3.Connection] = None
        try:
            conn = _open_db(self.db_path)
            # BEGIN IMMEDIATE acquires the RESERVED lock immediately so two
            # writers can't both decide to write — the loser waits up to
            # busy_timeout, the winner proceeds.
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO predictions
                    (timestamp, text, masked_text, normalized_text,
                     predicted_intent, confidence, status, reason,
                     engine_version, model_version,
                     source_likes, source_posted_at, source_author, source_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.get("timestamp"),
                    sanitized_text,
                    masked_text,
                    sanitized_normalized,
                    sanitized_intent,
                    float(result.get("confidence") or 0.0),
                    sanitized_status,
                    sanitized_reason,
                    result.get("engine_version"),
                    result.get("model_version"),
                    source_likes,
                    source_posted_at,
                    source_author,
                    source_id,
                ),
            )
            conn.execute("COMMIT;")
        except sqlite3.OperationalError as e:
            # Lock timeout or schema issue — log + carry on (soft-fail).
            log.warning("SQLite persist failed (operational): %s", e)
            if conn is not None:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
        except sqlite3.Error as e:
            log.warning("SQLite persist failed: %s", e)
            if conn is not None:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
        finally:
            if conn is not None:
                conn.close()

    # ------------------------------------------------------------------
    #  PUBLIC API
    # ------------------------------------------------------------------
    def classify_text(
        self, text: Any, sentiment_score: int = 3, persist: bool = True,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Classify one comment. Never raises on user input.

        Optional `meta` dict carries source-data metadata that gets persisted
        alongside the prediction but does NOT affect classification:
          - source_likes:     int — engagement count
          - source_posted_at: str — ISO date when the comment was POSTED
          - source_author:    str — author handle / display name
          - source_id:        str — stable upstream ID (e.g. TikTok comment_id)
        """
        X = None
        probs = None
        # Normalize meta to None or dict; never let it crash _persist
        meta = dict(meta) if isinstance(meta, dict) else None
        try:
            # 1. Pydantic schema validation.
            try:
                req = ClassifyRequest(text=text, sentiment_score=sentiment_score)
            except ValidationError as ve:
                first = ve.errors()[0] if ve.errors() else {"msg": "validation failed"}
                msg = f"Schema_Validation_Failed: {first.get('msg', 'invalid')}"
                result = _make_soft_fail(text, msg)
                if meta is not None:
                    result["_meta"] = meta
                if persist:
                    self._persist(result)
                return result

            # 2. Unicode poisoning check.
            normalized, error = self._validate_input(req.text)
            if error is not None:
                result = _make_soft_fail(req.text, error)
                if meta is not None:
                    result["_meta"] = meta
                if persist:
                    self._persist(result)
                return result

            # 3. Inference (inner try/finally frees intermediates on error).
            try:
                with self._inference_lock:
                    X = self._build_feature_row(normalized, req.sentiment_score)
                    probs = IntentEngine._shared_pipeline.predict_proba(X)[0]
                    pred_idx = int(np.argmax(probs))
                    confidence = float(probs[pred_idx])
                    predicted_intent = IntentEngine._shared_labels[pred_idx]
                    all_probs = {
                        lbl: float(p)
                        for lbl, p in zip(IntentEngine._shared_labels, probs)
                    }
            finally:
                del X, probs
                X = None
                probs = None

            result = _make_success(
                text             = req.text,
                normalized       = normalized,
                predicted_intent = predicted_intent,
                confidence       = confidence,
                all_probabilities= all_probs,
                model_version    = str(IntentEngine._shared_metadata.get("version")),
            )
            if meta is not None:
                result["_meta"] = meta
            if persist:
                self._persist(result)
            return result

        except Exception as e:                                  # noqa: BLE001
            log.error("Soft-fail caught: %s: %s", type(e).__name__, e)
            result = _make_soft_fail(
                text, f"Exception_Caught: {type(e).__name__}: {e}"
            )
            if meta is not None:
                result["_meta"] = meta
            if persist:
                try:
                    self._persist(result)
                except Exception:                                # noqa: BLE001
                    pass
            return result
        finally:
            gc.collect()

    def classify_batch(
        self,
        texts:            Sequence[Any],
        sentiment_scores: Optional[Sequence[int]] = None,
        persist:          bool = True,
        metas:            Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    ) -> List[Dict[str, Any]]:
        """Graceful partial failure: per-record exceptions never abort the batch.

        Optional `metas` is a parallel sequence (same length as texts) of
        source-metadata dicts. Each dict can contain source_likes,
        source_posted_at, source_author, source_id. Use None for rows
        with no metadata.
        """
        if sentiment_scores is None:
            sentiment_scores = [3] * len(texts)
        if len(texts) != len(sentiment_scores):
            raise ValueError(
                f"texts ({len(texts)}) and sentiment_scores "
                f"({len(sentiment_scores)}) must be same length"
            )
        if metas is not None and len(metas) != len(texts):
            raise ValueError(
                f"texts ({len(texts)}) and metas ({len(metas)}) "
                f"must be same length"
            )

        log.info("Batch start :: %d rows", len(texts))
        results: List[Dict[str, Any]] = []
        n_ok = n_failed = 0
        for idx, (t, s) in enumerate(zip(texts, sentiment_scores)):
            meta = metas[idx] if metas is not None else None
            try:
                r = self.classify_text(t, s, persist=persist, meta=meta)
                results.append(r)
                if r.get("status") == "AUTO":
                    n_ok += 1
            except Exception as e:                              # noqa: BLE001
                log.error("Batch record %d outer-caught: %s: %s",
                          idx, type(e).__name__, e)
                soft = _make_soft_fail(
                    t, f"Batch_Outer_Exception_Caught: {type(e).__name__}: {e}"
                )
                if meta is not None:
                    soft["_meta"] = meta
                results.append(soft)
                n_failed += 1

        log.info("Batch done :: %d AUTO · %d HITL · %d outer-failures · %d total",
                 n_ok, len(results) - n_ok - n_failed, n_failed, len(results))
        return results

    def info(self) -> Dict[str, Any]:
        # Cheap row count from the DB
        n_rows = 0
        if self.db_path.exists():
            try:
                conn = _open_db(self.db_path)
                n_rows = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
                conn.close()
            except sqlite3.Error:
                pass
        return {
            "engine_version":         ENGINE_VERSION,
            "model_contract_version": MODEL_CONTRACT_VERSION,
            "model_metadata_version": IntentEngine._shared_metadata.get("version"),
            "labels":                 IntentEngine._shared_labels,
            "auto_threshold":         AUTO_CONFIDENCE_THRESHOLD,
            "max_text_length":        MAX_TEXT_LENGTH,
            "artifacts_dir":          str(self.artifacts_dir),
            "db_path":                str(self.db_path),
            "predictions_rows":       n_rows,
            "verified_checksums":     IntentEngine._shared_checksums,
            "trained_at":             IntentEngine._shared_metadata.get("trained_at"),
            "library_versions":       IntentEngine._shared_metadata.get(
                "library_versions", {}
            ),
            "is_singleton":           IntentEngine._instance is self,
        }


# =============================================================================
# JSONL → SQLite ONE-SHOT MIGRATION (operator opt-in)
# =============================================================================
def migrate_jsonl_to_sqlite(jsonl_path: Path, db_path: Path) -> int:
    """Read a legacy predictions_log.jsonl and insert each record into the DB.

    Records that came from v2.0/v2.1 have no `masked_text` — we compute one
    on the fly using mask_pii(). All string fields are re-sanitized just in
    case the legacy JSONL contained pre-hardening bytes.

    Returns the number of rows inserted. Skips lines that fail to parse.
    """
    if not jsonl_path.exists():
        raise FileNotFoundError(f"No legacy JSONL at {jsonl_path}")

    conn = _open_db(db_path)
    inserted = 0
    skipped = 0
    try:
        conn.execute("BEGIN IMMEDIATE;")
        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                t  = sanitize_for_log(rec.get("text"))
                conn.execute(
                    """
                    INSERT INTO predictions
                        (timestamp, text, masked_text, normalized_text,
                         predicted_intent, confidence, status, reason,
                         engine_version, model_version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.get("timestamp"),
                        t,
                        mask_pii(t) if isinstance(t, str) else t,
                        sanitize_for_log(rec.get("normalized_text")),
                        sanitize_for_log(rec.get("predicted_intent") or "UNKNOWN"),
                        float(rec.get("confidence") or 0.0),
                        sanitize_for_log(rec.get("status") or "HITL_REQUIRED"),
                        sanitize_for_log(rec.get("reason")),
                        rec.get("engine_version") or "legacy",
                        rec.get("model_version") or "unknown",
                    ),
                )
                inserted += 1
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
    log.info("Migrated %d records (%d skipped) from %s → %s",
             inserted, skipped, jsonl_path, db_path)
    return inserted


# =============================================================================
# CLI
# =============================================================================
def _cli_generate_checksums(args: argparse.Namespace) -> int:
    """Bootstrap path — never run automatically, always operator-invoked."""
    artifacts_dir = Path(args.artifacts_dir or DEFAULT_ARTIFACTS_DIR)
    files = [DEFAULT_MODEL_FILE, DEFAULT_ENCODER_FILE, DEFAULT_METADATA_FILE]
    path = _generate_checksums_manifest(artifacts_dir, files)
    print(f"✓ wrote {path}")
    print(f"  Commit it now: git add {path} && git commit -m 'Add artifact trust anchor'")
    return 0


def _cli_migrate_jsonl(args: argparse.Namespace) -> int:
    jsonl = Path(args.migrate_jsonl)
    db    = Path(args.db_path or DEFAULT_DB_PATH)
    n = migrate_jsonl_to_sqlite(jsonl, db)
    print(f"✓ migrated {n} records from {jsonl} → {db}")
    return 0


def _cli_single(args: argparse.Namespace) -> int:
    engine = IntentEngine.get_instance()
    result = engine.classify_text(args.text, sentiment_score=args.sentiment)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "AUTO" else 1


# =============================================================================
# CSV COLUMN AUTO-DETECTION  (for --input mode)
# =============================================================================
# Maps lowercase aliases → canonical engine field. First match wins.
# Operators don't need to rename anything in their CSVs.
_CSV_COL_ALIASES: Dict[str, List[str]] = {
    "text":             ["text", "comment", "comment_text", "body", "content", "message"],
    "sentiment_score":  ["sentiment_score", "sentiment", "score"],
    "likes":            ["likes", "like_count", "num_likes", "engagement"],
    "posted_at":        ["posted_at", "date", "created_at", "timestamp", "post_date", "comment_date"],
    "author":           ["author", "name", "username", "handle", "user", "display_name"],
    "source_id":        ["source_id", "unique id", "unique_id", "comment_id", "id"],
}


def _detect_csv_columns(df: "pd.DataFrame") -> Dict[str, Optional[str]]:
    """For each canonical field, find the first matching column in df
    (case-insensitive, trims whitespace). Returns {canonical: actual_colname or None}."""
    # Build a lookup: stripped+lowered colname → original colname
    norm = {c.strip().lower(): c for c in df.columns}
    out: Dict[str, Optional[str]] = {}
    for canonical, aliases in _CSV_COL_ALIASES.items():
        out[canonical] = None
        for alias in aliases:
            if alias.lower() in norm:
                out[canonical] = norm[alias.lower()]
                break
    return out


def _coerce_posted_at(value: Any) -> Optional[str]:
    """Normalize a date/timestamp cell into ISO-8601 'YYYY-MM-DD HH:MM:SS' or None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        # Try pandas date parser — accepts most common formats
        try:
            ts = pd.to_datetime(s, errors="raise")
            return ts.isoformat(sep=" ", timespec="seconds")
        except (ValueError, TypeError):
            return s          # leave as-is; the dashboard will skip unparseable values
    try:
        ts = pd.to_datetime(value, errors="raise")
        return ts.isoformat(sep=" ", timespec="seconds")
    except Exception:                                          # noqa: BLE001
        return str(value)


def _cli_batch(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input, encoding="utf-8-sig")   # utf-8-sig strips BOM if present

    # Find which columns are which. Operator's CSV doesn't need exact names.
    cols = _detect_csv_columns(df)
    text_col = cols["text"]
    if text_col is None:
        print(
            "ERROR: input CSV must have a text-like column. Looked for any of: "
            f"{_CSV_COL_ALIASES['text']}. Found columns: {list(df.columns)}",
            file=sys.stderr,
        )
        return 2

    print(f"✓ Detected text column: {text_col!r}")
    meta_cols_found = []
    for canonical in ("likes", "posted_at", "author", "source_id"):
        if cols[canonical]:
            meta_cols_found.append(f"{canonical}={cols[canonical]!r}")
    if meta_cols_found:
        print(f"  Detected metadata: {', '.join(meta_cols_found)}")

    texts = df[text_col].tolist()
    sentiments = (
        df[cols["sentiment_score"]].fillna(3).astype(int).tolist()
        if cols["sentiment_score"] else [3] * len(texts)
    )

    # Build per-row metadata dicts only when at least one metadata column exists
    metas: Optional[List[Optional[Dict[str, Any]]]] = None
    if any(cols[k] for k in ("likes", "posted_at", "author", "source_id")):
        metas = []
        for _, row in df.iterrows():
            m: Dict[str, Any] = {}
            if cols["likes"]:
                v = row[cols["likes"]]
                try:
                    m["source_likes"] = int(v) if pd.notna(v) else None
                except (TypeError, ValueError):
                    m["source_likes"] = None
            if cols["posted_at"]:
                m["source_posted_at"] = _coerce_posted_at(row[cols["posted_at"]])
            if cols["author"]:
                v = row[cols["author"]]
                m["source_author"] = str(v).strip() if pd.notna(v) else None
            if cols["source_id"]:
                v = row[cols["source_id"]]
                m["source_id"] = str(v).strip() if pd.notna(v) else None
            metas.append(m or None)

    engine = IntentEngine.get_instance()
    results = engine.classify_batch(texts, sentiments, metas=metas)
    n_auto = sum(1 for r in results if r["status"] == "AUTO")
    print(f"✓ {len(results)} classified · {n_auto} AUTO · "
          f"{len(results)-n_auto} HITL_REQUIRED")
    print(f"  Persisted to: {engine.db_path}")
    return 0


def _cli_info(args: argparse.Namespace) -> int:
    engine = IntentEngine.get_instance()
    print(json.dumps(engine.info(), ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="IntentEngine v2.2 — SQLite + strict-checksums + dual-write masking",
    )
    p.add_argument("--text", type=str, help="Single text to classify")
    p.add_argument("--sentiment", type=int, default=3, help="Sentiment 1-5")
    p.add_argument("--input", type=str, help="CSV path (batch mode)")
    p.add_argument("--info", action="store_true", help="Print engine state")
    p.add_argument("--generate-checksums", action="store_true",
                   help="ONE-SHOT BOOTSTRAP: compute SHA-256 of artifacts "
                        "and write checksums.json. Commit the result to VCS.")
    p.add_argument("--artifacts-dir", type=str,
                   help="Override artifacts directory (for --generate-checksums)")
    p.add_argument("--migrate-jsonl", type=str,
                   help="Import a legacy predictions_log.jsonl into the SQLite DB")
    p.add_argument("--db-path", type=str,
                   help="Override predictions.db location (for --migrate-jsonl)")

    args = p.parse_args()
    if args.generate_checksums:  return _cli_generate_checksums(args)
    if args.migrate_jsonl:       return _cli_migrate_jsonl(args)
    if args.info:                return _cli_info(args)
    if args.text:                return _cli_single(args)
    if args.input:               return _cli_batch(args)
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
