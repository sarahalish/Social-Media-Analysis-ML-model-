"""
export_for_retraining.py — Active Learning Sink
================================================

Extracts reviewer-VERIFIED predictions from predictions.db as a CSV
ready for the next training cycle.

PII compliance:
  By default this exports `masked_text` only — raw `text` (which may
  contain unredacted PII) stays inside the controlled DB. The
  --include-raw flag is available for audited internal use only; it
  prints a prominent warning and requires explicit invocation.

Inputs:
  predictions.db (Phase-6 schema with human_reviews table)

Outputs:
  retraining_export_YYYYMMDD_HHMMSS.csv  (one row per LATEST-reviewed
  prediction with VERIFIED status; gold_label = corrected_label if set,
  else predicted_intent).

Usage:
  python export_for_retraining.py
  python export_for_retraining.py --include-rejected
  python export_for_retraining.py --output /tmp/train.csv
  python export_for_retraining.py --db-path /path/to/predictions.db
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from analytics_utils import open_db_readonly, fetch_verified_for_retraining


_HEADER_COMMENT = (
    "# Active-learning export from intent_engine v2.2 predictions.db\n"
    "# Generated: {when}\n"
    "# Source query: v_latest_review JOIN predictions\n"
    "# Text column: {text_col} ({pii_status})\n"
    "# Row count: {n}\n"
    "# Gold label rule: corrected_label IF reviewer provided one, "
    "ELSE predicted_intent\n"
)


def _default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path(f"retraining_export_{stamp}.csv")


def main(argv: list[str] | None = None) -> int:
    # Default DB path comes from the engine so all CLIs agree on location
    sys.path.insert(0, str(Path(__file__).parent))
    from intent_engine import DEFAULT_DB_PATH

    p = argparse.ArgumentParser(
        description="Export VERIFIED predictions for the next training cycle.",
    )
    p.add_argument("--db-path", default=str(DEFAULT_DB_PATH),
                   help=f"Path to predictions.db (default: {DEFAULT_DB_PATH})")
    p.add_argument("--output", "-o", type=str, default=None,
                   help="Output CSV path. Default: retraining_export_<UTC>.csv")
    p.add_argument("--include-rejected", action="store_true",
                   help="Also include REJECTED rows (for hard-negative mining). "
                        "Each row's human_status column tells you which is which.")
    p.add_argument("--include-raw", action="store_true",
                   help="DANGEROUS: also include the raw `text` column "
                        "(unredacted PII). Use only inside the controlled "
                        "environment with audit. Default: masked_text only.")

    args = p.parse_args(argv)
    db = Path(args.db_path)
    if not db.exists():
        print(f"ERROR: predictions.db not found at {db}", file=sys.stderr)
        return 2

    out_path = Path(args.output) if args.output else _default_output_path()

    conn = open_db_readonly(db)
    try:
        df = fetch_verified_for_retraining(conn,
                                            include_rejected=args.include_rejected)
        if args.include_raw:
            print("⚠  --include-raw: exporting RAW text column (unredacted PII).")
            print("   Ensure this CSV stays inside the controlled environment.")
            raw_df = conn.execute(
                f"""
                SELECT p.id, p.text AS raw_text
                FROM   predictions p
                JOIN   v_latest_review r ON r.prediction_id = p.id
                WHERE  r.human_status IN ({"'VERIFIED','REJECTED'"
                                          if args.include_rejected
                                          else "'VERIFIED'"})
                """,
            ).fetchall()
            id_to_raw = {r["id"]: r["raw_text"] for r in raw_df}
            df.insert(3, "raw_text",
                       df["prediction_id"].map(id_to_raw).fillna(""))
    finally:
        conn.close()

    if df.empty:
        print(
            f"No VERIFIED predictions found in {db}.\n"
            f"Mark predictions as VERIFIED via the BI dashboard's "
            f"Active Learning panel before exporting."
        )
        return 1

    text_col = "masked_text" if not args.include_raw else "masked_text + raw_text"
    pii_status = ("PII-masked" if not args.include_raw
                  else "INCLUDES UNREDACTED PII — handle with care")

    header = _HEADER_COMMENT.format(
        when=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        text_col=text_col,
        pii_status=pii_status,
        n=len(df),
    )
    with out_path.open("w", encoding="utf-8", newline="") as f:
        f.write(header)
        df.to_csv(f, index=False)

    print(f"✓ exported {len(df)} verified rows → {out_path}")
    print(f"  columns: {list(df.columns)}")
    if args.include_raw:
        print(f"  ⚠  contains raw_text — PII handling required")
    return 0


if __name__ == "__main__":
    sys.exit(main())
