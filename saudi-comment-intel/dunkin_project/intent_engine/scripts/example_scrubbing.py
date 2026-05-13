"""
example_scrubbing.py
====================
End-to-end demo of `data_scrubbing.CommentScrubber` plugged into the
project's existing data generator.

Workflow:
    1. Generate 500 clean synthetic comments via DunkinSyntheticDataGenerator
    2. Inject realistic noise (exact dupes, near-dupes, emoji-only,
       too-short, sticker-only) to simulate the messiness of a real scrape
    3. Run the scrubber with the default strategy (normalized_hash)
    4. Re-run with the fuzzy strategy for comparison
    5. Save the cleaned dataset + purity report to disk

This file is the canonical example of how scrubbing fits BEFORE the
annotation / training stages of the ML pipeline.

Run:
    python example_scrubbing.py
"""

from pathlib import Path

import pandas as pd

from dunkin_data_generator import DunkinSyntheticDataGenerator
from data_scrubbing import CommentScrubber, clean_comments


# ---------------------------------------------------------------------------
# Noise injection — simulates messy real-world scraped data
# ---------------------------------------------------------------------------
def inject_noise(clean_df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """
    Take a clean DataFrame and contaminate it with the kinds of garbage
    a real TikTok scraper picks up.
    """
    rng = pd.Series(range(len(clean_df))).sample(frac=1, random_state=seed).tolist()

    # 20 exact duplicates — same row repeated
    exact_dupes = clean_df.iloc[rng[:20]].copy()

    # 10 near-duplicates — same comment with extra trailing emojis
    near_dupes = clean_df.iloc[rng[20:30]].copy()
    near_dupes["Comment"] = near_dupes["Comment"].astype(str) + " 😍🔥"

    # 5 Arabic-typo near-dupes (ة→ه, أ→ا) — caught only by normalized_hash
    typo_dupes = clean_df.iloc[rng[30:35]].copy()
    typo_dupes["Comment"] = (
        typo_dupes["Comment"].astype(str)
        .str.replace("ة", "ه")
        .str.replace("أ", "ا")
    )

    # Noise rows — share schema with the generator so concat works clean
    template_row = clean_df.iloc[0].to_dict()
    def noise_row(comment: str):
        r = template_row.copy()
        r["Comment"] = comment
        return r

    noise_rows = pd.DataFrame([
        noise_row("🔥🔥🔥🔥🔥"),                         # emoji_only
        noise_row("😍😍😍😍😍😍😍"),                       # emoji_only
        noise_row("❤️❤️❤️❤️❤️❤️"),                          # emoji_only
        noise_row("👍👍👍👍👍"),                           # emoji_only (also short)
        noise_row("🩷🧡🩷🧡🩷🧡🩷🧡"),                      # emoji_only
        noise_row("ok"),                                # too_short
        noise_row("اي"),                                # too_short
        noise_row(""),                                  # empty
        noise_row("   "),                               # whitespace-only
        noise_row("[Sticker]"),                         # sticker only (also short)
        noise_row("[Sticker][Sticker][Sticker]"),       # sticker only
        noise_row("[Sticker] 😍😍😍"),                    # sticker + emoji only
    ])

    dirty = pd.concat(
        [clean_df, exact_dupes, near_dupes, typo_dupes, noise_rows],
        ignore_index=True,
    )
    return dirty


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)

    # 1. Generate clean synthetic data ---------------------------------
    gen = DunkinSyntheticDataGenerator(seed=42)
    clean_df = gen.generate(n_samples=500)
    print(f"[step 1] generated {len(clean_df):>4} clean comments")

    # 2. Inject noise to simulate real-world scrape --------------------
    dirty_df = inject_noise(clean_df)
    print(f"[step 2] injected noise → {len(dirty_df):>4} dirty rows total "
          f"(+{len(dirty_df) - len(clean_df)} contaminants)")

    # 3. Default scrub: normalized_hash --------------------------------
    print("\n" + "=" * 64)
    print("RUN 1 — default strategy: normalized_hash")
    print("=" * 64)
    scrubber = CommentScrubber(min_length=10, dedup_strategy="normalized_hash")
    clean_default, report_default = scrubber.clean(dirty_df)
    print(report_default)

    # 4. Compare: fuzzy strategy (slower, catches paraphrases) ---------
    print("\n" + "=" * 64)
    print("RUN 2 — fuzzy strategy (threshold = 90)")
    print("=" * 64)
    clean_fuzzy, report_fuzzy = clean_comments(
        dirty_df,
        dedup_strategy="fuzzy",
        fuzzy_threshold=90,
    )
    print(report_fuzzy)

    # 5. Side-by-side summary ------------------------------------------
    print("\n" + "=" * 64)
    print("STRATEGY COMPARISON")
    print("=" * 64)
    summary = pd.DataFrame({
        "normalized_hash": [
            report_default.input_records,
            report_default.output_records,
            report_default.removed_duplicates,
            f"{report_default.removal_rate:.2%}",
        ],
        "fuzzy (≥90)": [
            report_fuzzy.input_records,
            report_fuzzy.output_records,
            report_fuzzy.removed_duplicates,
            f"{report_fuzzy.removal_rate:.2%}",
        ],
    }, index=["input", "output", "dup. removed", "removal rate"])
    print(summary.to_string())

    # 6. Persist clean data + report -----------------------------------
    clean_default.to_csv(out_dir / "scrubbed_dunkin_tiktok.csv",
                         index=False, encoding="utf-8-sig")
    report_default.to_dataframe().to_csv(out_dir / "purity_report.csv",
                                         index=False, encoding="utf-8-sig")
    with open(out_dir / "purity_report.json", "w", encoding="utf-8") as f:
        f.write(report_default.to_json())

    print(f"\nArtifacts written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
