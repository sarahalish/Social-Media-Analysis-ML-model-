"""
example_ml_usage.py
===================
Demonstrates the realistic ML workflow:

    1. Scrape → raw comments only (NO labels) — that's what real life gives you.
    2. Annotate → in production: humans / weak supervision / a pretrained
       sentiment model. Here we use the generator's oracle truth labels
       since this is synthetic data.
    3. Train  → TF-IDF + Logistic Regression sentiment baseline.
    4. Evaluate → stratified hold-out.
    5. Inference → apply the trained model to NEW unlabeled comments.

This mirrors how you would actually use the generator on a real project:
the raw DataFrame is the only thing your scraper produces; labels are an
artifact of the annotation step that comes after.

Run:
    python example_ml_usage.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from dunkin_data_generator import DunkinSyntheticDataGenerator


def main() -> None:
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. SCRAPE (simulated) — raw scraped-format DataFrame, no labels.
    # ------------------------------------------------------------------
    gen = DunkinSyntheticDataGenerator(seed=42)
    raw_df, truth_df = gen.generate(n_samples=500, with_truth=True)

    print("=== RAW SCRAPED DATA (no labels) ===")
    print("Columns:", list(raw_df.columns))
    print(raw_df.head(5).to_string(index=False))
    print(f"\n{len(raw_df)} comments scraped.")

    # Save the raw data exactly as a scraper would
    gen.save_csv(raw_df, out_dir / "scraped_dunkin_tiktok.csv")

    # ------------------------------------------------------------------
    # 2. ANNOTATE — in production this is humans / weak supervision /
    #    a pretrained sentiment model. Here we use the generator's
    #    oracle truth as a stand-in for the annotation step.
    # ------------------------------------------------------------------
    labeled_df = raw_df.copy()
    labeled_df["sentiment"] = truth_df["sentiment"].values
    # (dialect / topic available too if you want multi-task labels)

    print("\n=== AFTER ANNOTATION ===")
    print(labeled_df["sentiment"].value_counts().to_string())

    # ------------------------------------------------------------------
    # 3 + 4. TRAIN / EVALUATE — stratified 80/20 split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        labeled_df["Comment"],
        labeled_df["sentiment"],
        test_size=0.20,
        stratify=labeled_df["sentiment"],
        random_state=42,
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",      # char n-grams handle Arabic morphology well
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=2.0,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("\n=== Classification Report (sentiment) ===")
    print(classification_report(y_test, y_pred, digits=3))

    print("=== Confusion Matrix ===")
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels))

    joblib.dump(pipeline, out_dir / "sentiment_baseline.joblib")
    print(f"\nArtifacts saved to: {out_dir.resolve()}")

    # ------------------------------------------------------------------
    # 5. INFERENCE — pretend we just scraped NEW unlabeled comments and
    #    want our trained model to predict their sentiment.
    # ------------------------------------------------------------------
    new_scrape = gen.generate(n_samples=5)          # raw, no labels
    new_scrape["predicted_sentiment"] = pipeline.predict(new_scrape["Comment"])

    print("\n=== INFERENCE ON FRESH UNLABELED COMMENTS ===")
    print(new_scrape[["Unique ID", "Likes", "Comment", "predicted_sentiment"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
