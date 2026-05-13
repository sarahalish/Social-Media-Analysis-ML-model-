# intent_engine

Production-hardened intent classification engine for Dunkin' KSA TikTok
comments, with calibration UI, executive BI dashboard, and active-learning
retraining sink.

- Engine version: **v2.2** · Model contract: **v3.0**
- Storage: SQLite (WAL + `BEGIN IMMEDIATE`)
- Integrity: SHA-256 trust anchor, strict-require
- Privacy: dual-write `text` / `masked_text` columns
- Schema validation: pydantic v2

---

## Quickstart

```bash
# 1. Install
make install

# 2. Bootstrap the SHA-256 trust anchor (one time per environment)
make bootstrap
git add artifacts/checksums.json && git commit -m 'Add trust anchor'

# 3. Seed demo data (optional — only if predictions.db is empty)
make seed

# 4. Launch a dashboard
make run-calibration      # ML / ops audience
make run-bi               # executive BI

# 5. Run tests
make test
```

Run `make help` to see every available task.

---

## File tree

```
intent_engine/
├── README.md                       # this file
├── Makefile                        # one-command tasks (make help)
├── pytest.ini
├── requirements.txt
├── .gitignore
│
├── intent_engine.py                # the inference engine (singleton, SQLite)
├── run_dashboard.py                # calibration dashboard (v2.2)
├── bi_dashboard.py                 # executive BI dashboard (Phase 6)
├── analytics_utils.py              # SQL views + read queries + TF-IDF
├── export_for_retraining.py        # active-learning CSV exporter
│
├── artifacts/                      # model artifacts (committed to VCS)
│   ├── intent_classifier_lr.joblib
│   ├── intent_label_encoder.joblib
│   ├── training_metadata.json
│   ├── checksums.json              # SHA-256 trust anchor (gitignored bootstrap)
│   └── _archive/                   # training-time files no longer loaded
│
├── data/                           # runtime data (gitignored)
│   └── predictions.db              # created by the engine on first write
│
├── docs/
│   └── reports/                    # bilingual HTML reports
│       ├── intent_engine_report.html         # v2.2 hardening
│       ├── intent_engine_phase6_report.html  # Phase 6 BI
│       ├── train_report.html
│       ├── intelligence_report.html
│       └── scrubbing_report.html
│
├── scripts/                        # operator-facing one-shots
│   ├── train_model.py              # retrain the v3.0 .joblib
│   ├── data_scrubbing.py           # upstream scrubbing pipeline
│   ├── comment_intelligence.py     # upstream intent annotator
│   ├── dunkin_data_generator.py    # synthetic data generator
│   ├── example_ml_usage.py
│   └── example_scrubbing.py
│
├── tests/                          # pytest suite
│   ├── conftest.py                 # shared fixtures (fresh_engine, seeded_db, ...)
│   ├── test_engine_validation.py   # pydantic + Unicode + soft-fail
│   ├── test_engine_persistence.py  # SQLite dual-write + integrity + concurrency
│   ├── test_engine_pii.py          # email / phone / Saudi-ID masking
│   ├── test_analytics_queries.py   # views + parameterized queries + TF-IDF
│   └── test_export_retraining.py   # CSV export + PII compliance
│
└── legacy/                         # archived earlier architecture
    └── inference_wrapper/
```

---

## Bootstrap workflow

The engine refuses to start without `artifacts/checksums.json` — the
SHA-256 trust anchor that proves the `.joblib` files haven't been
tampered with.

```bash
make bootstrap        # generates checksums.json from current artifacts
git add artifacts/checksums.json
git commit -m 'Add v3.0 artifact trust anchor'
```

On any subsequent change to the artifacts (retraining), re-run
`make bootstrap` and commit the new checksums.json.

---

## Testing

The test suite is pytest-based. Fixtures in `tests/conftest.py` build a
fresh engine bound to a tmp directory for every test — no real DB is
ever touched.

```bash
make test            # full suite
make test-quick      # skips the slow concurrency test
make test-verbose    # full pytest -vv output
```

Tests are organized by concern:

| File                              | Covers                                                  |
|-----------------------------------|---------------------------------------------------------|
| test_engine_validation.py         | pydantic schema · Unicode poisoning guard · soft-fail   |
| test_engine_persistence.py        | strict-require · SHA-256 tamper · dual-write · WAL      |
| test_engine_pii.py                | email / Saudi mobile / Saudi ID masking patterns        |
| test_analytics_queries.py         | views · date filters · TF-IDF · materialized table      |
| test_export_retraining.py         | CSV format · gold-label override · PII compliance       |

---

## Documents

Bilingual EN/AR HTML reports describing each phase:

- `docs/reports/intent_engine_report.html` — v2.2 hardening (SQLite, strict
  checksums, dual-write masked text)
- `docs/reports/intent_engine_phase6_report.html` — Phase 6 BI (analytics
  views, executive dashboard, active-learning sink)
- `docs/reports/train_report.html` — v3.0 training run
- `docs/reports/intelligence_report.html` — upstream intent annotator
- `docs/reports/scrubbing_report.html` — upstream data-scrubbing

---

## Quick reference

| Task                                  | Command                                |
|---------------------------------------|----------------------------------------|
| Install dependencies                  | `make install`                         |
| Generate SHA-256 trust anchor         | `make bootstrap`                       |
| Create Phase-6 schema (idempotent)    | `make ensure-schema`                   |
| Seed demo predictions                 | `make seed`                            |
| Run calibration dashboard             | `make run-calibration`                 |
| Run executive BI dashboard            | `make run-bi`                          |
| Refresh daily_summary materialized    | `make refresh-summary`                 |
| Export VERIFIED reviews → CSV         | `make export`                          |
| Run full test suite                   | `make test`                            |
| Remove caches                         | `make clean`                           |
| Remove runtime DB + CSVs              | `make clean-data`                      |
| Nuke everything (re-bootstrap needed) | `make nuke`                            |
