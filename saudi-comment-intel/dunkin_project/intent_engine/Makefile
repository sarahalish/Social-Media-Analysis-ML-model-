# intent_engine — common operator tasks
# Run `make help` to see what's available.

.PHONY: help install bootstrap test test-quick seed run-calibration run-bi \
        ensure-schema refresh-summary export clean clean-data nuke

PYTHON ?= python

help:                       ## Print this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------
install:                    ## Install all dependencies (incl. pytest)
	$(PYTHON) -m pip install -r requirements.txt

bootstrap:                  ## One-time: generate artifacts/checksums.json
	$(PYTHON) intent_engine.py --generate-checksums
	@echo "Commit artifacts/checksums.json to version control."

# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------
run-calibration:            ## Launch the calibration dashboard (v2.2)
	streamlit run run_dashboard.py

run-bi:                     ## Launch the executive BI dashboard (Phase 6)
	streamlit run bi_dashboard.py

# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
ensure-schema:              ## Idempotent: create Phase-6 views + human_reviews
	$(PYTHON) analytics_utils.py --ensure-schema

refresh-summary:            ## Re-materialize daily_summary from v_daily_summary
	$(PYTHON) analytics_utils.py --refresh-summary

seed:                       ## Seed ~60 demo predictions for the BI dashboard
	$(PYTHON) analytics_utils.py --seed-demo --seed-days 14

export:                     ## Export VERIFIED reviews → retraining CSV
	$(PYTHON) export_for_retraining.py

# -----------------------------------------------------------------------------
# Test
# -----------------------------------------------------------------------------
test:                       ## Run the full pytest suite
	$(PYTHON) -m pytest

test-quick:                 ## Run the suite without the slow concurrency test
	$(PYTHON) -m pytest -k "not concurrency"

test-verbose:               ## Run pytest with full output
	$(PYTHON) -m pytest -vv

# -----------------------------------------------------------------------------
# Cleanup
# -----------------------------------------------------------------------------
clean:                      ## Remove __pycache__, .pyc files, .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

clean-data:                 ## Remove runtime DB + CSV exports (KEEP checksums)
	rm -f data/predictions.db data/predictions.db-wal data/predictions.db-shm
	rm -f retraining_export_*.csv

nuke: clean clean-data      ## clean + clean-data + remove checksums.json
	rm -f artifacts/checksums.json
	@echo "Trust anchor removed. Re-run 'make bootstrap' before next launch."
