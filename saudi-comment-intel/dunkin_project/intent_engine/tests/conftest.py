"""
conftest.py — Shared pytest fixtures
=====================================

Provides reusable fixtures so individual test files stay focused on
behavior, not setup boilerplate.

Key fixtures:
  - project_root        Path to the intent_engine/ directory
  - artifacts_dir       Path to artifacts/ (uses the real v3.0 model)
  - clean_db            A fresh temporary predictions.db per test, with
                        checksums.json regenerated. Engine singleton is
                        reset, so each test starts from a known state.
  - seeded_db           clean_db + ~30 demo rows for analytics tests
  - engine              Constructed IntentEngine instance bound to clean_db
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def artifacts_dir(project_root: Path) -> Path:
    """The real v3.0 artifact directory. Read-only by tests."""
    return project_root / "artifacts"


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    """A unique predictions.db location per test."""
    return tmp_path / "predictions.db"


@pytest.fixture
def tmp_artifacts(tmp_path: Path, artifacts_dir: Path) -> Path:
    """A throwaway copy of the artifacts dir so a test can regenerate
    checksums.json without polluting the real one."""
    dst = tmp_path / "artifacts"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("intent_classifier_lr.joblib",
              "intent_label_encoder.joblib",
              "training_metadata.json"):
        shutil.copy2(artifacts_dir / f, dst / f)
    return dst


@pytest.fixture
def fresh_engine(tmp_artifacts: Path, tmp_db_path: Path, monkeypatch):
    """A fully constructed IntentEngine bound to throwaway paths.

    - Regenerates checksums.json in the tmp artifacts dir before construction.
    - Resets the singleton so each test gets a clean instance.
    - Tears down by resetting the singleton again.
    """
    from intent_engine import IntentEngine, _generate_checksums_manifest

    _generate_checksums_manifest(
        tmp_artifacts,
        ["intent_classifier_lr.joblib",
         "intent_label_encoder.joblib",
         "training_metadata.json"],
    )

    IntentEngine.reset_singleton()
    engine = IntentEngine(
        artifacts_dir=tmp_artifacts,
        db_path=tmp_db_path,
    )
    yield engine
    IntentEngine.reset_singleton()


@pytest.fixture
def seeded_db(fresh_engine, tmp_db_path: Path) -> Path:
    """Engine + ~30 demo predictions across 7 days. Used by analytics tests
    that need real data to query."""
    from analytics_utils import seed_demo_data, ensure_phase6_schema
    from intent_engine import _open_db

    # Make sure the predictions table exists before seeding (the engine
    # creates it lazily on first _persist; the seed function expects it).
    _open_db(tmp_db_path).close()

    n = seed_demo_data(tmp_db_path, n_days=7)
    assert n > 0, "demo seed must produce rows"
    ensure_phase6_schema(tmp_db_path)
    return tmp_db_path
