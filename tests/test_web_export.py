"""The static web app's model export must be current and must reproduce the saved pipeline."""
from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from src import config
from src.data import load_raw, validate_and_clean
from src.export_web import WEB_DIR, _replay, build_all
from src.inference import ChurnModel


@pytest.fixture(scope="module")
def export() -> dict:
    return build_all()


def test_committed_web_export_is_current(export):
    """Re-training or re-evaluating without re-running `python -m src.export_web` fails here."""
    stale = [p.relative_to(config.PROJECT_ROOT).as_posix() for p, text in export.items()
             if not p.exists() or p.read_text(encoding="utf-8") != text]
    assert stale == [], f"run python -m src.export_web; out of date: {stale}"


def test_exported_numbers_reproduce_the_pipeline(export):
    spec = json.loads(export[WEB_DIR / "public" / "data" / "model.json"])
    model = ChurnModel.load()
    clean = validate_and_clean(load_raw())
    X, risk = _replay(spec, clean)
    np.testing.assert_allclose(X, model.pipeline[:-1].transform(clean), rtol=0, atol=1e-12)
    np.testing.assert_allclose(risk, model.predict_risk(clean), rtol=0, atol=1e-12)
    assert spec["model"]["threshold"] == model.threshold
    assert spec["model"]["version"] == config.MODEL_VERSION


def test_sample_data_is_the_test_split_without_labels(export):
    text = export[WEB_DIR / "public" / "data" / "sample_customers.csv"]
    header = text.splitlines()[0].split(",")
    assert "Churn" not in header
    ids = {line.split(",")[0] for line in text.splitlines()[1:]}
    recorded = set((config.TEST_IDS_PATH.read_text(encoding="utf-8").split())[1:])
    assert ids == recorded


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_scoring_matches_python():
    """Runs web/tests (parity on all 7,043 records, validation and CSV parity) with Node."""
    done = subprocess.run(["node", "--test", "tests/*.test.js"], cwd=WEB_DIR, capture_output=True,
                          text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
