"""End-to-end: recomputing from the committed derived file reproduces results/*.json."""
import json
from pathlib import Path

import pytest

import run_analysis

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def computed():
    return run_analysis.compute()


@pytest.mark.parametrize("name", ["failures.json", "detection.json", "reliability.json", "fmea.json"])
def test_results_reproduce(computed, name):
    committed = (ROOT / "results" / name).read_text(encoding="utf-8")
    assert run_analysis.dump(computed[name]) == committed


def test_no_training_bin_after_test_start(computed):
    for rows in computed["detection.json"]["per_segment"].values():
        for r in rows:
            assert r["train_last_bin_end"] <= r["test_start"]


def test_naive_baseline_reported(computed):
    s = computed["detection.json"]["summary"]
    assert {"envelope_baseline", "pca_t2_spe", "isolation_forest", "domain_rule"} <= set(s)


def test_reliability_shape(computed):
    r = computed["reliability.json"]
    assert r["n_failures"] == len(r["time_between_failure_starts_days"]) + 1
    m = r["mtbf_constant_rate"]
    assert m["lower_days"] < m["mtbf_days"] < m["upper_days"]


def test_fmea_disclaimer(computed):
    assert "not an operator FMEA" in computed["fmea.json"]["disclaimer"]
