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


def test_main_run_is_one_point_of_the_sensitivity_sweep(computed):
    s = json.loads((ROOT / "results" / "sensitivity.json").read_text(encoding="utf-8"))
    main = computed["detection.json"]["summary"]
    for point in (s["threshold_quantile"]["0.999"], s["warning_window_h"]["72"],
                  {"isolation_forest": s["isolation_forest_seed"]["0"]}):
        for name, row in point.items():
            assert row == {k: main[name][k] for k in row}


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


def test_sensitivity_reproduces():  # last: the slowest test
    committed = (ROOT / "results" / "sensitivity.json").read_text(encoding="utf-8")
    assert run_analysis.dump(run_analysis.compute_sensitivity()["sensitivity.json"]) == committed
