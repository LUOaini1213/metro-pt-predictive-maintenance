"""Fast unit tests on synthetic data (no files needed)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from metropt import detectors as D
from metropt import evaluate as E
from metropt import reliability as R
from metropt.failures import failure_table

T0 = pd.Timestamp("2020-01-01")


def idx(n, start=T0):
    return pd.date_range(start, periods=n, freq="10min")


# ---------------- failure table ----------------

def test_failure_table_as_printed():
    f = failure_table()
    assert list(f["id"]) == [1, 2, 3, 4]
    assert set(f["mode"]) == {"Air leak"}
    assert f["start"].is_monotonic_increasing
    assert (f["end"] > f["start"]).all()
    hours = ((f["end"] - f["start"]) / pd.Timedelta("1h")).round(2).tolist()
    assert hours == [23.98, 6.5, 52.5, 4.5]


# ---------------- events and scoring ----------------

def test_alarm_events_merge_rule():
    i = idx(20)
    a = pd.Series(False, index=i)
    a.iloc[[0, 6, 14]] = True  # 0 and 6 are 60 min apart -> merged; 14 is 80 min after 6
    ev = E.alarm_events(a)
    assert len(ev) == 2
    assert ev[0] == (i[0] + E.BIN, i[6] + E.BIN)
    assert ev[1][0] == i[14] + E.BIN


def test_alarm_events_empty():
    assert E.alarm_events(pd.Series(False, index=idx(5))) == []


def _seg(fs, fe):
    return {"failure_id": 1, "fail_start": fs, "fail_end": fe}


def test_score_segment_lead_and_false():
    fs = T0 + pd.Timedelta("10D")
    fe = fs + pd.Timedelta("5h")
    w0 = fs - E.WARN
    events = [(T0 + pd.Timedelta("1D"), T0 + pd.Timedelta("1D")),           # false
              (w0 - pd.Timedelta("2h"), w0 - pd.Timedelta("1h")),           # false, ends before w0
              (fs - pd.Timedelta("5h"), fs + pd.Timedelta("1h"))]           # hit, 5 h lead
    bins = pd.date_range(T0, fe, freq="10min")
    r = E.score_segment(_seg(fs, fe), events, bins)
    assert r["detected"] is True and r["lead_time_h"] == 5.0
    assert r["false_events"] == 2
    clean = bins[bins + E.BIN <= w0]
    assert r["clean_weeks"] == round(len(clean) / (6 * 24 * 7), 3)


def test_score_segment_event_spanning_window_start_is_clipped():
    fs = T0 + pd.Timedelta("10D")
    w0 = fs - E.WARN
    ev = [(w0 - pd.Timedelta("3h"), w0 + pd.Timedelta("1h"))]
    r = E.score_segment(_seg(fs, fs + pd.Timedelta("1h")), ev, idx(10))
    assert r["lead_time_h"] == E.WARN / pd.Timedelta("1h")
    assert r["false_events"] == 0


def test_score_segment_negative_lead_and_miss():
    fs = T0 + pd.Timedelta("10D")
    fe = fs + pd.Timedelta("10h")
    r = E.score_segment(_seg(fs, fe), [(fs + pd.Timedelta("2h"), fs + pd.Timedelta("3h"))], idx(3))
    assert r["lead_time_h"] == -2.0
    r = E.score_segment(_seg(fs, fe), [(fe + pd.Timedelta("1h"), fe + pd.Timedelta("2h"))], idx(3))
    assert r["detected"] is False and r["lead_time_h"] is None


def test_score_segment_after_last_failure_all_false():
    r = E.score_segment({"failure_id": None, "fail_start": None, "fail_end": None},
                        [(T0, T0), (T0 + pd.Timedelta("1D"), T0 + pd.Timedelta("1D"))], idx(6 * 24 * 7))
    assert r["false_events"] == 2 and r["clean_weeks"] == 1.0 and r["detected"] is None


def test_summarise_counts_and_rates():
    rows = [{"failure_id": 1, "detected": True, "lead_time_h": 0.0, "false_events": 2, "clean_weeks": 1.0, "clean_alarm_h": 5.0},
            {"failure_id": 2, "detected": True, "lead_time_h": 10.0, "false_events": 0, "clean_weeks": 0.5, "clean_alarm_h": 0.0},
            {"failure_id": 3, "detected": False, "lead_time_h": None, "false_events": 1, "clean_weeks": 0.5, "clean_alarm_h": 0.0},
            {"failure_id": None, "detected": None, "lead_time_h": None, "false_events": 4, "clean_weeks": 2.0, "clean_alarm_h": 62.2}]
    s = E.summarise(rows)
    assert s["failures_detected"] == 2 and s["failures_total"] == 3
    assert s["detected_before_start"] == 1  # a lead of exactly 0 h is not "before"
    assert s["median_lead_time_h"] == 5.0
    assert s["false_events"] == 7 and s["clean_weeks"] == 4.0 and s["false_alarms_per_week"] == 1.75
    assert s["chance_events_per_warning_window"] == 0.75
    assert s["alarm_share_of_clean_time"] == 0.1  # 67.2 h of 4 weeks
    # one of three before the start: 1 - P(no alarm in any window) = 1 - exp(-3 * 0.75)
    assert s["chance_of_as_many_before_start"] == round(1 - np.exp(-3 * 0.75), 2) == 0.89
    # 3 events in the 2 clean weeks before the failures
    assert s["chance_of_as_many_before_start_excl_last_segment"] == round(1 - np.exp(-3 * 1.5 * 3 / 7), 2)


def test_placements_count_windows_that_hold_an_alarm():
    H = pd.Timedelta("1h")
    alarms = pd.DatetimeIndex([T0 + 5 * H, T0 + 5 * H + E.BIN])
    # 10 h stretch: nine 2 h windows start at 0..8 h, those at 4 and 5 h hold the alarm (3 h ends just before it)
    # one 10 h window fits; a 11 h window does not
    got = E.placements(alarms, T0, T0 + 10 * H, [2 * H, 10 * H, 11 * H])
    assert got.tolist() == [[9, 2], [1, 1], [0, 0]]


def test_chance_by_placement_is_the_exact_tail():
    c = np.array([[10, 5], [10, 2]])
    assert E.chance_by_placement(0, c) == 1.0
    assert E.chance_by_placement(1, c) == 0.6   # 1 - 0.5 * 0.8
    assert E.chance_by_placement(2, c) == 0.1   # 0.5 * 0.2
    assert E.chance_by_placement(1, np.array([[10, 5], [0, 0]])) is None


def test_placement_summary_uses_the_right_windows_and_segments():
    # two failures: row 0 = warning window, rows 1-2 = window plus failure; the last segment is all alarm
    placed = [np.array([[10, 1], [10, 2], [10, 5]]), np.array([[10, 10], [10, 10], [10, 10]])]
    s = E.placement_summary(caught=2, before=1, placed=placed)
    assert s["placement_chance_before_start_excl_last_segment"] == 0.19   # 1 - 0.9 ** 2
    assert s["placement_chance_caught_excl_last_segment"] == 0.1          # 0.2 * 0.5
    assert s["placement_chance_before_start"] == 0.8                      # 1 - 0.45 ** 2 = 0.7975
    assert s["placement_chance_caught"] == 0.45                           # 0.6 * 0.75


# ---------------- split / leakage ----------------

def test_segments_are_contiguous_and_cover_failures():
    f = failure_table()
    end = pd.Timestamp("2020-09-01")
    s = E.segments(f, end)
    assert len(s) == 5
    assert s[0]["test_start"] == f["start"].iloc[0] - pd.Timedelta(days=E.FIRST_TEST_DAYS)
    for a, b in zip(s[:-1], s[1:]):
        assert a["test_end"] == b["test_start"]
    assert s[-1]["test_end"] == end


def test_train_mask_never_sees_future_or_failures():
    f = failure_table()
    i = pd.date_range("2020-02-01", "2020-08-01", freq="10min")
    cut = f["end"].iloc[1]
    m = E.train_mask(i, cut, f)
    assert (i[m] + E.BIN <= cut).all()
    for _, r in f.iloc[:2].iterrows():
        bad = (i + E.BIN > r["start"] - E.WARN) & (i <= r["end"])
        assert not (m & bad).any()
    # bins between failures that are far from any failure stay in training
    assert m[(i >= pd.Timestamp("2020-05-01")) & (i < pd.Timestamp("2020-05-02"))].all()
    assert m[i < pd.Timestamp("2020-03-01")].all()


# ---------------- detectors ----------------

def _frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"], index=idx(n))
    X["c"] = X["a"] + 0.05 * rng.normal(size=n)
    return X


def test_envelope_flags_out_of_range_both_sides():
    X = _frame()
    d = D.Envelope().fit(X)
    assert d.threshold == 0.0
    Y = pd.concat([X.iloc[:12]] * 1)
    Y.iloc[6:, 1] = X["b"].min() - 5
    s = d.score(Y)
    assert s.iloc[-1] > 0 and s.iloc[0] == 0
    Y.iloc[6:, 1] = X["b"].max() + 5
    assert d.score(Y).iloc[-1] > 0


def test_pca_detects_broken_correlation():
    X = _frame()
    d = D.PcaT2().fit(X)
    Y = X.iloc[:12].copy()
    Y.iloc[6:, 2] = -Y.iloc[6:, 0] * 3  # breaks a~c relation, stays inside ranges-ish
    assert d.score(Y).iloc[-1] > d.threshold
    assert d.score(X.iloc[:12]).iloc[-1] < d.threshold


def test_pca_t2_uses_eigenvalues():
    X = _frame()
    d = D.PcaT2().fit(X)
    t2, _ = d._parts(d._z(X))
    assert abs(t2.mean() - d.pca.n_components_) < 0.2


def test_iforest_scores_outliers_higher():
    X = _frame()
    d = D.IForest().fit(X)
    Y = X.iloc[:12].copy()
    Y.iloc[6:] = 8.0
    assert d.score(Y).iloc[-1] > d.threshold > d.score(X.iloc[:12]).iloc[-1]


def _rule_frame(n=600):
    i = idx(n)
    return pd.DataFrame({"DV_eletric_frac": np.tile([0.1, 0.0, 0.2], n // 3),
                         "LPS_frac": 0.0, "Oil_temperature_max": 60.0 + np.tile([0.0, 1.0], n // 2)},
                        index=i)


def test_domain_rule_parts():
    X = _rule_frame()
    d = D.DomainRule().fit(X)
    assert d.threshold == 1.0
    assert (d.score(X) <= 1.0).all()
    Y = X.iloc[:12].copy()
    Y.iloc[-1, Y.columns.get_loc("LPS_frac")] = 1.0
    assert d.score(Y).iloc[-1] > 1.0
    Y = X.iloc[:12].copy()
    Y.iloc[-1, Y.columns.get_loc("LPS_frac")] = 0.5
    assert d.score(Y).iloc[-1] <= 1.0
    Y = X.iloc[:12].copy()
    Y["Oil_temperature_max"] = 70.0
    assert d.score(Y).iloc[-1] > 1.0
    Y = X.iloc[:12].copy()
    Y["DV_eletric_frac"] = 0.9
    assert d.components(Y)["air_duty"].iloc[-1] > 1.0


def test_thresholds_depend_on_training_only():
    X = _frame()
    a = D.PcaT2().fit(X.iloc[:400])
    b = D.PcaT2().fit(X.iloc[:400])
    a.score(X.iloc[400:] * 100)
    assert a.threshold == b.threshold


def test_smoothing_is_rolling_median():
    s = pd.Series([0, 0, 0, 0, 0, 100.0, 0], index=idx(7))
    assert D.smooth(s).iloc[-1] == 0.0


def test_feature_columns_drop_meta():
    assert D.feature_columns(pd.DataFrame(columns=["timestamp", "n", "x"])) == ["x"]


def test_sd_floor_keeps_constant_features_finite():
    X = _frame()
    X["k"] = 1.0
    d = D.Envelope().fit(X)
    assert d.sd["k"] == 1e-6


# ---------------- reliability ----------------

def test_mtbf_chi_square_interval():
    r = R.mtbf_poisson(100.0, 4)
    assert r["mtbf_days"] == 25.0
    assert r["lower_days"] == round(200 / stats.chi2.ppf(0.975, 10), 2)
    assert r["upper_days"] == round(200 / stats.chi2.ppf(0.025, 8), 2)
    assert r["lower_days"] < 25 < r["upper_days"]


def test_weibull_matches_scipy_without_censoring():
    t = stats.weibull_min.rvs(2.0, scale=10.0, size=200, random_state=1)
    c, _, scale = stats.weibull_min.fit(t, floc=0)
    w = R.weibull_fit(t, np.zeros(200, bool))
    assert abs(w["beta"] - c) < 0.01 and abs(w["eta_days"] - scale) < 0.05
    assert w["beta_lower"] < w["beta"] < w["beta_upper"]
    assert w["eta_lower_days"] < w["eta_days"] < w["eta_upper_days"]


def test_weibull_censoring_raises_scale():
    t = [10.0, 12.0, 15.0, 30.0]
    a = R.weibull_fit(t, [False, False, False, False])
    b = R.weibull_fit(t, [False, False, False, True])
    assert b["eta_days"] > a["eta_days"]
    assert R.eta_hat(1.0, np.array(t), np.array([False, False, False, True])) == pytest.approx(67 / 3)
