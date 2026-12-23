"""Time-ordered, leakage-free evaluation of alarm lead time and false alarms."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .detectors import DETECTORS, QUANTILE, IForest, feature_columns
from .failures import failure_table

BIN = pd.Timedelta("10min")
WARN = pd.Timedelta("72h")       # an alarm up to 72 h before a failure start counts as a warning
MERGE = pd.Timedelta("60min")    # alarm bins closer than this form one alarm event
FIRST_TEST_DAYS = 30             # segment 1 starts 30 days before failure 1
MIN_SAMPLES = 30                 # bins with fewer raw samples (<5 min of data) are ignored
SWEEP_QUANTILES = [0.99, 0.995, 0.998, 0.999, 0.9995]
SWEEP_WARN_H = [24, 48, 72]
SWEEP_SEEDS = list(range(10))


def load_features(path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df[df["n"] >= MIN_SAMPLES].set_index("timestamp").sort_index()
    return df


def segments(fails: pd.DataFrame, data_end: pd.Timestamp) -> list[dict]:
    """Test segment k runs from the end of failure k-1 to the end of failure k.
    The model for segment k is trained only on bins that finished before the
    segment starts. A final segment after the last failure counts false alarms only."""
    segs, prev_end = [], fails["start"].iloc[0] - pd.Timedelta(days=FIRST_TEST_DAYS)
    for _, f in fails.iterrows():
        segs.append({"failure_id": int(f["id"]), "test_start": prev_end, "test_end": f["end"],
                     "fail_start": f["start"], "fail_end": f["end"]})
        prev_end = f["end"]
    segs.append({"failure_id": None, "test_start": prev_end, "test_end": data_end,
                 "fail_start": None, "fail_end": None})
    return segs


def train_mask(index: pd.DatetimeIndex, cutoff: pd.Timestamp, fails: pd.DataFrame,
               warn: pd.Timedelta = WARN) -> np.ndarray:
    """Bins fully observed before `cutoff`, minus known past failure windows and
    their pre-failure windows (past labels are allowed, future ones are not)."""
    m = np.asarray(index + BIN <= cutoff)
    for _, f in fails.iterrows():
        if f["start"] - warn < cutoff:
            m &= ~np.asarray((index + BIN > f["start"] - warn) & (index <= f["end"]))
    return m


def alarm_events(alarm: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Merge alarm bins into events. Event time = end of the bin (when its data is complete)."""
    t = alarm.index[alarm.to_numpy(dtype=bool)] + BIN
    events: list[list[pd.Timestamp]] = []
    for x in t:
        if events and x - events[-1][1] <= MERGE:
            events[-1][1] = x
        else:
            events.append([x, x])
    return [(a, b) for a, b in events]


def score_segment(seg: dict, events, exposure_bins: pd.DatetimeIndex, warn: pd.Timedelta = WARN) -> dict:
    out = {"failure_id": seg["failure_id"]}
    fs = seg["fail_start"]
    if fs is None:
        false = list(events)
        clean = exposure_bins
        out.update(detected=None, lead_time_h=None)
    else:
        w0 = fs - warn
        hit = [e for e in events if e[1] >= w0 and e[0] <= seg["fail_end"]]
        false = [e for e in events if e[1] < w0]
        clean = exposure_bins[exposure_bins + BIN <= w0]
        if hit:
            first = max(hit[0][0], w0)
            out.update(detected=True, lead_time_h=round((fs - first) / pd.Timedelta("1h"), 2))
        else:
            out.update(detected=False, lead_time_h=None)
    out["false_events"] = len(false)
    out["clean_weeks"] = round(len(clean) * BIN / pd.Timedelta("7D"), 3)
    return out


def chance_before(k: int, n: int, events: int, weeks: float, warn: pd.Timedelta) -> float | None:
    """P(at least k of n windows hold an alarm) if false alarms came at random at events/weeks."""
    if not weeks:
        return None
    p = 1 - np.exp(-events / weeks * (warn / pd.Timedelta("7D")))
    return round(float(stats.binom.sf(k - 1, n, p)), 2)


def placements(t: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp,
               lengths: list[pd.Timedelta]) -> np.ndarray:
    """Place a window of each length at every hour of one clean stretch [start, end].
    Returns rows (windows placed, windows holding an alarm bin); `t` = sorted alarm times."""
    out = []
    for length in lengths:
        w = pd.date_range(start, end - length, freq="1h")
        out.append((len(w), int((t.searchsorted(w + length) > t.searchsorted(w)).sum())))
    return np.array(out)


def chance_by_placement(k: int, counts: np.ndarray) -> float | None:
    """P(at least k windows hold an alarm), window i with probability hits_i / placed_i."""
    if not counts[:, 0].all():
        return None
    dist = np.array([1.0])
    for p in counts[:, 1] / counts[:, 0]:
        dist = np.convolve(dist, [1 - p, p])
    return round(float(dist[k:].sum()), 2)


def placement_summary(caught: int, before: int, placed: list[np.ndarray]) -> dict:
    """`placed` has one array per segment: row 0 = the warning window, then one row per
    failure = the warning window plus the duration of that failure. The last segment has no failure."""
    out = {}
    for suffix, segs in (("", placed), ("_excl_last_segment", placed[:-1])):
        c = np.sum(segs, axis=0)
        out["placement_chance_before_start" + suffix] = chance_by_placement(before, c[[0] * (len(c) - 1)])
        out["placement_chance_caught" + suffix] = chance_by_placement(caught, c[1:])
    return out


def summarise(rows: list[dict], warn: pd.Timedelta = WARN) -> dict:
    """Aggregate per-segment rows of one detector."""
    fr = [r for r in rows if r["failure_id"] is not None]
    leads = [r["lead_time_h"] for r in fr if r["detected"]]
    fe = sum(r["false_events"] for r in rows)
    wk = sum(r["clean_weeks"] for r in rows)
    before = sum(1 for x in leads if x > 0)
    return {
        "failures_detected": sum(bool(r["detected"]) for r in fr),
        "failures_total": len(fr),
        "detected_before_start": before,
        "median_lead_time_h": round(float(np.median(leads)), 2) if leads else None,
        "false_events": fe,
        "clean_weeks": round(wk, 2),
        "false_alarms_per_week": round(fe / wk, 2) if wk else None,
        # false-alarm events expected inside one warning window by chance alone
        "chance_events_per_warning_window": round(fe / wk * (warn / pd.Timedelta("7D")), 2) if wk else None,
        "chance_of_as_many_before_start": chance_before(before, len(fr), fe, wk, warn),
        # the same with the false-alarm rate of the segments that end in a failure only
        "chance_of_as_many_before_start_excl_last_segment": chance_before(
            before, len(fr), sum(r["false_events"] for r in fr), sum(r["clean_weeks"] for r in fr), warn),
        "alarm_share_of_clean_time": round(sum(r["clean_alarm_h"] for r in rows) / (wk * 168), 4) if wk else None,
    }


def run(features: pd.DataFrame, quantile: float = QUANTILE, warn: pd.Timedelta = WARN,
        seed: int = 0, detectors=tuple(DETECTORS)) -> dict:
    fails = failure_table()
    cols = feature_columns(features.reset_index())
    X = features[cols]
    segs = segments(fails, features.index[-1] + BIN)
    lengths = [warn] + [warn + (f["end"] - f["start"]) for _, f in fails.iterrows()]
    per_det: dict[str, list] = {}
    placed: dict[str, list] = {}
    rule_parts: list[dict] = []
    for Det in detectors:
        rows, placed[Det.name] = [], []
        for seg in segs:
            tm = train_mask(X.index, seg["test_start"], fails, warn)
            det = Det(quantile, seed).fit(X[tm])
            sel = (X.index >= seg["test_start"]) & (X.index < seg["test_end"])
            # score with 1 h of history so rolling windows are warm (past data only)
            hist = (X.index >= seg["test_start"] - pd.Timedelta("1h")) & (X.index < seg["test_end"])
            s = det.score(X[hist]).loc[X.index[sel]]
            alarm = s > det.threshold
            r = score_segment(seg, alarm_events(alarm), X.index[sel], warn)
            clean = alarm if seg["fail_start"] is None else alarm[alarm.index + BIN <= seg["fail_start"] - warn]
            r["clean_alarm_h"] = round(int(clean.sum()) * (BIN / pd.Timedelta("1h")), 2)
            clean_end = seg["test_end"] if seg["fail_start"] is None else seg["fail_start"] - warn
            placed[Det.name].append(placements(clean.index[clean] + BIN, seg["test_start"], clean_end, lengths))
            r["train_bins"] = int(tm.sum())
            r["train_last_bin_end"] = str(X.index[tm][-1] + BIN)
            r["test_start"] = str(seg["test_start"])
            rows.append(r)
            if Det is DETECTORS[-1] and seg["fail_start"] is not None:
                w = (X.index >= seg["fail_start"] - warn) & (X.index <= seg["fail_end"])
                comp = det.components(X[hist]).reindex(X.index[w])
                rule_parts.append({"failure_id": seg["failure_id"],
                                   "air_duty": bool((comp["air_duty"] > 1).any()),
                                   "pressure_lps": bool((comp["pressure_lps"] >= 1).any()),
                                   "oil_temp": bool((comp["oil_temp"] > 1).any())})
        per_det[Det.name] = rows
    summary = {name: summarise(rows, warn) for name, rows in per_det.items()}
    for name, v in summary.items():
        v.update(placement_summary(v["failures_detected"], v["detected_before_start"], placed[name]))
    return {
        "settings": {"bin_minutes": 10, "warning_window_h": int(warn / pd.Timedelta("1h")), "merge_gap_min": 60,
                     "first_test_days_before_failure_1": FIRST_TEST_DAYS,
                     "min_samples_per_bin": MIN_SAMPLES, "n_features": len(cols),
                     "threshold_quantile": quantile},
        "summary": summary,
        "per_segment": per_det,
        "rule_components": rule_parts,
    }


def sensitivity(features: pd.DataFrame) -> dict:
    """The same evaluation with one setting changed at a time. Nothing is selected from it."""
    keep = ("failures_detected", "detected_before_start", "false_events", "false_alarms_per_week",
            "alarm_share_of_clean_time", "chance_of_as_many_before_start",
            "chance_of_as_many_before_start_excl_last_segment",
            "placement_chance_before_start", "placement_chance_before_start_excl_last_segment",
            "placement_chance_caught", "placement_chance_caught_excl_last_segment")

    def short(det: dict) -> dict:
        return {name: {k: v[k] for k in keep} for name, v in det["summary"].items()}
    return {
        "threshold_quantile": {str(q): short(run(features, quantile=q)) for q in SWEEP_QUANTILES},
        "warning_window_h": {str(h): short(run(features, warn=pd.Timedelta(hours=h))) for h in SWEEP_WARN_H},
        "isolation_forest_seed": {str(s): short(run(features, seed=s, detectors=(IForest,)))["isolation_forest"]
                                  for s in SWEEP_SEEDS},
    }
