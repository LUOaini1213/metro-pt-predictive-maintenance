"""Time-ordered, leakage-free evaluation of alarm lead time and false alarms."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .detectors import DETECTORS, feature_columns
from .failures import failure_table

BIN = pd.Timedelta("10min")
WARN = pd.Timedelta("72h")       # an alarm up to 72 h before a failure start counts as a warning
MERGE = pd.Timedelta("60min")    # alarm bins closer than this form one alarm event
FIRST_TEST_DAYS = 30             # segment 1 starts 30 days before failure 1
MIN_SAMPLES = 30                 # bins with fewer raw samples (<5 min of data) are ignored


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


def train_mask(index: pd.DatetimeIndex, cutoff: pd.Timestamp, fails: pd.DataFrame) -> np.ndarray:
    """Bins fully observed before `cutoff`, minus known past failure windows and
    their 72 h pre-failure windows (past labels are allowed, future ones are not)."""
    m = np.asarray(index + BIN <= cutoff)
    for _, f in fails.iterrows():
        if f["start"] - WARN < cutoff:
            m &= ~np.asarray((index + BIN > f["start"] - WARN) & (index <= f["end"]))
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


def score_segment(seg: dict, events, exposure_bins: pd.DatetimeIndex) -> dict:
    out = {"failure_id": seg["failure_id"]}
    fs = seg["fail_start"]
    if fs is None:
        false = list(events)
        clean = exposure_bins
        out.update(detected=None, lead_time_h=None)
    else:
        w0 = fs - WARN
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


def summarise(rows: list[dict]) -> dict:
    """Aggregate per-segment rows of one detector."""
    fr = [r for r in rows if r["failure_id"] is not None]
    leads = [r["lead_time_h"] for r in fr if r["detected"]]
    fe = sum(r["false_events"] for r in rows)
    wk = sum(r["clean_weeks"] for r in rows)
    return {
        "failures_detected": sum(bool(r["detected"]) for r in fr),
        "failures_total": len(fr),
        "detected_before_start": sum(1 for x in leads if x > 0),
        "median_lead_time_h": round(float(np.median(leads)), 2) if leads else None,
        "false_events": fe,
        "clean_weeks": round(wk, 2),
        "false_alarms_per_week": round(fe / wk, 2) if wk else None,
        # false-alarm events expected inside one warning window by chance alone
        "chance_events_per_warning_window": round(fe / wk * (WARN / pd.Timedelta("7D")), 2) if wk else None,
    }


def run(features: pd.DataFrame) -> dict:
    fails = failure_table()
    cols = feature_columns(features.reset_index())
    X = features[cols]
    segs = segments(fails, features.index[-1] + BIN)
    per_det: dict[str, list] = {}
    rule_parts: list[dict] = []
    for Det in DETECTORS:
        rows = []
        for seg in segs:
            tm = train_mask(X.index, seg["test_start"], fails)
            det = Det().fit(X[tm])
            sel = (X.index >= seg["test_start"]) & (X.index < seg["test_end"])
            # score with 1 h of history so rolling windows are warm (past data only)
            hist = (X.index >= seg["test_start"] - pd.Timedelta("1h")) & (X.index < seg["test_end"])
            s = det.score(X[hist]).loc[X.index[sel]]
            alarm = s > det.threshold
            r = score_segment(seg, alarm_events(alarm), X.index[sel])
            r["train_bins"] = int(tm.sum())
            r["train_last_bin_end"] = str(X.index[tm][-1] + BIN)
            r["test_start"] = str(seg["test_start"])
            rows.append(r)
            if Det is DETECTORS[-1] and seg["fail_start"] is not None:
                w = (X.index >= seg["fail_start"] - WARN) & (X.index <= seg["fail_end"])
                comp = det.components(X[hist]).reindex(X.index[w])
                rule_parts.append({"failure_id": seg["failure_id"],
                                   "air_duty": bool((comp["air_duty"] > 1).any()),
                                   "pressure_lps": bool((comp["pressure_lps"] >= 1).any()),
                                   "oil_temp": bool((comp["oil_temp"] > 1).any())})
        per_det[Det.name] = rows
    summary = {name: summarise(rows) for name, rows in per_det.items()}
    return {
        "settings": {"bin_minutes": 10, "warning_window_h": 72, "merge_gap_min": 60,
                     "first_test_days_before_failure_1": FIRST_TEST_DAYS,
                     "min_samples_per_bin": MIN_SAMPLES, "n_features": len(cols),
                     "threshold_quantile": 0.999},
        "summary": summary,
        "per_segment": per_det,
        "rule_components": rule_parts,
    }
