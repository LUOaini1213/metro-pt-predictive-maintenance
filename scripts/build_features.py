"""Raw MetroPT-3 CSV -> committed derived files.

Writes data/derived/features_10min.csv.gz and results/data_qa.json.
Needs the raw CSV (see scripts/fetch_data.py); everything downstream runs
on the derived file only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metropt.failures import failure_table  # noqa: E402

ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
BIN = "10min"


def qa(df: pd.DataFrame) -> dict:
    t = df["timestamp"]
    dt = t.diff().dt.total_seconds().iloc[1:]
    mode_dt = float(dt.mode().iloc[0])
    gaps = dt[dt > 60]
    big = df.loc[gaps.index, "timestamp"]
    top = (
        pd.DataFrame({"gap_end": big, "gap_hours": gaps / 3600.0})
        .sort_values("gap_hours", ascending=False)
        .head(10)
    )
    ranges = {}
    for c in ANALOG:
        s = df[c]
        ranges[c] = {k: round(float(v), 3) for k, v in
                     dict(min=s.min(), p01=s.quantile(0.01), median=s.median(),
                          p99=s.quantile(0.99), max=s.max()).items()}
    digital = {c: {"share_not_0_or_1": float((~df[c].isin([0.0, 1.0])).mean()),
                   "share_active": round(float((df[c] == 1.0).mean()), 4)} for c in DIGITAL}
    fails = []
    for _, f in failure_table().iterrows():
        m = (t >= f["start"]) & (t <= f["end"])
        hours = (f["end"] - f["start"]).total_seconds() / 3600.0
        fails.append({"id": int(f["id"]), "samples": int(m.sum()),
                      "expected_samples_at_mode_step": int(hours * 3600 / mode_dt) + 1})
    span_h = (t.iloc[-1] - t.iloc[0]).total_seconds() / 3600.0
    return {
        "rows": int(len(df)),
        "first_timestamp": str(t.iloc[0]),
        "last_timestamp": str(t.iloc[-1]),
        "span_days": round(span_h / 24, 2),
        "modal_step_seconds": mode_dt,
        "duplicate_timestamps": int(t.duplicated().sum()),
        "non_monotonic_steps": int((dt <= 0).sum()),
        "steps_gt_60s": int(len(gaps)),
        "steps_gt_1h": int((dt > 3600).sum()),
        "missing_hours_in_gaps_gt_60s": round(float(gaps.sum() / 3600.0), 2),
        "coverage_share_of_span": round(float(len(df) * mode_dt / 3600.0 / span_h), 4),
        "largest_gaps": [{"gap_end": str(r.gap_end), "gap_hours": round(float(r.gap_hours), 2)}
                         for r in top.itertuples()],
        "nan_cells": int(df[ANALOG + DIGITAL].isna().sum().sum()),
        "analog_ranges": ranges,
        "digital_signals": digital,
        "failure_window_samples": fails,
    }


def features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.set_index("timestamp")
    g = d.resample(BIN)
    out = pd.DataFrame({"n": g["TP2"].count()})
    for c in ANALOG:
        out[f"{c}_mean"] = g[c].mean()
        out[f"{c}_std"] = g[c].std()
    out["TP3_min"] = g["TP3"].min()
    out["Reservoirs_min"] = g["Reservoirs"].min()
    out["Oil_temperature_max"] = g["Oil_temperature"].max()
    for c in DIGITAL:
        out[f"{c}_frac"] = g[c].mean()
    starts = (d["DV_eletric"].diff() > 0.5).astype(float)
    out["load_starts"] = starts.resample(BIN).sum()
    out = out[out["n"] > 0]
    return out.round(4).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="path to MetroPT3(AirCompressor).csv")
    a = ap.parse_args()
    df = pd.read_csv(a.csv, index_col=0, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_qa.json").write_text(json.dumps(qa(df), indent=2) + "\n", encoding="utf-8",
                                                     newline="\n")
    f = features(df)
    f.to_csv(ROOT / "data" / "derived" / "features_10min.csv.gz", index=False,
             compression={"method": "gzip", "mtime": 0})
    print(len(f), "feature rows")


if __name__ == "__main__":
    main()
