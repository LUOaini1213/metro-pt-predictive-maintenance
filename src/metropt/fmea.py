"""FMEA-style learning table built from the evaluation results (not an operator FMEA)."""
from __future__ import annotations

import pandas as pd

from .detectors import feature_columns
from .evaluate import WARN, train_mask
from .failures import failure_table


def signal_shifts(features: pd.DataFrame, top: int = 3) -> list[dict]:
    """For each failure window: features whose window mean moved most, in units of
    the training standard deviation (training = data before the warning window)."""
    fails = failure_table()
    cols = feature_columns(features.reset_index())
    X = features[cols]
    out = []
    for _, f in fails.iterrows():
        tr = X[train_mask(X.index, f["start"] - WARN, fails)]
        sd = tr.std(ddof=0)
        sd = sd.where(sd > 1e-6, 1e-6)
        w = X[(X.index >= f["start"]) & (X.index <= f["end"])]
        z = ((w.mean() - tr.mean()) / sd).sort_values(key=lambda s: -s.abs())
        out.append({"failure_id": int(f["id"]),
                    "top_shifts": [{"feature": k, "z": round(float(v), 1)} for k, v in z.head(top).items()]})
    return out


def table(features: pd.DataFrame, detection: dict) -> dict:
    shifts = signal_shifts(features)
    counts: dict[str, int] = {}
    for s in shifts:
        for x in s["top_shifts"]:
            counts[x["feature"]] = counts.get(x["feature"], 0) + 1
    caught = {name: f"{v['failures_detected']}/{v['failures_total']}"
              for name, v in detection["summary"].items()}
    rc = detection["rule_components"]
    return {
        "disclaimer": "Learning exercise on a public dataset; not an operator FMEA.",
        "rows": [{
            "failure_mode": "Air leak (APU)",
            "documented_events": len(failure_table()),
            "severity_as_reported": "High stress",
            "signals_in_top3_shift": counts,
            "rule_parts_fired": {k: sum(r[k] for r in rc) for k in ("air_duty", "pressure_lps", "oil_temp")},
            "detectors_caught": caught,
        }],
        "not_documented": ["Oil leak / low oil level: no such event in the MetroPT-3 failure table, so not evaluated."],
        "per_failure_shifts": shifts,
    }
