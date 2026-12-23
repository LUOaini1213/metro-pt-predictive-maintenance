"""Committed derived features -> results/*.json (runs offline)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metropt import evaluate, fmea, reliability  # noqa: E402
from metropt.failures import failure_table  # noqa: E402

FEATURES = ROOT / "data" / "derived" / "features_10min.csv.gz"


def compute() -> dict:
    feats = evaluate.load_features(FEATURES)
    qa = json.loads((ROOT / "results" / "data_qa.json").read_text(encoding="utf-8"))
    det = evaluate.run(feats)
    fails = [{"id": int(r.id), "start": str(r.start), "end": str(r.end), "mode": r.mode,
              "severity": r.severity, "report": r.report} for r in failure_table().itertuples()]
    return {
        "failures.json": {"source": "Data Description_Metro.pdf in the UCI MetroPT-3 zip, page 3, "
                                    "'Failure Information' table",
                          "failures": fails},
        "detection.json": det,
        "reliability.json": reliability.run(qa["first_timestamp"], qa["last_timestamp"]),
        "fmea.json": fmea.table(feats, det),
    }


def compute_sensitivity() -> dict:
    """Separate from compute(): about twenty extra runs of the evaluation."""
    return {"sensitivity.json": evaluate.sensitivity(evaluate.load_features(FEATURES))}


def dump(obj) -> str:
    return json.dumps(obj, indent=2, default=str) + "\n"


if __name__ == "__main__":
    for name, obj in {**compute(), **compute_sensitivity()}.items():
        (ROOT / "results" / name).write_text(dump(obj), encoding="utf-8", newline="\n")
        print("wrote", name)
