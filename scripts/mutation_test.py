"""Plant one bug at a time, run the test suite, record whether it was caught.

usage: python scripts/mutation_test.py first|final
Writes results/mutation_report.json (keeps the other phase's record).
Files are always restored, even on error.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "mutation_report.json"

E, DT, R, F, FM, RD = ("src/metropt/evaluate.py", "src/metropt/detectors.py", "src/metropt/reliability.py",
                       "src/metropt/failures.py", "src/metropt/fmea.py", "scripts/make_readme.py")
MUTANTS = [
    ("warn_window_48h", E, 'WARN = pd.Timedelta("72h")', 'WARN = pd.Timedelta("48h")'),
    ("merge_gap_120", E, 'MERGE = pd.Timedelta("60min")', 'MERGE = pd.Timedelta("120min")'),
    ("merge_strict", E, "x - events[-1][1] <= MERGE", "x - events[-1][1] < MERGE"),
    ("hit_uses_event_start", E, "e[1] >= w0 and", "e[0] >= w0 and"),
    ("lead_not_clipped", E, "first = max(hit[0][0], w0)", "first = hit[0][0]"),
    ("train_leaks_partial_bin", E, "m = np.asarray(index + BIN <= cutoff)", "m = np.asarray(index <= cutoff)"),
    ("train_keeps_failures", E, 'if f["start"] - warn < cutoff:', 'if f["start"] - warn < cutoff - pd.Timedelta("999D"):'),
    ("false_by_event_start", E, "false = [e for e in events if e[1] < w0]", "false = [e for e in events if e[0] < w0]"),
    ("clean_time_to_failure", E, "clean = exposure_bins[exposure_bins + BIN <= w0]", "clean = exposure_bins[exposure_bins <= fs]"),
    ("alarm_ge", E, "alarm = s > det.threshold", "alarm = s >= det.threshold"),
    ("no_warm_history", E, 'seg["test_start"] - pd.Timedelta("1h")', 'seg["test_start"] - pd.Timedelta("0h")'),
    ("min_samples_0", E, "MIN_SAMPLES = 30", "MIN_SAMPLES = 0"),
    ("before_start_ge0", E, "if x > 0)", "if x >= 0)"),
    ("quantile_99", DT, "QUANTILE = 0.999", "QUANTILE = 0.99"),
    ("smooth_mean", DT, "score.rolling(SMOOTH).median()", "score.rolling(SMOOTH).mean()"),
    ("envelope_below_sign", DT, "below = ((self.lo - X) / self.sd)", "below = ((X - self.lo) / self.sd)"),
    ("pca_t2_only", DT, "raw = np.maximum(t2 / self.q_t2, spe / self.q_spe)", "raw = t2 / self.q_t2"),
    ("t2_no_eigen", DT, "t2 = (s ** 2 / self.pca.explained_variance_)", "t2 = (s ** 2)"),
    ("iforest_sign", DT, "-self.m.score_samples(", "self.m.score_samples("),
    ("lps_strict", DT, 'c["pressure_lps"] >= 1.0, 2.0', 'c["pressure_lps"] > 1.0, 2.0'),
    ("sd_floor_1", DT, "sd.where(sd > 1e-6, 1e-6)", "sd.where(sd > 1e-6, 1.0)"),
    ("chi2_lower_df", R, "2 * n + 2)", "2 * n)"),
    ("chi2_upper_alpha", R, "stats.chi2.ppf(a / 2, 2 * n)", "stats.chi2.ppf(a, 2 * n)"),
    ("weibull_ignore_censor", R, "np.where(cens, -z, ll_f)", "np.where(cens, ll_f, ll_f)"),
    ("eta_hat_counts_all", R, "r = int((~cens).sum())", "r = len(t)"),
    ("failure3_end_typo", F, '"2020-06-07 14:30"', '"2020-06-07 04:30"'),
    ("fmea_count_double", FM, "counts.get(x[\"feature\"], 0) + 1", "counts.get(x[\"feature\"], 0) + 2"),
    ("fmea_train_cutoff_end", FM, 'train_mask(X.index, f["start"] - WARN, fails)', 'train_mask(X.index, f["end"], fails)'),
    ("readme_wrong_key", RD, '"rule_fa": s["domain_rule"]["false_alarms_per_week"]', '"rule_fa": s["pca_t2_spe"]["false_alarms_per_week"]'),
    ("readme_static_number", RD, "Bins with fewer than {min_n} raw rows", "Bins with fewer than 30 raw rows"),
]

# Survivors judged equivalent (same behaviour as the original), after inspection.
EQUIVALENT = {
    "fmea_train_cutoff_end": "train_mask already drops the current failure window and the 72 h before it, "
                             "so a cutoff at start-72h or at the failure end selects the same bins.",
}


def run_one(path: Path, old: str, new: str) -> tuple[bool, float]:
    src = path.read_text(encoding="utf-8")
    if src.count(old) != 1:
        raise SystemExit(f"mutant anchor not unique in {path.name}: {old!r}")
    t = time.time()
    try:
        path.write_text(src.replace(old, new), encoding="utf-8", newline="\n")
        p = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
                           cwd=ROOT, capture_output=True, text=True, timeout=600)
        killed = p.returncode != 0
    finally:
        path.write_text(src, encoding="utf-8", newline="\n")
    return killed, round(time.time() - t, 1)


def main() -> None:
    phase = sys.argv[1]
    assert phase in ("first", "final")
    base = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT)
    if base.returncode != 0:
        raise SystemExit("suite must pass before mutation testing")
    rows = []
    for name, rel, old, new in MUTANTS:
        killed, secs = run_one(ROOT / rel, old, new)
        rows.append({"mutant": name, "file": rel, "killed": killed})
        print(f"{'KILLED ' if killed else 'SURVIVED'} {name} ({secs}s)", flush=True)
    rep = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
    rep["mutants_total"] = len(MUTANTS)
    rep["equivalent_survivors"] = EQUIVALENT
    rep[f"{phase}_run"] = {"killed": sum(r["killed"] for r in rows),
                           "survived": [r["mutant"] for r in rows if not r["killed"]],
                           "detail": rows}
    REPORT.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
