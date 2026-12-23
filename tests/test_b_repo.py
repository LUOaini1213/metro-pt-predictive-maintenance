"""Repository hygiene, committed data and README provenance."""
import json
import re
import subprocess
from pathlib import Path

import pandas as pd
import yaml

import make_readme

ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = ("Personal project on a public dataset (Porto metro, not Singapore); "
              "not affiliated with any operator.")


def tracked_text_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        files = [ROOT / f for f in out.splitlines()]
    except Exception:
        files = []
    if not files:
        files = [p for p in ROOT.rglob("*") if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts]
    return [p for p in files if p.suffix in {".py", ".md", ".json", ".yml", ".txt", ".toml", ""} and p.is_file()]


def test_no_absolute_local_paths():
    pat = re.compile(r"([A-Za-z]:[\\/]+(Users|Documents)|/home/[a-z]|/Users/[A-Za-z])")
    bad = [str(p.relative_to(ROOT)) for p in tracked_text_files()
           if pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert bad == []


def test_requirements_pinned():
    lines = [x for x in (ROOT / "requirements.txt").read_text().splitlines() if x.strip()]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][0-9A-Za-z.]*", x) for x in lines)


def test_ci_workflow_parses_and_is_offline():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    steps = wf["jobs"]["test"]["steps"]
    text = json.dumps(steps)
    assert "pytest" in text and "fetch_data" not in text
    assert all("@v" in s["uses"] for s in steps if "uses" in s)


def test_licence_and_sources():
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")
    src = (ROOT / "docs" / "sources.md").read_text(encoding="utf-8")
    for needle in ("archive.ics.uci.edu/dataset/791", "10.24432/C5VW3R", "CC BY 4.0", "Retrieved",
                   "Could not verify"):
        assert needle in src


def test_derived_data_small_and_consistent_with_qa():
    p = ROOT / "data" / "derived" / "features_10min.csv.gz"
    assert p.stat().st_size < 5_000_000
    f = pd.read_csv(p, parse_dates=["timestamp"])
    qa = json.loads((ROOT / "results" / "data_qa.json").read_text())
    assert int(f["n"].sum()) == qa["rows"]
    assert str(f["timestamp"].iloc[0]) == qa["first_timestamp"]
    assert qa["modal_step_seconds"] == 10.0
    assert f["timestamp"].is_monotonic_increasing
    assert ((f.filter(like="_frac") >= 0) & (f.filter(like="_frac") <= 1)).all().all()


# ---------------- README provenance ----------------

def _numbers_from_results():
    nums = set()

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            nums.add(float(x))
        elif isinstance(x, str):
            nums.update(float(t) for t in re.findall(r"\d+(?:\.\d+)?", x))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for f in make_readme.FILES:
        walk(json.loads((ROOT / "results" / f).read_text(encoding="utf-8")))
    return nums


def test_readme_is_rendered_from_results():
    assert (ROOT / "README.md").read_text(encoding="utf-8") == make_readme.render()


def test_readme_starts_with_disclaimer():
    head = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[:4]
    assert any(DISCLAIMER in line for line in head)


def test_template_holds_no_numbers():
    text = re.sub(r"\{[a-z_0-9]+\}", "", make_readme.TEMPLATE)
    for s in make_readme.STATIC_DIGITS:
        text = text.replace(s, "")
    assert re.findall(r"\d", text) == []


def unbacked(text):
    """Numeric tokens in `text` that match no number in any results file."""
    for s in make_readme.STATIC_DIGITS:
        text = text.replace(s, "")
    nums = _numbers_from_results()
    missing = []
    for tok in re.findall(r"-?\d+(?:\.\d+)?", text):
        v = float(tok)
        d = len(tok.split(".")[1]) if "." in tok else 0
        if not any(abs(abs(round(n, d)) - abs(v)) < 1e-9 for n in nums):
            missing.append(tok)
    return missing


def test_every_readme_number_comes_from_results():
    assert unbacked((ROOT / "README.md").read_text(encoding="utf-8")) == []


def test_readme_check_catches_a_planted_number():
    text = make_readme.render().replace("| Empty cells |", "| Empty cells | 987654.321 |")
    assert unbacked(text) == ["987654.321"]
