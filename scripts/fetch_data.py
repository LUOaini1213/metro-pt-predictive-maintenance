"""Download the MetroPT-3 zip from UCI into data/raw/ and verify SHA-256.

The raw CSV (about 208 MB) is not committed. Licence: CC BY 4.0 (see docs/sources.md).
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
ZIP_SHA256 = "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"
CSV_NAME = "MetroPT3(AirCompressor).csv"
CSV_SHA256 = "db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24"
PDF_NAME = "Data Description_Metro.pdf"
PDF_SHA256 = "b00fac0e8899854078309bef4adaa480d82ecf14dc81c5097c3646973e824127"

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(path: Path, expected: str) -> None:
    got = sha256(path)
    if got != expected:
        raise SystemExit(f"SHA-256 mismatch for {path.name}: {got} != {expected}")
    print("ok", path.name)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    z = RAW / "metropt3.zip"
    if not z.exists():
        urllib.request.urlretrieve(URL, z)
    check(z, ZIP_SHA256)
    with zipfile.ZipFile(z) as zf:
        for name in (CSV_NAME, PDF_NAME):
            zf.extract(name, RAW)
    check(RAW / CSV_NAME, CSV_SHA256)
    check(RAW / PDF_NAME, PDF_SHA256)
    print("next: python scripts/build_features.py", (RAW / CSV_NAME).relative_to(RAW.parents[1]))


if __name__ == "__main__":
    main()
