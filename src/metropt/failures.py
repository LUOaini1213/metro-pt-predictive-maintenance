"""Documented failure windows of MetroPT-3.

Source: "Data Description_Metro.pdf" shipped inside the UCI MetroPT-3 zip
(UCI id 791, DOI 10.24432/C5VW3R), page 3, "Failure Information" table.
The table numbers the rows #1, #1, #3, #4; we renumber them 1..4.
Times are local logger time as printed (no timezone given in the source).
"""
from __future__ import annotations

import pandas as pd

FAILURES = [
    # id, start, end, mode, severity (as printed), report note (as printed)
    (1, "2020-04-18 00:00", "2020-04-18 23:59", "Air leak", "High stress", ""),
    (2, "2020-05-29 23:30", "2020-05-30 06:00", "Air leak", "High stress", "Maintenance on 30Apr at 12:00"),
    (3, "2020-06-05 10:00", "2020-06-07 14:30", "Air leak", "High stress", "Maintenance on 8Jun at 16:00"),
    (4, "2020-07-15 14:30", "2020-07-15 19:00", "Air leak", "High stress", "Maintenance on 16Jul at 00:00"),
]


def failure_table() -> pd.DataFrame:
    df = pd.DataFrame(FAILURES, columns=["id", "start", "end", "mode", "severity", "report"])
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    return df
