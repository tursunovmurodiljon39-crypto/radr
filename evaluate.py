"""Evaluate recognition quality against ground truth."""
from __future__ import annotations

import pandas as pd

from validator import clean


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(truth: str, pred: str) -> float:
    if not truth:
        return 0.0
    return max(0.0, 1 - levenshtein(truth, pred) / max(len(truth), len(pred), 1))


def summarize(rows: list[dict]) -> tuple[dict, pd.DataFrame]:
    """rows: dicts with keys filename, truth, pred, detected."""
    df = pd.DataFrame(rows)
    if df.empty:
        return {"images": 0, "detection_rate": 0, "exact_match": 0, "char_accuracy": 0}, df
    df["truth_n"] = df["truth"].map(clean)
    df["pred_n"] = df["pred"].fillna("").map(clean)
    df["correct"] = df["truth_n"] == df["pred_n"]
    df["char_acc"] = [char_accuracy(t, p) for t, p in zip(df["truth_n"], df["pred_n"])]
    metrics = {"images": len(df), "detection_rate": df["detected"].mean(),
               "exact_match": df["correct"].mean(), "char_accuracy": df["char_acc"].mean()}
    return metrics, df
