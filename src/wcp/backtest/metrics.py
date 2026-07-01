from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def log_loss(p_true_seq: Iterable[float]) -> float:
    eps = 1e-15
    arr = np.asarray(list(p_true_seq), dtype=float)
    arr = np.clip(arr, eps, 1.0)
    return float(-np.log(arr).mean())


def _outcome_vec(outcome: str) -> np.ndarray:
    return {
        "H": np.array([1.0, 0.0, 0.0]),
        "D": np.array([0.0, 1.0, 0.0]),
        "A": np.array([0.0, 0.0, 1.0]),
    }[outcome]


def brier_1x2(pred_1x2: list[tuple[float, float, float]],
              outcomes: list[str]) -> float:
    if len(pred_1x2) != len(outcomes):
        raise ValueError("length mismatch")
    total = 0.0
    for p, o in zip(pred_1x2, outcomes):
        truth = _outcome_vec(o)
        total += float(np.sum((np.asarray(p) - truth) ** 2))
    return total / len(pred_1x2)


def rps(pred_1x2: list[tuple[float, float, float]],
        outcomes: list[str]) -> float:
    if len(pred_1x2) != len(outcomes):
        raise ValueError("length mismatch")
    total = 0.0
    for p, o in zip(pred_1x2, outcomes):
        cum_pred = np.cumsum(np.asarray(p))
        cum_truth = np.cumsum(_outcome_vec(o))
        total += 0.5 * float(np.sum((cum_pred[:-1] - cum_truth[:-1]) ** 2))
    return total / len(pred_1x2)


def calibration_bins(pred_probs: list[float], outcomes: list[bool],
                     n_bins: int = 10) -> list[tuple[float, float, int]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    probs = np.asarray(pred_probs, dtype=float)
    outs = np.asarray(outcomes, dtype=bool)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        count = int(mask.sum())
        if count == 0:
            bins.append(((lo + hi) / 2, 0.0, 0))
        else:
            bins.append((float(probs[mask].mean()),
                         float(outs[mask].mean()),
                         count))
    return bins
