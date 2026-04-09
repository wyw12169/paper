from __future__ import annotations

from typing import Dict

import numpy as np


def _filter_pairs(targets, preds):
    targets = np.asarray(targets, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64)
    mask = np.isfinite(targets) & np.isfinite(preds)
    return targets[mask], preds[mask]


def _rankdata(values):
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def srcc(targets, preds):
    targets, preds = _filter_pairs(targets, preds)
    if len(targets) < 2:
        return 0.0
    rt = _rankdata(targets)
    rp = _rankdata(preds)
    return float(np.corrcoef(rt, rp)[0, 1])


def plcc(targets, preds):
    targets, preds = _filter_pairs(targets, preds)
    if len(targets) < 2:
        return 0.0
    return float(np.corrcoef(targets, preds)[0, 1])


def rmse(targets, preds):
    targets, preds = _filter_pairs(targets, preds)
    if len(targets) == 0:
        return 0.0
    return float(np.sqrt(np.mean((targets - preds) ** 2)))


def krcc(targets, preds):
    targets, preds = _filter_pairs(targets, preds)
    n = len(targets)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            concordant += np.sign(targets[i] - targets[j]) == np.sign(preds[i] - preds[j])
            discordant += np.sign(targets[i] - targets[j]) != np.sign(preds[i] - preds[j])
    denom = concordant + discordant
    return float((concordant - discordant) / denom) if denom > 0 else 0.0


def summarize_quality_metrics(targets, preds) -> Dict[str, float]:
    return {
        "srcc": srcc(targets, preds),
        "plcc": plcc(targets, preds),
        "krcc": krcc(targets, preds),
        "rmse": rmse(targets, preds),
    }
