from __future__ import annotations

from typing import Dict, Hashable
import numpy as np
from scipy.stats import kendalltau, spearmanr


def _align(pred: Dict[Hashable, float], truth: Dict[Hashable, float]):
    nodes = sorted(set(pred) & set(truth), key=lambda x: str(x))
    if len(nodes) < 2:
        return nodes, np.array([]), np.array([])
    return nodes, np.array([pred[n] for n in nodes], dtype=float), np.array([truth[n] for n in nodes], dtype=float)


def kendall_tau(pred, truth) -> float:
    _, x, y = _align(pred, truth)
    if len(x) < 2:
        return np.nan
    return float(kendalltau(x, y, nan_policy="omit").statistic)


def spearman_rho(pred, truth) -> float:
    _, x, y = _align(pred, truth)
    if len(x) < 2:
        return np.nan
    return float(spearmanr(x, y, nan_policy="omit").statistic)


def topk_overlap(pred, truth, frac=0.05) -> float:
    nodes, _, _ = _align(pred, truth)
    if not nodes:
        return np.nan
    k = max(1, int(round(frac * len(nodes))))
    p = set(sorted(nodes, key=lambda n: pred[n], reverse=True)[:k])
    t = set(sorted(nodes, key=lambda n: truth[n], reverse=True)[:k])
    return len(p & t) / k


def topk_error(pred, truth, frac=0.05) -> float:
    ov = topk_overlap(pred, truth, frac)
    return np.nan if np.isnan(ov) else 1.0 - ov


def monotonicity(scores) -> float:
    vals = np.array(list(scores.values()), dtype=float)
    n = len(vals)
    if n <= 1:
        return np.nan
    _, counts = np.unique(vals, return_counts=True)
    return float((1.0 - np.sum(counts * (counts - 1)) / (n * (n - 1))) ** 2)


def evaluate_scores(pred, truth, topk_frac=0.05) -> dict:
    return {
        "kendall_tau": kendall_tau(pred, truth),
        "spearman_rho": spearman_rho(pred, truth),
        "topk_overlap": topk_overlap(pred, truth, topk_frac),
        "topk_error": topk_error(pred, truth, topk_frac),
        "monotonicity": monotonicity(pred),
        "n_aligned": len(set(pred) & set(truth)),
    }
