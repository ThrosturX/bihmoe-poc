from __future__ import annotations
from typing import Tuple
import numpy as np

def accuracy(pred: np.ndarray, gold: np.ndarray) -> float:
    return float((pred == gold).mean())

def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Basic ROC AUC for binary labels in {0,1}. No sklearn dependency.
    Returns NaN if degenerate.
    """
    labels = labels.astype(np.int32)
    if labels.min() == labels.max():
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(scores), dtype=np.float64)

    pos = labels == 1
    n_pos = pos.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Mann–Whitney U statistic
    u = ranks[pos].sum() - n_pos * (n_pos - 1) / 2.0
    auc = u / (n_pos * n_neg)
    return float(auc)
