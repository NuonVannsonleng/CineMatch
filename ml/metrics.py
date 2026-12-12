"""Ranking and rating metrics (pure functions, unit tested).

Precision@K policy: hits / K, always dividing by K even when fewer than K
items were recommended (a short list is penalised, never rewarded).
Recall@K: hits / number of relevant held-out items for that user.
NDCG@K: DCG with binary gains, log2 discount, normalised by the ideal DCG
(min(K, #relevant) hits at the top).
"""
from __future__ import annotations

import numpy as np


def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    hits = sum(1 for m in recommended[:k] if m in relevant)
    return hits / k


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    if not relevant:
        return float("nan")
    hits = sum(1 for m in recommended[:k] if m in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    if not relevant:
        return float("nan")
    dcg = sum(1.0 / np.log2(rank + 2) for rank, m in enumerate(recommended[:k]) if m in relevant)
    ideal = sum(1.0 / np.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return dcg / ideal


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))
