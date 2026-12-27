"""Ranking metrics."""

import math


def compute_metrics(retrieved: list[str], relevant: set[str], k: int = 10) -> dict[str, float]:
    """Precision, MRR and nDCG in the top ``k``. Missing results count as wrong."""
    hits = [doc in relevant for doc in retrieved[:k]]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "P@5": sum(hits[:5]) / 5,
        f"P@{k}": sum(hits) / k,
        "MRR": next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0),
        f"nDCG@{k}": sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal if ideal else 0.0,
    }
