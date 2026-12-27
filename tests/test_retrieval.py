"""Tests for retrieval."""

import numpy as np
import pandas as pd
import pytest

from skg.baselines.sql_baseline import SQLBaseline
from skg.bench.evaluate import compute_metrics
from skg.bench.queries import QUERIES
from skg.graph import MemoryGraphStore
from skg.retrieval import HybridRetriever
from skg.retrieval.fusion import reciprocal_rank_fusion
from skg.retrieval.patterns import Step

WORDS = ["cuts", "brakes", "crosses", "follows"]


def encode(texts: list[str]) -> np.ndarray:
    """Count known words, instead of downloading a language model."""
    return np.array([[text.split().count(word) for word in WORDS] for text in texts], dtype=np.float32)


@pytest.fixture
def summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scenario_id": ["s0", "s1", "s2", "s3"],
            "description": ["a car cuts in", "the car ahead brakes", "a pedestrian crosses", "the ego follows a car"],
            "ego_max_speed": [5.0, 6.0, 7.0, 8.0],
            "ego_min_speed": [5.0, 0.0, 0.0, 8.0],
            "ego_turn_deg": [0.0, 0.0, 0.0, 90.0],
            "min_vehicle_m": [3.0, 9.0, 9.0, 9.0],
            "min_pedestrian_m": [np.inf, np.inf, 4.0, 50.0],
            "min_cyclist_m": [np.inf] * 4,
        }
    )


@pytest.fixture
def retriever(summary: pd.DataFrame) -> HybridRetriever:
    store = MemoryGraphStore()
    props = {"scenario_id": "s1", "valid_from_ms": 0, "valid_to_ms": 9, "score": 1.0}
    store.upsert_edge("s1/a", "Agent", "BRAKES", "s1/ego", "Agent", props)
    return HybridRetriever(summary, encode, store)


@pytest.mark.parametrize("leg", ["dense", "sparse", "graph"])
def test_each_search_finds_the_right_scene(retriever: HybridRetriever, leg: str) -> None:
    results = retriever.search("brakes", [Step("BRAKES")], legs=(leg,), k=1)
    assert [r["scenario_id"] for r in results] == ["s1"]


def test_hybrid_puts_the_agreed_scene_first(retriever: HybridRetriever) -> None:
    assert retriever.search("brakes", [Step("BRAKES")])[0]["scenario_id"] == "s1"


def test_graph_returns_nothing_rather_than_guessing(retriever: HybridRetriever) -> None:
    assert retriever.search("cuts", [Step("CUTS_IN")], legs=("graph",)) == []


def test_rrf_fusion() -> None:
    rankings = {"leg1": [(1, 10.0), (2, 9.0), (3, 8.0)], "leg2": [(3, 10.0), (1, 5.0), (2, 4.0)]}
    assert [doc for doc, _ in reciprocal_rank_fusion(rankings, top_k=3)] == [1, 3, 2]


def test_sql_filters_run(summary: pd.DataFrame) -> None:
    baseline = SQLBaseline(summary)
    assert baseline.search(QUERIES["pedestrian_crosses"].sql) == ["s2"]
    for query in QUERIES.values():
        baseline.search(query.sql)
    baseline.close()


def test_metrics() -> None:
    scores = compute_metrics(["a", "x", "b"], {"a", "b", "c"})
    assert scores["P@10"] == 0.2
    assert scores["MRR"] == 1.0
    assert scores["nDCG@10"] == pytest.approx((1 + 0.5) / (1 + 0.6309 + 0.5), abs=1e-3)
    assert compute_metrics([], {"a"})["nDCG@10"] == 0.0
