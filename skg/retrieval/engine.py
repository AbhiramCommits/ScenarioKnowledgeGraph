"""Hybrid retrieval engine fusing several searches."""

import pandas as pd

from skg.graph import MemoryGraphStore
from skg.retrieval.dense import DenseIndex
from skg.retrieval.embed import Encoder
from skg.retrieval.fusion import reciprocal_rank_fusion
from skg.retrieval.patterns import Step, search_pattern
from skg.retrieval.sparse import SparseIndex

LEGS = ("dense", "sparse", "graph")


class HybridRetriever:
    """Search scenarios by sentence (dense, sparse) and by event pattern (graph)."""

    def __init__(self, summary_df: pd.DataFrame, encode: Encoder, graph_store: MemoryGraphStore) -> None:
        """Index the descriptions in ``summary_df``."""
        self.scenario_ids = [str(s) for s in summary_df["scenario_id"]]
        self.position = {s: i for i, s in enumerate(self.scenario_ids)}
        descriptions = summary_df["description"].tolist()
        self.encode = encode
        self.dense_index = DenseIndex(encode(descriptions))
        self.sparse_index = SparseIndex(descriptions)
        self.graph_store = graph_store

    def search(
        self,
        query: str,
        pattern: list[Step] | None = None,
        k: int = 10,
        legs: tuple[str, ...] = LEGS,
        weights: dict[str, float] | None = None,
        depth: int = 50,
    ) -> list[dict]:
        """Top ``k`` scenarios. The graph leg only runs when a pattern is given."""
        rankings: dict[str, list[tuple[int, float]]] = {}
        if "dense" in legs:
            rankings["dense"] = self.dense_index.search(self.encode([query])[0], k=depth)
        if "sparse" in legs:
            rankings["sparse"] = self.sparse_index.search(query, k=depth)
        if "graph" in legs and pattern:
            found = search_pattern(self.graph_store, pattern, k=depth)
            rankings["graph"] = [(self.position[s], score) for s, score in found if s in self.position]
        if not rankings:
            return []

        fused = reciprocal_rank_fusion(rankings, weights=weights, top_k=k)
        return [{"scenario_id": self.scenario_ids[i], "score": float(score)} for i, score in fused]
