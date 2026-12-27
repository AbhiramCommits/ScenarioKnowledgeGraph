#!/usr/bin/env python
"""Run every query with every search method on the real Argoverse 2 graph.

Writes results/av2/runs.json (ranked scenario ids and latency), corpus.json, and
events.csv (a sample of events to check by eye). scripts/score_av2.py turns the
judgements into metrics.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from skg.baselines.sql_baseline import SQLBaseline
from skg.bench.queries import QUERIES
from skg.graph import MemoryGraphStore
from skg.graph.loader import load_graph_from_parquet
from skg.retrieval import HybridRetriever
from skg.retrieval.embed import load_encoder

EVENT_TYPES = ("CUTS_IN", "BRAKES", "CROSSES", "ONCOMING_AT_TURN", "NEAR_MISS")
EVENTS_PER_TYPE = 10
RANDOM_SCENES = 30
REPEATS = 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default="data/av2_graph")
    parser.add_argument("--out", default="results/av2")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = pd.read_parquet(Path(args.graph) / "scenario_summary.parquet").sort_values("scenario_id")
    store = MemoryGraphStore()
    loaded = load_graph_from_parquet(store, args.graph)
    retriever = HybridRetriever(summary, load_encoder(), store)
    sql = SQLBaseline(summary)

    methods = {
        "sql": lambda q: sql.search(q.sql),
        "bm25": lambda q: ids(retriever.search(q.text, legs=("sparse",))),
        "dense": lambda q: ids(retriever.search(q.text, legs=("dense",))),
        "graph": lambda q: ids(retriever.search(q.text, q.pattern, legs=("graph",))),
        "hybrid": lambda q: ids(retriever.search(q.text, q.pattern)),
    }
    runs: dict = {}
    times: dict[str, list[float]] = {name: [] for name in methods}
    for key, query in QUERIES.items():
        runs[key] = {}
        for name, search in methods.items():
            search(query)
            for _ in range(REPEATS):
                start = time.perf_counter()
                runs[key][name] = search(query)
                times[name].append((time.perf_counter() - start) * 1000)

    rng = random.Random(7)
    latency = {
        name: {f"p{p}_ms": round(float(np.percentile(t, p)), 2) for p in (50, 95, 99)} for name, t in times.items()
    }
    result = {
        "queries": {key: query.text for key, query in QUERIES.items()},
        "runs": runs,
        "random_scenes": rng.sample(summary["scenario_id"].tolist(), RANDOM_SCENES),
        "latency": latency,
    }
    (out / "runs.json").write_text(json.dumps(result, indent=1) + "\n")

    stats = json.loads((Path(args.graph) / "stats.json").read_text())
    (out / "corpus.json").write_text(json.dumps({**stats, **loaded}, indent=2) + "\n")

    rows = []
    for rel_type in EVENT_TYPES:
        edges = sorted(store.edges(rel_type), key=lambda e: (e[0], e[2]["valid_from_ms"]))
        for src, _, props in rng.sample(edges, min(EVENTS_PER_TYPE, len(edges))):
            scenario, agent = src.split("/")
            rows.append([rel_type, scenario, agent, props["valid_from_ms"], props["valid_to_ms"]])
    columns = ["rel_type", "scenario_id", "agent_id", "from_ms", "to_ms"]
    pd.DataFrame(rows, columns=columns).to_csv(out / "events.csv", index=False)
    print(json.dumps(latency, indent=2))


def ids(results: list[dict]) -> list[str]:
    return [r["scenario_id"] for r in results]


if __name__ == "__main__":
    main()
