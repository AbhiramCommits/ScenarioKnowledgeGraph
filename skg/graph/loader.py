"""Load graph data from Parquet files."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from skg.graph.store import GraphStore

ID_COLUMNS = {"Scenario": "scenario_id", "Agent": "agent_id", "Lane": "lane_id"}


def node_key(node_type: str, scenario_id: str, name: str) -> str:
    """Agent and lane names repeat between scenarios, so prefix them."""
    return scenario_id if node_type == "Scenario" else f"{scenario_id}/{name}"


def load_graph_from_parquet(graph_store: GraphStore, data_dir: str | Path) -> dict:
    """Load every node and edge written by the extraction job."""
    data_dir = Path(data_dir)
    node_types: Counter[str] = Counter()
    edge_types: Counter[str] = Counter()

    for node_file in sorted((data_dir / "nodes").glob("*/*.parquet")):
        for row in pd.read_parquet(node_file).to_dict("records"):
            node_type = row.pop("node_label")
            key = node_key(node_type, row["scenario_id"], str(row[ID_COLUMNS[node_type]]))
            graph_store.upsert_node(key, node_type, row)
            node_types[node_type] += 1

    for edge_file in sorted((data_dir / "edges").glob("*/*.parquet")):
        for row in pd.read_parquet(edge_file).to_dict("records"):
            scenario = row["scenario_id"]
            src_type, dst_type, rel_type = row.pop("src_type"), row.pop("dst_type"), row.pop("rel_type")
            src = node_key(src_type, scenario, str(row.pop("src_id")))
            dst = node_key(dst_type, scenario, str(row.pop("dst_id")))
            row["features"] = json.loads(row["features"])
            graph_store.upsert_edge(src, src_type, rel_type, dst, dst_type, row)
            edge_types[rel_type] += 1

    return {
        "n_nodes_loaded": sum(node_types.values()),
        "n_edges_loaded": sum(edge_types.values()),
        "node_types": dict(node_types),
        "edge_types": dict(edge_types),
    }
