"""PySpark semantic extraction job."""

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import lit

from skg.extract.entities import extract_agents, extract_lanes
from skg.extract.relations import extract_all_relations, extract_summaries


def run_extraction(input_dir: str, output_dir: str) -> dict:
    """Turn raw tracks into graph nodes, edges and scenario summaries."""
    input_path = Path(input_dir) / "scenarios" / "*.parquet"
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder.appName("SKG-Extraction")
        .config("spark.driver.memory", os.environ.get("SKG_SPARK_MEMORY", "2g"))
        .getOrCreate()
    )
    start_time = time.time()
    now = datetime.now(UTC).isoformat()
    tracks = spark.read.parquet(str(input_path))

    summaries = extract_summaries(tracks).withColumn("node_label", lit("Scenario")).withColumn("ingested_at", lit(now))
    nodes, edges = output_path / "nodes", output_path / "edges"
    summaries.coalesce(1).write.mode("overwrite").parquet(str(nodes / "scenarios"))
    extract_agents(tracks).coalesce(1).write.mode("overwrite").parquet(str(nodes / "agents"))
    extract_lanes(tracks).coalesce(1).write.mode("overwrite").parquet(str(nodes / "lanes"))
    extract_all_relations(tracks, now).coalesce(1).write.mode("overwrite").parquet(str(edges / "all_relations"))
    elapsed = time.time() - start_time

    raw_count = tracks.count()
    spark_version, partitions = spark.version, spark.sparkContext.defaultParallelism
    spark.stop()

    pd.read_parquet(nodes / "scenarios").to_parquet(output_path / "scenario_summary.parquet", index=False)
    relations = pd.read_parquet(edges / "all_relations", columns=["scenario_id", "rel_type"])
    counts = relations["rel_type"].value_counts()
    stats = {
        "raw_track_points": int(raw_count),
        "n_scenarios": len(pd.read_parquet(nodes / "scenarios", columns=["scenario_id"])),
        "n_agents": len(pd.read_parquet(nodes / "agents", columns=["scenario_id"])),
        "n_lanes": len(pd.read_parquet(nodes / "lanes", columns=["scenario_id"])),
        "n_edges": len(relations),
        "edges_by_type": {str(k): int(v) for k, v in counts.items()},
        "scenarios_by_type": {
            str(k): int(v) for k, v in relations.groupby("rel_type")["scenario_id"].nunique().items()
        },
        "wall_clock_seconds": round(elapsed, 2),
        "rows_per_second": round(raw_count / elapsed),
        "spark_version": spark_version,
        "spark_partitions": partitions,
    }
    (output_path / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_dir", default="data/raw", help="Input directory")
    parser.add_argument("--out", dest="output_dir", default="data/graph", help="Output directory")
    args = parser.parse_args()
    run_extraction(args.input_dir, args.output_dir)
