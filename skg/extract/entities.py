"""Entity extraction from raw logs."""

from datetime import datetime

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, lit


def extract_agents(df: DataFrame) -> DataFrame:
    """Extract Agent nodes."""
    now = datetime.utcnow().isoformat()

    agents = (
        df.select("scenario_id", "agent_id", "agent_type", "is_ego")
        .distinct()
        .select(
            col("scenario_id"),
            col("agent_id"),
            lit("Agent").alias("node_label"),
            col("agent_type"),
            col("is_ego"),
            lit(now).alias("ingested_at"),
        )
    )

    return agents


def extract_lanes(df: DataFrame) -> DataFrame:
    """Extract Lane nodes."""
    now = datetime.utcnow().isoformat()

    lanes = (
        df.filter(col("lane_id") != "")
        .select("scenario_id", "lane_id")
        .distinct()
        .select(
            col("scenario_id"),
            col("lane_id"),
            lit("Lane").alias("node_label"),
            lit(now).alias("ingested_at"),
        )
    )

    return lanes
