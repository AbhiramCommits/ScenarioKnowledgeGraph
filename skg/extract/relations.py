"""Relation extraction from logs."""

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, lit
from pyspark.sql.functions import max as spark_max
from pyspark.sql.functions import min as spark_min

from skg.extract.events import derive_events, summarize

EVENT_SCHEMA = (
    "scenario_id string, src_id string, rel_type string, dst_id string, "
    "valid_from_ms long, valid_to_ms long, score double, features string"
)
SUMMARY_SCHEMA = (
    "scenario_id string, n_vehicles long, n_pedestrians long, n_cyclists long, "
    "ego_max_speed double, ego_end_speed double, ego_min_speed double, ego_turn_deg double, "
    "min_vehicle_m double, min_pedestrian_m double, min_cyclist_m double, description string"
)


def extract_travels_on_lane(df: DataFrame) -> DataFrame:
    """TRAVELS_ON_LANE: from the first to the last moment an agent is on a lane."""
    return (
        df.filter(col("lane_id") != "")
        .groupBy("scenario_id", "agent_id", "lane_id")
        .agg(spark_min("timestamp_ms").alias("valid_from_ms"), spark_max("timestamp_ms").alias("valid_to_ms"))
        .select(
            col("scenario_id"),
            col("agent_id").alias("src_id"),
            lit("TRAVELS_ON_LANE").alias("rel_type"),
            col("lane_id").alias("dst_id"),
            col("valid_from_ms"),
            col("valid_to_ms"),
            lit(0.0).alias("score"),
            lit("{}").alias("features"),
        )
    )


def extract_all_relations(df: DataFrame, ingested_at: str) -> DataFrame:
    """All edges: lanes travelled, and events found in the tracks."""
    events = df.groupBy("scenario_id").applyInPandas(derive_events, EVENT_SCHEMA)
    lanes = extract_travels_on_lane(df).withColumn("dst_type", lit("Lane"))
    return (
        lanes.unionByName(events.withColumn("dst_type", lit("Agent")))
        .withColumn("src_type", lit("Agent"))
        .withColumn("ingested_at", lit(ingested_at))
    )


def extract_summaries(df: DataFrame) -> DataFrame:
    """One row of statistics and a written description per scenario."""

    def one(tracks: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame([summarize(tracks, derive_events(tracks))])

    return df.groupBy("scenario_id").applyInPandas(one, SUMMARY_SCHEMA)
