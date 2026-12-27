"""Load real scenarios from the Argoverse 2 motion forecasting validation set.

The files are public (CC BY-NC-SA 4.0) and are not redistributed here. Each
scenario is 11 seconds at 10 Hz. The recording car is the ego.
"""

import io
import json
import re
import urllib.parse
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "https://argoverse.s3.us-east-1.amazonaws.com"
PREFIX = "datasets/av2/motion-forecasting/val/"
AGENT_TYPES = {
    "vehicle": "VEHICLE",
    "bus": "VEHICLE",
    "motorcyclist": "CYCLIST",
    "cyclist": "CYCLIST",
    "pedestrian": "PEDESTRIAN",
}
MAX_LANE_DISTANCE_M = 3.0
EDGE_STEPS = 5  # dropped at both ends of every track, see trim_edges


def list_scenarios(n: int) -> list[str]:
    """First ``n`` scenario ids, in the bucket's alphabetical (random UUID) order."""
    ids: list[str] = []
    token = ""
    while len(ids) < n:
        url = f"{BUCKET}/?list-type=2&delimiter=/&prefix={PREFIX}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        with urllib.request.urlopen(url, timeout=60) as response:
            page = response.read().decode()
        ids += re.findall(rf"<Prefix>{PREFIX}([0-9a-f-]+)/</Prefix>", page)
        match = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", page)
        if not match:
            break
        token = match.group(1)
    return ids[:n]


def fetch(scenario_id: str) -> tuple[pd.DataFrame, dict]:
    """Download one scenario's tracks and map."""
    base = f"{BUCKET}/{PREFIX}{scenario_id}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{base}/scenario_{scenario_id}.parquet", timeout=60) as response:
                tracks = pd.read_parquet(io.BytesIO(response.read()))
            with urllib.request.urlopen(f"{base}/log_map_archive_{scenario_id}.json", timeout=60) as response:
                return tracks, json.load(response)
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError("unreachable")


def assign_lanes(xy: np.ndarray, heading: np.ndarray, lanes: dict) -> np.ndarray:
    """Nearest lane whose direction is within 60 degrees, or "" if none is close."""
    points, directions, owners = [], [], []
    for lane_id, lane in lanes.items():
        line = np.array([[p["x"], p["y"]] for p in lane["centerline"]])
        points.append(line)
        step = np.gradient(line, axis=0)
        directions.append(np.arctan2(step[:, 1], step[:, 0]))
        owners += [lane_id] * len(line)
    if not points:
        return np.full(len(xy), "", dtype=object)
    line_xy, line_heading = np.concatenate(points), np.concatenate(directions)
    names = np.array(owners, dtype=object)
    distance = np.linalg.norm(xy[:, None] - line_xy[None], axis=2)
    turned = np.abs(np.angle(np.exp(1j * (heading[:, None] - line_heading[None]))))
    distance[turned > np.pi / 3] = np.inf
    best = distance.argmin(axis=1)
    lane_ids = names[best]
    lane_ids[distance[np.arange(len(xy)), best] > MAX_LANE_DISTANCE_M] = ""
    return lane_ids


def trim_edges(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop the first and last half second of every track.

    The dataset's smoothing squeezes positions together there, and speeds often
    read zero in the first frames and the last one. A car at 15 m/s would seem
    to stop.
    """
    order = raw.sort_values(["track_id", "timestep"]).groupby("track_id")
    keep = (order.cumcount() >= EDGE_STEPS) & (order.cumcount(ascending=False) >= EDGE_STEPS)
    return raw[keep.reindex(raw.index)]


def to_tracks(raw: pd.DataFrame, lane_map: dict) -> pd.DataFrame:
    """Convert one raw scenario to the track schema in ``skg.logs.schema``."""
    raw = trim_edges(raw)
    is_ego = raw["track_id"] == "AV"
    raw = raw[is_ego | raw["object_type"].isin(AGENT_TYPES)]
    is_ego = raw["track_id"] == "AV"
    heading = raw["heading"].to_numpy()
    lanes = assign_lanes(raw[["position_x", "position_y"]].to_numpy(), heading, lane_map["lane_segments"])
    kinds = raw["object_type"].map(AGENT_TYPES)
    lanes[(kinds == "PEDESTRIAN").to_numpy()] = ""
    return pd.DataFrame(
        {
            "scenario_id": raw["scenario_id"].astype(str),
            "timestamp_ms": raw["timestep"].astype("int64") * 100,
            "agent_id": np.where(is_ego, "ego", raw["track_id"].astype(str)),
            "agent_type": np.where(is_ego, "EGO", kinds),
            "x": raw["position_x"].astype(float),
            "y": raw["position_y"].astype(float),
            "heading": heading.astype(float),
            "velocity_x": raw["velocity_x"].astype(float),
            "velocity_y": raw["velocity_y"].astype(float),
            "lane_id": lanes.astype(str),
            "is_ego": is_ego.to_numpy(),
        }
    ).reset_index(drop=True)


def load(scenario_ids: list[str], workers: int = 16) -> Iterator[pd.DataFrame]:
    """Download and convert scenarios, a few at a time."""
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(scenario_ids), workers * 4):
            batch = scenario_ids[start : start + workers * 4]
            for raw, lane_map in pool.map(fetch, batch):
                yield to_tracks(raw, lane_map)


def write_corpus(n: int, out_dir: str | Path, per_file: int = 200) -> int:
    """Write tracks as Parquet, ready for ``skg.extract.spark_job``."""
    out = Path(out_dir) / "scenarios"
    out.mkdir(parents=True, exist_ok=True)
    held: list[pd.DataFrame] = []
    part = done = 0
    for tracks in load(list_scenarios(n)):
        held.append(tracks)
        done += 1
        if len(held) == per_file:
            pd.concat(held).to_parquet(out / f"part-{part:03d}.parquet", index=False)
            held, part = [], part + 1
            print(f"  {done} scenarios", flush=True)
    if held:
        pd.concat(held).to_parquet(out / f"part-{part:03d}.parquet", index=False)
    return done


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4000)
    parser.add_argument("--out", default="data/av2")
    arguments = parser.parse_args()
    print(f"{write_corpus(arguments.n, arguments.out)} scenarios in {arguments.out}")
