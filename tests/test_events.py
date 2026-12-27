"""Events are found in hand-built scenes where the right answer is known."""

import json

import numpy as np
import pandas as pd

from skg.extract.events import derive_events, summarize
from skg.graph import MemoryGraphStore
from skg.logs.av2 import assign_lanes
from skg.retrieval.patterns import Step, search_pattern

STEPS = 110
T = np.arange(STEPS) / 10


def agent(name: str, kind: str, x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    x, y = np.broadcast_to(x, STEPS).astype(float), np.broadcast_to(y, STEPS).astype(float)
    vx, vy = np.gradient(x, 0.1), np.gradient(y, 0.1)
    return pd.DataFrame(
        {
            "scenario_id": "s",
            "timestamp_ms": (T * 1000).round().astype(int),
            "agent_id": name,
            "agent_type": kind,
            "x": x,
            "y": y,
            "heading": np.arctan2(vy, vx),
            "velocity_x": vx,
            "velocity_y": vy,
            "lane_id": "1",
            "is_ego": kind == "EGO",
        }
    )


def found(*agents: pd.DataFrame) -> dict[str, list[str]]:
    events = derive_events(pd.concat(agents))
    return {k: list(v) for k, v in events.groupby("rel_type")["src_id"]}


EGO = agent("ego", "EGO", 10 * T, np.zeros(1))


def test_cut_in_only_counts_a_car_that_changes_lane_ahead() -> None:
    sideways = np.clip(3.5 - (T - 3) * 1.75, 0, 3.5)
    assert found(EGO, agent("a", "VEHICLE", 12 + 10 * T, sideways))["CUTS_IN"] == ["a"]
    assert "CUTS_IN" not in found(EGO, agent("a", "VEHICLE", 12 + 10 * T, np.full(1, 3.5)))
    assert "CUTS_IN" not in found(EGO, agent("a", "VEHICLE", -12 + 10 * T, sideways))


def test_lead_that_brakes() -> None:
    speed = np.where(T < 4, 10, np.maximum(10 - 4 * (T - 4), 2))
    lead = agent("a", "VEHICLE", 25 + np.cumsum(speed) * 0.1, np.zeros(1))
    events = found(EGO, lead)
    assert events["BRAKES"] == ["a"]
    assert "BRAKES" not in found(EGO, agent("a", "VEHICLE", 25 + 10 * T, np.zeros(1)))


def test_crossing_needs_to_reach_the_other_side() -> None:
    assert found(EGO, agent("p", "PEDESTRIAN", np.full(1, 60.0), -6 + 1.5 * T))["CROSSES"] == ["p"]
    assert "CROSSES" not in found(EGO, agent("p", "PEDESTRIAN", np.full(1, 60.0), np.minimum(-6 + 1.5 * T, -2)))


def test_left_turn_with_oncoming_car() -> None:
    angle = np.clip((T - 3) / 4, 0, 1) * np.pi / 2
    x, y = np.cumsum(6 * np.cos(angle)) * 0.1, np.cumsum(6 * np.sin(angle)) * 0.1
    events = found(agent("ego", "EGO", x, y), agent("a", "VEHICLE", 70 - 8 * T, np.full(1, 3.5)))
    assert events["TURNS_LEFT"] == ["ego"]
    assert events["ONCOMING_AT_TURN"] == ["a"]


def test_stop_and_parked_ego() -> None:
    speed = np.maximum(10 - 2 * T, 0)
    events = found(agent("ego", "EGO", np.cumsum(speed) * 0.1, np.zeros(1)))
    assert events["STOPS"] == ["ego"]
    assert found(agent("ego", "EGO", np.zeros(1), np.zeros(1))) == {}


def test_summary_tells_the_events() -> None:
    tracks = pd.concat([EGO, agent("p", "PEDESTRIAN", np.full(1, 60.0), -6 + 1.5 * T)])
    row = summarize(tracks, derive_events(tracks))
    assert row["description"] == "a pedestrian crosses the road in front of the ego"
    assert row["n_pedestrians"] == 1


def test_lanes_follow_direction() -> None:
    def lane(y: float, sign: int) -> dict:
        return {"centerline": [{"x": sign * x, "y": y} for x in range(-20, 21)]}

    lanes = {"east": lane(0, 1), "west": lane(1, -1)}
    xy = np.array([[0.0, 0.6], [0.0, 0.4], [0.0, 30.0]])
    assert list(assign_lanes(xy, np.array([0.0, np.pi, 0.0]), lanes)) == ["east", "west", ""]


def store_with(*edges: tuple[str, str, str, int, int]) -> MemoryGraphStore:
    store = MemoryGraphStore()
    for scenario, name, rel, start, end in edges:
        store.upsert_node(f"{scenario}/{name}", "Agent", {"agent_type": "VEHICLE"})
        props = {"scenario_id": scenario, "valid_from_ms": start, "valid_to_ms": end, "score": 1.0}
        store.upsert_edge(f"{scenario}/{name}", "Agent", rel, f"{scenario}/ego", "Agent", {**props, "ingested_at": "1"})
    return store


def test_pattern_needs_the_same_car_in_the_right_order() -> None:
    store = store_with(
        ("same", "a", "CUTS_IN", 0, 10), ("same", "a", "BRAKES", 20, 30),
        ("other", "a", "CUTS_IN", 0, 10), ("other", "b", "BRAKES", 20, 30),
        ("early", "a", "CUTS_IN", 20, 30), ("early", "a", "BRAKES", 0, 10),
    )  # fmt: skip
    steps = [Step("CUTS_IN"), Step("BRAKES", same_agent_as=0)]
    assert [s for s, _ in search_pattern(store, steps)] == ["same"]


def test_retracted_edges_stay_visible_in_the_past() -> None:
    store = store_with(("s", "a", "CUTS_IN", 0, 10))
    assert store.retract("s/a", "CUTS_IN", "s/ego", at="5") == 1
    assert store.edges("CUTS_IN") == []
    assert len(store.edges("CUTS_IN", known_at="3")) == 1
    assert store.edges("CUTS_IN", known_at="0") == []


def test_features_are_json() -> None:
    events = derive_events(pd.concat([EGO, agent("p", "PEDESTRIAN", np.full(1, 60.0), -6 + 1.5 * T)]))
    assert json.loads(events["features"].iloc[0])["gap_m"] > 0
