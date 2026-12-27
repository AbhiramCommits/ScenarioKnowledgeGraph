"""Work out what happened in one scenario from its tracks.

Everything is measured along the path the ego drove: ``s`` is the distance along
it and ``d`` the distance to its left. Each event becomes one graph edge.
"""

import json

import numpy as np
import pandas as pd

HZ = 10
EVENT_COLUMNS = ["scenario_id", "src_id", "rel_type", "dst_id", "valid_from_ms", "valid_to_ms", "score", "features"]


def _angle(a: np.ndarray, b: np.ndarray | float) -> np.ndarray:
    return np.abs(np.angle(np.exp(1j * (a - b))))


class EgoPath:
    """The line the ego drove, extended straight at both ends."""

    def __init__(self, xy: np.ndarray, heading: np.ndarray, extend: float = 60.0) -> None:
        keep = [0]
        for i in range(1, len(xy)):
            if np.linalg.norm(xy[i] - xy[keep[-1]]) >= 0.5:
                keep.append(i)
        first, last = heading[keep[0]], heading[keep[-1]]
        self.points = np.vstack(
            [
                xy[keep[0]] - extend * np.array([np.cos(first), np.sin(first)]),
                xy[keep],
                xy[keep[-1]] + extend * np.array([np.cos(last), np.sin(last)]),
            ]
        )
        self.step = np.diff(self.points, axis=0)
        self.length = np.linalg.norm(self.step, axis=1)
        self.start = np.concatenate([[0.0], np.cumsum(self.length)[:-1]])

    def project(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return s, d and the path's heading at the nearest point."""
        rel = xy[:, None] - self.points[None, :-1]
        t = np.clip((rel * self.step).sum(2) / self.length**2, 0, 1)
        away = rel - t[..., None] * self.step
        nearest = np.linalg.norm(away, axis=2).argmin(axis=1)
        row = np.arange(len(xy))
        s = self.start[nearest] + t[row, nearest] * self.length[nearest]
        unit = self.step[nearest] / self.length[nearest, None]
        offset = away[row, nearest]
        d = unit[:, 0] * offset[:, 1] - unit[:, 1] * offset[:, 0]
        return s, np.sign(d) * np.linalg.norm(offset, axis=1), np.arctan2(unit[:, 1], unit[:, 0])


def _runs(mask: np.ndarray, shortest: int) -> list[tuple[int, int]]:
    """Start and end (inclusive) of stretches where ``mask`` holds."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(a, b - 1) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= shortest]


def derive_events(tracks: pd.DataFrame) -> pd.DataFrame:
    """Find the events of one scenario."""
    scenario = str(tracks["scenario_id"].iloc[0])
    ego = tracks[tracks["is_ego"]].sort_values("timestamp_ms")
    events: list[dict] = []

    def add(src: str, rel: str, dst: str, start: int, end: int, score: float, **features: float) -> None:
        events.append(
            {
                "scenario_id": scenario,
                "src_id": src,
                "rel_type": rel,
                "dst_id": dst,
                "valid_from_ms": int(start),
                "valid_to_ms": int(end),
                "score": round(float(score), 4),
                "features": json.dumps({k: round(float(v), 2) for k, v in features.items()}),
            }
        )

    if len(ego) < 2 * HZ:
        return pd.DataFrame(events, columns=EVENT_COLUMNS)

    time = ego["timestamp_ms"].to_numpy()
    ego_xy = ego[["x", "y"]].to_numpy()
    ego_v = ego[["velocity_x", "velocity_y"]].to_numpy()
    ego_speed = np.linalg.norm(ego_v, axis=1)
    ego_heading = np.unwrap(ego["heading"].to_numpy())
    path = EgoPath(ego_xy, ego_heading)
    ego_s = path.project(ego_xy)[0]
    n = len(time)

    # What the ego did. Heading is only meaningful while it moves.
    moving = ego_speed > 1.0
    turned = ego_heading[moving][-1] - ego_heading[moving][0] if moving.sum() > HZ else 0.0
    turn = None
    if abs(turned) > np.radians(55):
        progress = (ego_heading - ego_heading[moving][0]) / turned
        turn = (int(np.argmax(progress > 0.1)), int(np.argmax(progress > 0.9)))
        name = "TURNS_LEFT" if turned > 0 else "TURNS_RIGHT"
        add("ego", name, "ego", time[turn[0]], time[turn[1]], abs(turned), degrees=np.degrees(abs(turned)))
    stopped = np.flatnonzero(ego_speed < 0.5)
    fast = np.flatnonzero(ego_speed > 3.0)
    if len(fast) and len(stopped) and stopped[-1] > fast[0]:
        stop = stopped[stopped > fast[0]][0]
        before = fast[fast < stop][-1]
        add("ego", "STOPS", "ego", time[before], time[stop], ego_speed[:stop].max(), from_mps=ego_speed[:stop].max())

    lead_gap = np.full(n, np.inf)
    lead_id = np.full(n, "", dtype=object)
    speeds: dict[str, np.ndarray] = {}

    for agent_id, rows in tracks[~tracks["is_ego"]].groupby("agent_id", sort=True):
        index = np.searchsorted(time, rows["timestamp_ms"].to_numpy())
        valid = index < n
        rows, index = rows[valid], index[valid]
        if len(rows) < HZ:
            continue
        order = np.argsort(index)
        rows, index = rows.iloc[order], index[order]
        kind = rows["agent_type"].iloc[0]
        xy = rows[["x", "y"]].to_numpy()
        velocity = rows[["velocity_x", "velocity_y"]].to_numpy()
        speed = np.linalg.norm(velocity, axis=1)
        heading = rows["heading"].to_numpy()
        s, d, path_heading = path.project(xy)
        ahead = s - ego_s[index]

        # Would the two centres pass within 1.5 m soon if both kept their speed?
        rel, closing = xy - ego_xy[index], velocity - ego_v[index]
        fastness = np.linalg.norm(closing, axis=1)
        when = -(rel * closing).sum(1) / np.maximum(fastness, 0.1) ** 2
        miss = np.linalg.norm(rel + when[:, None] * closing, axis=1)
        danger = (when > 0) & (when < 1.5) & (miss < 1.5) & (fastness > 3) & (ego_speed[index] > 1)
        for a, b in _runs(danger, 2):
            ttc = when[a : b + 1].min()
            add(agent_id, "NEAR_MISS", "ego", time[index[a]], time[index[b]], 1.5 - ttc, ttc_s=ttc)
            break

        if kind == "VEHICLE":
            along = _angle(heading, path_heading)
            leading = (ahead > 2) & (ahead < 40) & (np.abs(d) < 1.5) & (along < np.radians(30))
            closer = leading & (ahead < lead_gap[index])
            lead_gap[index[closer]] = ahead[closer]
            lead_id[index[closer]] = agent_id
            full = np.zeros(n)
            full[index] = speed
            speeds[str(agent_id)] = full

            arrive = (np.abs(d) < 1.0) & (ahead > 2) & (ahead < 25) & (speed > 2) & (ego_speed[index] > 2)
            arrive &= along < np.radians(40)
            for i in np.flatnonzero(arrive):
                back = slice(max(0, i - 4 * HZ), i)
                beside = (np.abs(d[back]) > 2.5) & (np.abs(d[back]) < 6) & (along[back] < np.radians(40))
                if beside.any():
                    j = back.start + np.flatnonzero(beside)[-1]
                    add(agent_id, "CUTS_IN", "ego", time[index[j]], time[index[i]], 25 - ahead[i], gap_m=ahead[i])
                    break

            if turn is not None and turned > 0:
                during = (index >= turn[0] - 2 * HZ) & (index <= turn[1])
                first = ego_heading[moving][0]
                facing = _angle(heading, first) > np.radians(150)
                offset = xy - ego_xy[turn[0]]
                front = offset @ np.array([np.cos(first), np.sin(first)])
                side = offset @ np.array([-np.sin(first), np.cos(first)])
                oncoming = during & facing & (speed > 2) & (front > -5) & (front < 60) & (side > 0) & (side < 15)
                for a, b in _runs(oncoming, 5):
                    near = np.linalg.norm(rel[a : b + 1], axis=1).min()
                    add(agent_id, "ONCOMING_AT_TURN", "ego", time[index[a]], time[index[b]], 60 - near, gap_m=near)
                    break
        else:
            left = d > 0
            for i in np.flatnonzero(left[1:] != left[:-1]) + 1:
                window = slice(max(0, i - 3 * HZ), i + 3 * HZ)
                both = d[window].max() > 1.0 and d[window].min() < -1.0
                if both and 0 < ahead[i] < 40 and speed[i] > 0.5:
                    a, b = max(0, i - HZ), min(len(d) - 1, i + HZ)
                    add(agent_id, "CROSSES", "ego", time[index[a]], time[index[b]], 40 - ahead[i], gap_m=ahead[i])
                    break

    for agent_id in dict.fromkeys(lead_id[lead_id != ""]):
        for a, b in _runs(lead_id == agent_id, HZ):
            gap = lead_gap[a : b + 1]
            add(agent_id, "LEADS", "ego", time[a], time[b], (b - a) / HZ, min_gap_m=gap.min())
            v = speeds[agent_id][a : b + 1]
            drop = np.array([v[max(0, i - 2 * HZ) : i + 1].max() - v[i] for i in range(len(v))])
            i = int(drop.argmax())
            if drop[i] > 3.0 and ego_speed[a : a + i + 1].max() > 3.0:
                start = max(0, i - 2 * HZ)
                add(agent_id, "BRAKES", "ego", time[a + start], time[a + i], drop[i], drop_mps=drop[i], gap_m=gap[i])

    return pd.DataFrame(events, columns=EVENT_COLUMNS)


def summarize(tracks: pd.DataFrame, events: pd.DataFrame) -> dict:
    """One table row per scenario: plain statistics, and events told in words."""
    ego = tracks[tracks["is_ego"]].sort_values("timestamp_ms")
    speed = np.hypot(ego["velocity_x"], ego["velocity_y"]).to_numpy()
    heading = np.unwrap(ego["heading"].to_numpy())
    others = tracks[~tracks["is_ego"]].merge(ego[["timestamp_ms", "x", "y"]], on="timestamp_ms", suffixes=("", "_ego"))
    distance = np.hypot(others["x"] - others["x_ego"], others["y"] - others["y_ego"])
    nearest = distance.groupby(others["agent_type"]).min()
    kinds = tracks.drop_duplicates("agent_id")["agent_type"].value_counts()
    return {
        "scenario_id": str(tracks["scenario_id"].iloc[0]),
        "n_vehicles": int(kinds.get("VEHICLE", 0)),
        "n_pedestrians": int(kinds.get("PEDESTRIAN", 0)),
        "n_cyclists": int(kinds.get("CYCLIST", 0)),
        "ego_max_speed": float(speed.max()),
        "ego_end_speed": float(speed[-1]),
        "ego_min_speed": float(speed.min()),
        "ego_turn_deg": float(np.degrees(heading[-1] - heading[0])),
        "min_vehicle_m": float(nearest.get("VEHICLE", np.inf)),
        "min_pedestrian_m": float(nearest.get("PEDESTRIAN", np.inf)),
        "min_cyclist_m": float(nearest.get("CYCLIST", np.inf)),
        "description": describe(tracks, events),
    }


def describe(tracks: pd.DataFrame, events: pd.DataFrame) -> str:
    """Tell the events in order, in plain words, for the text searches."""
    kind = tracks.drop_duplicates("agent_id").set_index("agent_id")["agent_type"].str.lower()
    words = {
        "TURNS_LEFT": "the ego turns left",
        "TURNS_RIGHT": "the ego turns right",
        "STOPS": "the ego slows down and stops",
        "NEAR_MISS": "a {} comes dangerously close to the ego",
        "CUTS_IN": "a {} cuts in from the next lane in front of the ego",
        "ONCOMING_AT_TURN": "an oncoming {} drives past while the ego turns",
        "CROSSES": "a {} crosses the road in front of the ego",
        "LEADS": "the ego follows a {}",
        "BRAKES": "the {} ahead brakes",
    }
    told = [words[e.rel_type].format(kind.get(e.src_id, "")) for e in events.sort_values("valid_from_ms").itertuples()]
    return ". ".join(dict.fromkeys(told)) or "the ego drives with nothing notable happening"
