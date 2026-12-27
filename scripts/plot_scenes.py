#!/usr/bin/env python
"""Draw scenes from above, one row of moments each, for judging search results.

Usage: python scripts/plot_scenes.py OUT.png SCENARIO_ID [SCENARIO_ID:AGENT_ID:FROM_MS:TO_MS ...]

The ego is red and drives up the picture, vehicles are blue, people orange and
cyclists green. Numbers are speeds in m/s. A named agent is
drawn in magenta, over the given time only.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from skg.logs.av2 import fetch, to_tracks

COLOURS = {"VEHICLE": "tab:blue", "PEDESTRIAN": "tab:orange", "CYCLIST": "tab:green"}
MOMENTS = 6
SIZES = {"VEHICLE": (4.5, 2.0), "PEDESTRIAN": (0.9, 0.9), "CYCLIST": (1.8, 0.8), "EGO": (4.9, 2.0)}


def draw(target: str, label: str, axes: np.ndarray, ahead: int) -> None:
    scenario_id, marked, first, last = target.split(":") if ":" in target else (target, "", "500", "10400")
    raw, lane_map = fetch(scenario_id)
    tracks = to_tracks(raw, lane_map)
    ego = tracks[tracks["is_ego"]].set_index("timestamp_ms")
    turn = np.pi / 2 - ego["heading"].iloc[0]
    spin = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    for ax, when in zip(axes, np.linspace(int(first), int(last), len(axes)).round(-2).astype(int), strict=True):
        centre = ego.loc[when, ["x", "y"]].to_numpy(dtype=float)
        for lane in lane_map["lane_segments"].values():
            for side in ("left_lane_boundary", "right_lane_boundary"):
                line = (np.array([[p["x"], p["y"]] for p in lane[side]]) - centre) @ spin.T
                ax.plot(*line.T, color="0.8", lw=0.7, zorder=0)
        for crossing in lane_map["pedestrian_crossings"].values():
            for edge in ("edge1", "edge2"):
                line = (np.array([[p["x"], p["y"]] for p in crossing[edge]]) - centre) @ spin.T
                ax.plot(*line.T, color="plum", lw=1, zorder=0)
        path = (ego[["x", "y"]].to_numpy() - centre) @ spin.T
        ax.plot(*path.T, color="red", lw=0.8, ls=":")
        for row in tracks[tracks["timestamp_ms"] == when].itertuples():
            x, y = spin @ (np.array([row.x, row.y]) - centre)
            if abs(x) > ahead * 0.7 + 14 or not -26 < y < ahead + 14:
                continue
            colour = "red" if row.is_ego else COLOURS[row.agent_type]
            if row.agent_id == marked:
                colour = "magenta"
            length, width = SIZES[row.agent_type]
            angle = row.heading + turn
            box = plt.Rectangle(
                (-length / 2, -width / 2),
                length,
                width,
                color=colour,
                transform=matplotlib.transforms.Affine2D().rotate(angle).translate(x, y) + ax.transData,
            )
            ax.add_patch(box)
            if row.agent_type == "VEHICLE" and not row.is_ego and abs(x) < 9 and 0 < y < ahead - 1:
                ax.text(x + 1.5, y, f"{np.hypot(row.velocity_x, row.velocity_y):.0f}", fontsize=7, va="center")
            if row.agent_type != "VEHICLE" and not row.is_ego:
                ax.add_patch(plt.Circle((x, y), 1.4, fill=False, color=colour, lw=0.8))
        speed = np.hypot(*ego.loc[when, ["velocity_x", "velocity_y"]])
        ax.set_title(f"{label} {when / 1000:.1f}s {speed:.1f} m/s", fontsize=7, pad=2)
        ax.set(xlim=(-ahead / 2 - 6, ahead / 2 + 6), ylim=(-12, ahead), aspect="equal", xticks=[], yticks=[])


if __name__ == "__main__":
    targets = sys.argv[2:]
    ahead = 28  # metres shown in front of the ego
    if targets[0].startswith("--ahead="):
        ahead = int(targets.pop(0).split("=")[1])
    fig, grid = plt.subplots(len(targets), MOMENTS, figsize=(2 * MOMENTS, 2.1 * len(targets)), squeeze=False)
    for number, (name, row_axes) in enumerate(zip(targets, grid, strict=True), start=1):
        draw(name, f"#{number}", row_axes, ahead)
    fig.tight_layout(pad=0.3)
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sys.argv[1], dpi=100)
