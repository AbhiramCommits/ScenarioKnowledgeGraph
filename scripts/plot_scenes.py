#!/usr/bin/env python
"""Draw scenes from above, eight moments each, for judging search results by eye.

Usage: python scripts/plot_scenes.py OUT_DIR SCENARIO_ID [SCENARIO_ID:AGENT_ID ...]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from skg.logs.av2 import fetch, to_tracks

COLOURS = {"VEHICLE": "tab:blue", "PEDESTRIAN": "tab:orange", "CYCLIST": "tab:green"}
SIZES = {"VEHICLE": (4.5, 2.0), "PEDESTRIAN": (0.9, 0.9), "CYCLIST": (1.8, 0.8), "EGO": (4.9, 2.0)}


def draw(target: str, out: Path, moments: int = 8) -> None:
    scenario_id, _, marked = target.partition(":")
    raw, lane_map = fetch(scenario_id)
    tracks = to_tracks(raw, lane_map)
    ego = tracks[tracks["is_ego"]].set_index("timestamp_ms")
    turn = np.pi / 2 - ego["heading"].iloc[0]
    spin = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    fig, axes = plt.subplots(2, moments // 2, figsize=(13, 7))
    for ax, when in zip(axes.flat, np.linspace(0, 10900, moments).round(-2).astype(int), strict=True):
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
            if max(abs(x), abs(y - 8)) > 34:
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
            if row.agent_type != "VEHICLE" and not row.is_ego:
                ax.add_patch(plt.Circle((x, y), 1.4, fill=False, color=colour, lw=0.8))
        speed = np.hypot(*ego.loc[when, ["velocity_x", "velocity_y"]])
        ax.set_title(f"{when / 1000:.1f}s  ego {speed:.1f} m/s", fontsize=8)
        ax.set(xlim=(-24, 24), ylim=(-16, 36), aspect="equal", xticks=[], yticks=[])
    fig.suptitle(target, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{target.replace(':', '_')}.png", dpi=75)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:]:
        draw(name, folder)
