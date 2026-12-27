import numpy as np
import pandas as pd

from skg.logs.av2 import EDGE_STEPS, to_tracks


def test_false_stop_in_the_last_frame_is_dropped():
    n = 110
    speed = np.full(n, 15.0)
    speed[-1] = 0.0
    raw = pd.DataFrame(
        {
            "scenario_id": "a",
            "track_id": "AV",
            "object_type": "vehicle",
            "timestep": np.arange(n),
            "position_x": 1.5 * np.arange(n),
            "position_y": 0.0,
            "heading": 0.0,
            "velocity_x": speed,
            "velocity_y": 0.0,
        }
    )
    other = raw.assign(track_id="7", timestep=raw["timestep"] + 20).iloc[:50]
    tracks = to_tracks(pd.concat([raw, other], ignore_index=True), {"lane_segments": {}})
    ego = tracks[tracks["is_ego"]]
    assert ego["velocity_x"].min() == 15.0
    assert ego["timestamp_ms"].tolist() == list(range(100 * EDGE_STEPS, 100 * (n - EDGE_STEPS), 100))
    assert len(tracks) - len(ego) == 50 - 2 * EDGE_STEPS
