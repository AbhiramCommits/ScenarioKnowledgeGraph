#!/usr/bin/env python
"""Score results/av2/runs.json with the judgements in results/av2/judgements.csv."""

import json
from pathlib import Path

import pandas as pd

from skg.bench.evaluate import compute_metrics

OUT = Path("results/av2")


def main() -> None:
    data = json.loads((OUT / "runs.json").read_text())
    judged = pd.read_csv(OUT / "judgements.csv")
    relevant = {q: set(rows[rows["relevant"] == 1]["scenario_id"]) for q, rows in judged.groupby("query")}
    seen = {q: set(rows["scenario_id"]) for q, rows in judged.groupby("query")}

    per_query: dict = {}
    for query, methods in data["runs"].items():
        for method, found in methods.items():
            missing = set(found) - seen[query]
            if missing:
                raise SystemExit(f"{query}/{method}: {len(missing)} results were never judged")
            per_query.setdefault(method, {})[query] = compute_metrics(found, relevant[query])

    overall = {
        method: {
            name: round(sum(m[name] for m in scores.values()) / len(scores), 3)
            for name in ("P@5", "P@10", "MRR", "nDCG@10")
        }
        for method, scores in per_query.items()
    }
    scenes = set(data["random_scenes"])
    chance = {q: round(len(relevant[q] & scenes) / len(scenes), 3) for q in data["runs"]}
    events = pd.read_csv(OUT / "event_checks.csv")
    checks = {t: f"{int(rows['correct'].sum())}/{len(rows)}" for t, rows in events.groupby("rel_type")}
    metrics = {
        "overall": overall,
        "precision_at_10_by_query": {
            q: {m: per_query[m][q]["P@10"] for m in per_query} | {"random": chance[q]} for q in data["runs"]
        },
        "scenes_judged": int(judged["scenario_id"].nunique()),
        "judgements": len(judged),
        "events_correct": checks,
        "events_correct_total": f"{int(events['correct'].sum())}/{len(events)}",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
