"""Search the graph for scenarios that contain a sequence of events."""

from dataclasses import dataclass

from skg.graph.memstore import MemoryGraphStore


@dataclass(frozen=True)
class Step:
    """One event a scenario must contain."""

    rel_type: str
    agent_type: str | None = None
    # Must be the agent from this earlier step, and happen after it started.
    same_agent_as: int | None = None
    # Must overlap in time with this earlier step.
    during: int | None = None


def search_pattern(store: MemoryGraphStore, steps: list[Step], k: int = 10) -> list[tuple[str, float]]:
    """Scenario ids that match every step, strongest events first."""
    by_scenario: dict[str, list[list[tuple[str, dict]]]] = {}
    for step in steps:
        matches: dict[str, list[tuple[str, dict]]] = {}
        for src, _, props in store.edges(step.rel_type):
            if step.agent_type and (store.get_node_properties(src) or {}).get("agent_type") != step.agent_type:
                continue
            matches.setdefault(props["scenario_id"], []).append((src, props))
        if by_scenario or step is not steps[0]:
            by_scenario = {s: [*found, matches[s]] for s, found in by_scenario.items() if s in matches}
        else:
            by_scenario = {s: [found] for s, found in matches.items()}

    scored = []
    for scenario, options in by_scenario.items():
        best = _best(steps, options, [])
        if best is not None:
            scored.append((scenario, best))
    return sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:k]


def _best(steps: list[Step], options: list, chosen: list[tuple[str, dict]]) -> float | None:
    """Highest total score over the ways to fill the remaining steps."""
    if len(chosen) == len(steps):
        return float(sum(props["score"] for _, props in chosen))
    step, best = steps[len(chosen)], None
    for src, props in options[len(chosen)]:
        if step.same_agent_as is not None:
            earlier_src, earlier = chosen[step.same_agent_as]
            if src != earlier_src or props["valid_to_ms"] <= earlier["valid_to_ms"]:
                continue
        if step.during is not None:
            other = chosen[step.during][1]
            if props["valid_from_ms"] > other["valid_to_ms"] or props["valid_to_ms"] < other["valid_from_ms"]:
                continue
        score = _best(steps, options, [*chosen, (src, props)])
        if score is not None and (best is None or score > best):
            best = score
    return best
