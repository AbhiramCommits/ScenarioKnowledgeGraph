"""The benchmark queries: a sentence, a graph pattern and a SQL filter for each."""

from dataclasses import dataclass

from skg.retrieval.patterns import Step


@dataclass(frozen=True)
class Query:
    """One question asked of every search method."""

    text: str
    pattern: list[Step]
    sql: str


QUERIES = {
    "cut_in": Query(
        "a car moves into the ego's lane from the side, right in front of it",
        [Step("CUTS_IN")],
        "ego_max_speed > 2 AND ABS(ego_turn_deg) < 20 ORDER BY min_vehicle_m",
    ),
    "lead_brakes": Query(
        "the car the ego is following slows down hard",
        [Step("BRAKES")],
        "ego_max_speed > 3 AND ABS(ego_turn_deg) < 20 ORDER BY ego_min_speed - ego_max_speed",
    ),
    "pedestrian_crosses": Query(
        "a person walks across the road ahead of the ego",
        [Step("CROSSES", "PEDESTRIAN")],
        "min_pedestrian_m < 40 ORDER BY min_pedestrian_m",
    ),
    "cyclist_crosses": Query(
        "someone on a bike rides across the road ahead of the ego",
        [Step("CROSSES", "CYCLIST")],
        "min_cyclist_m < 40 ORDER BY min_cyclist_m",
    ),
    "left_turn_oncoming": Query(
        "the ego turns left while traffic comes the other way",
        [Step("ONCOMING_AT_TURN")],
        "ego_turn_deg > 55 ORDER BY min_vehicle_m",
    ),
    "right_turn_pedestrian": Query(
        "the ego turns right and a person walks across in front of it",
        [Step("TURNS_RIGHT"), Step("CROSSES", "PEDESTRIAN")],
        "ego_turn_deg < -55 AND min_pedestrian_m < 40 ORDER BY min_pedestrian_m",
    ),
    "stops_for_pedestrian": Query(
        "the ego stops to let a person walk across",
        [Step("STOPS"), Step("CROSSES", "PEDESTRIAN", during=0)],
        "ego_max_speed > 3 AND ego_min_speed < 0.5 AND min_pedestrian_m < 40 ORDER BY min_pedestrian_m",
    ),
    "cut_in_then_brakes": Query(
        "a car moves in front of the ego from the side and then slows down hard",
        [Step("CUTS_IN"), Step("BRAKES", same_agent_as=0)],
        "ego_max_speed - ego_min_speed > 3 AND ABS(ego_turn_deg) < 20 ORDER BY min_vehicle_m",
    ),
}
