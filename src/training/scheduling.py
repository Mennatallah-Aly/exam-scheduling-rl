import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.environment import ExamSchedulingEnv
from src.environment.action_handler import ADVANCE, ASSIGN_INVIGILATOR, REMAINDER_QUANTITY_INDEX, SEAT

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


@dataclass(frozen=True)
class Scenario:
    name: str
    unavailable: tuple[tuple[str, str], ...] = ()
    short_staffed_original_layout: bool = False
    disruption: tuple[str, str, str] | None = None


def load_scenarios(data_root: Path) -> dict[str, Scenario]:
    result = {"base": Scenario("base")}
    availability = rows(data_root / "test_cases" / "ta_availability_scenarios.csv")
    for row in rows(data_root / "metadata" / "ta_scenario_summary.csv"):
        name = row["scenario_id"]
        unavailable = tuple(
            (record["ts_id"], record["person_id"])
            for record in availability
            if record["scenario_id"] == name and record["available"] == "0"
        )
        result[name] = Scenario(name, unavailable, row["necessarily_infeasible"].lower() == "true")
    for row in rows(data_root / "test_cases" / "disruption_scenarios.csv"):
        name = row["scenario_id"]
        result[name] = Scenario(name, disruption=(row["ts_id"], row["person_id"], row["hall_id"]))
    return result


def reset_scenario(
    env: ExamSchedulingEnv, base_availability: np.ndarray, scenario: Scenario, seed: int,
) -> tuple[np.ndarray, dict]:
    env.availability[:] = True if scenario.unavailable else base_availability
    slot_index = {slot: i for i, slot in enumerate(env.active_slots)}
    person_index = {person: i for i, person in enumerate(env.person_ids)}
    # Synthetic availability scenarios list all absent cells for that scenario.
    for slot, person in scenario.unavailable:
        if slot in slot_index and person in person_index:
            env.availability[slot_index[slot], person_index[person]] = False
    return env.reset(seed=seed)


def candidate_actions(env: ExamSchedulingEnv) -> np.ndarray:
    """Keep legal joint actions, seating the maximum feasible number per placement."""
    masks = env.action_masks()
    seating = np.argwhere(masks["seating"][:, :, REMAINDER_QUANTITY_INDEX])
    staffing = np.argwhere(masks["invigilation"])
    if len(seating):
        actions = np.zeros((len(seating), 5), dtype=np.int16)
        actions[:, 0] = SEAT
        actions[:, 1:3] = seating
        actions[:, 4] = REMAINDER_QUANTITY_INDEX
        return actions
    if len(staffing):
        actions = np.zeros((len(staffing), 5), dtype=np.int16)
        actions[:, 0] = ASSIGN_INVIGILATOR
        actions[:, 1:4] = staffing
        return actions
    if masks["advance"][0]:
        return np.array([[ADVANCE, 0, 0, 0, 0]], dtype=np.int16)
    return np.empty((0, 5), dtype=np.int16)


def greedy_action(env: ExamSchedulingEnv, actions: np.ndarray) -> np.ndarray:
    """Reference policy: seat the biggest group, prefer a whole fit, balance staffing."""
    if actions[0, 0] == SEAT:
        groups, halls = actions[:, 1], actions[:, 2]
        remaining = env.remaining_students[groups]
        capacity = env.hall_capacities[halls] - env.hall_occupancy[halls]
        # Largest group first. For it, take the smallest hall that fits it whole;
        # if none fits, take the largest available hall.
        capacity_rank = np.where(capacity >= remaining, capacity, 10_000 - capacity)
        best = np.lexsort((halls, capacity_rank, groups, -remaining))[0]
        return actions[best]
    if actions[0, 0] == ASSIGN_INVIGILATOR:
        return actions[np.argmin(env.workloads[actions[:, 3]])]
    return actions[0]
