from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .action_handler import ADVANCE, ASSIGN_INVIGILATOR, QUANTITIES, REMAINDER_QUANTITY_INDEX, SEAT, DecodedAction, decode_action
from .observation import ObservationBuilder
from .reward import COMPLETION_REWARD, INVALID_ACTION_PENALTY, invigilation_reward, required_invigilators, seating_reward


class ExamSchedulingEnv(gym.Env[np.ndarray, np.ndarray]):
    """Schedules one fixed timetable using the MDP documented by Person 1.

    Actions are ``[kind, group_index, hall_index, person_index, quantity_index]``:
    ``kind=0`` seats students, ``kind=1`` assigns an invigilator, and
    ``kind=2`` requests a slot advance.  The latter succeeds only once every
    group in the current slot is fully seated and staffed.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, data_dir: str | Path | None = None, max_steps: int | None = None) -> None:
        super().__init__()
        project_root = Path(__file__).resolve().parents[2]
        self.data_dir = Path(data_dir) if data_dir else project_root / "data" / "raw"
        self._load_data()
        self.max_steps = max_steps or max(1_000, self.group_count * self.hall_count * 4)
        self.action_space = spaces.MultiDiscrete([3, self.group_count, self.hall_count, self.person_count, len(QUANTITIES) + 1])
        self.observations = ObservationBuilder(self)
        self.observation_space = self.observations.space
        self.reset()

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, str]]:
        with path.open(newline="", encoding="utf-8-sig") as source:
            return list(csv.DictReader(source))

    def _load_data(self) -> None:
        exams = self._read_csv(self.data_dir / "exams.csv")
        registrations = self._read_csv(self.data_dir / "registrations.csv")
        halls = self._read_csv(self.data_dir / "halls.csv")
        people = self._read_csv(self.data_dir / "invigilators.csv")
        availability = self._read_csv(self.data_dir / "ta_availability.csv")

        registration_counts: dict[str, int] = defaultdict(int)
        for row in registrations:
            registration_counts[row["course_code"]] += 1
        groups: dict[tuple[str, str], dict[str, Any]] = {}
        for row in exams:
            key = (row["course_code"], row["ts_id"])
            is_ger = row["is_ger"].strip().lower() == "true"
            if key not in groups:
                groups[key] = {"course_code": key[0], "ts_id": key[1], "is_ger": is_ger,
                               "students": 0 if is_ger else registration_counts[key[0]],
                               "ger_required": int(float(row["required_invigilators"] or 0)) if is_ger else 0}
        self.groups = sorted(groups.values(), key=lambda item: (item["ts_id"], item["course_code"]))
        self.group_count = len(self.groups)
        self.group_slots = [group["ts_id"] for group in self.groups]
        self.group_students = np.asarray([group["students"] for group in self.groups], dtype=np.int32)
        self.group_is_ger = np.asarray([group["is_ger"] for group in self.groups], dtype=bool)
        self.group_ger_required = np.asarray([group["ger_required"] for group in self.groups], dtype=np.int32)
        self.active_slots = sorted(set(self.group_slots))

        self.hall_ids = [row["hall_id"] for row in halls]
        self.hall_count = len(halls)
        self.hall_capacities = np.asarray([int(float(row["capacity_assumed"])) for row in halls], dtype=np.int32)
        self.person_ids = [row["person_id"] for row in people]
        self.person_count = len(people)
        availability_map = {(row["person_id"], row["ts_id"]): row["available"] == "1" for row in availability}
        self.availability = np.asarray([[availability_map.get((person, slot), True) for person in self.person_ids] for slot in self.active_slots], dtype=bool)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.slot_position = 0
        self.remaining_students = self.group_students.copy()
        self.group_complete = np.zeros(self.group_count, dtype=bool)
        self.hall_occupancy = np.zeros(self.hall_count, dtype=np.int32)
        self.hall_group = np.full(self.hall_count, -1, dtype=np.int32)
        self.hall_available = np.ones(self.hall_count, dtype=bool)
        self.placement_students = np.zeros((self.group_count, self.hall_count), dtype=np.int32)
        self.placement_invigilators = np.zeros((self.group_count, self.hall_count), dtype=np.int32)
        self.ger_assignments = np.zeros(self.group_count, dtype=np.int32)
        self.busy_people = np.zeros(self.person_count, dtype=bool)
        # Current-slot assignments map person index to (group, hall, reward).
        # A hall of None identifies a GER assignment.
        self.assignments = {}
        self.available_people = self.availability[0].copy()
        self.workloads = np.zeros(self.person_count, dtype=np.int32)
        self.max_workload = 1
        self.step_count = 0
        self.terminated = False
        self.outcome = "in_progress"
        return self._observation(), self._info()

    @property
    def phase(self) -> str:
        return "seating" if any(self.remaining_students[g] > 0 for g in self._current_groups()) else "invigilation"

    def _current_groups(self) -> np.ndarray:
        if self.slot_position >= len(self.active_slots):
            return np.asarray([], dtype=np.int32)
        return np.flatnonzero(np.asarray(self.group_slots) == self.active_slots[self.slot_position])

    def _placement_required(self, group: int, hall: int) -> int:
        return required_invigilators(int(self.placement_students[group, hall]))

    def _group_invigilators(self, group: int) -> int:
        return int(self.placement_invigilators[group].sum()) + int(self.ger_assignments[group])

    def _group_staffed(self, group: int) -> bool:
        if self.group_is_ger[group]:
            return self.ger_assignments[group] >= self.group_ger_required[group]
        if self.remaining_students[group] != 0:
            return False
        return all(self.placement_invigilators[group, hall] >= self._placement_required(group, hall)
                   for hall in np.flatnonzero(self.placement_students[group] > 0))

    def _slot_complete(self) -> bool:
        return bool(all(self._group_staffed(group) for group in self._current_groups()))

    def valid_seating_quantities(self, group: int, hall: int) -> tuple[int, ...]:
        limit = min(int(self.remaining_students[group]), int(self.hall_capacities[hall] - self.hall_occupancy[hall]))
        if limit <= 0:
            return ()
        return tuple(sorted(set(value for value in (*QUANTITIES, limit) if value <= limit)))

    def _validate(self, action: DecodedAction) -> str | None:
        if self.terminated or self.slot_position >= len(self.active_slots):
            return "episode has finished"
        if action.kind not in (SEAT, ASSIGN_INVIGILATOR, ADVANCE):
            return "unknown action kind"
        if action.kind == ADVANCE:
            return None if self._slot_complete() else "current slot is incomplete"
        if not 0 <= action.group_index < self.group_count or not 0 <= action.hall_index < self.hall_count:
            return "group or hall index is outside the action space"
        if action.group_index not in self._current_groups():
            return "group is not in the current time slot"
        group, hall = action.group_index, action.hall_index
        if action.kind == SEAT:
            if self.phase != "seating": return "seating phase is complete"
            if self.group_is_ger[group]: return "GER sessions do not have students"
            if not self.hall_available[hall]: return "hall is unavailable"
            if self.hall_group[hall] not in (-1, group): return "hall already hosts another group"
            if action.quantity not in self.valid_seating_quantities(group, hall): return "quantity exceeds remaining students or capacity"
            return None
        if self.phase != "invigilation": return "finish seating all groups first"
        if not 0 <= action.person_index < self.person_count: return "unknown invigilator"
        if not self.available_people[action.person_index] or self.busy_people[action.person_index]: return "invigilator is unavailable or double booked"
        if self.group_is_ger[group]:
            return None if self.ger_assignments[group] < self.group_ger_required[group] else "GER requirement is already met"
        if self.placement_students[group, hall] <= 0: return "placement has no students"
        if self.placement_invigilators[group, hall] >= self._placement_required(group, hall): return "placement is fully staffed"
        return None

    def action_masks(self) -> dict[str, np.ndarray]:
        """Return joint masks: seating[group,hall,quantity] and staffing[group,hall,person].

        GER staffing uses hall index 0. These joint masks preserve dependencies
        between action fields; independent MultiDiscrete masks cannot do that.
        """
        seating = np.zeros((self.group_count, self.hall_count, len(QUANTITIES) + 1), dtype=bool)
        staffing = np.zeros((self.group_count, self.hall_count, self.person_count), dtype=bool)
        advance = np.zeros(1, dtype=bool)
        if self.terminated:
            return {"seating": seating, "invigilation": staffing, "advance": advance}

        groups = self._current_groups()
        if self.phase == "seating":
            groups = groups[~self.group_is_ger[groups]]
            free_seats = self.hall_capacities - self.hall_occupancy
            limits = np.minimum(self.remaining_students[groups, None], free_seats)
            eligible = (
                (limits > 0)
                & self.hall_available
                & ((self.hall_group == -1) | (self.hall_group == groups[:, None]))
            )
            seating[groups, :, :REMAINDER_QUANTITY_INDEX] = (
                eligible[:, :, None] & (np.asarray(QUANTITIES) <= limits[:, :, None])
            )
            seating[groups, :, REMAINDER_QUANTITY_INDEX] = eligible
        else:
            students = self.placement_students[groups]
            required = (students + 29) // 30
            needs_staff = self.placement_invigilators[groups] < required
            ger = self.group_is_ger[groups]
            needs_staff[ger, :] = False
            ger_groups = groups[ger]
            needs_staff[ger, 0] = self.ger_assignments[ger_groups] < self.group_ger_required[ger_groups]
            staffing[groups] = needs_staff[:, :, None] & (self.available_people & ~self.busy_people)

        advance[0] = self._slot_complete()
        return {"seating": seating, "invigilation": staffing, "advance": advance}

    def _has_valid_action(self) -> bool:
        masks = self.action_masks()
        return any(mask.any() for mask in masks.values())

    def apply_disruption(self, *, hall_id: str | None = None, person_id: str | None = None) -> float:
        """Make one current-slot hall or invigilator unavailable and return reward reversal.

        A hall closure returns its students to the waiting group and cancels its
        staff. A person disruption cancels their current assignment if any.
        Call this between steps and add the returned adjustment to episode reward.
        Disruptions apply to the current slot and reset when the next slot starts.
        """
        if self.terminated:
            raise ValueError("Cannot disrupt a finished episode; reset first.")
        if (hall_id is None) == (person_id is None):
            raise ValueError("Provide exactly one of hall_id or person_id.")
        reward_adjustment = 0.0
        if hall_id is not None:
            hall = self.hall_ids.index(hall_id)
            self.hall_available[hall] = False
            group = int(self.hall_group[hall])
            if group >= 0:
                students = int(self.placement_students[group, hall])
                self.remaining_students[group] += students
                self.placement_students[group, hall] = 0
                self.hall_occupancy[hall] = 0
                self.hall_group[hall] = -1
                reward_adjustment -= seating_reward(students)
                for person, assignment in list(self.assignments.items()):
                    if assignment[0] == group and assignment[1] == hall:
                        reward_adjustment += self._cancel_assignment(person)
        else:
            person = self.person_ids.index(person_id)
            self.available_people[person] = False
            if person in self.assignments:
                reward_adjustment += self._cancel_assignment(person)
        return reward_adjustment

    def _cancel_assignment(self, person: int) -> float:
        group, hall, reward = self.assignments.pop(person)
        if hall is None:
            self.ger_assignments[group] -= 1
        else:
            self.placement_invigilators[group, hall] -= 1
        self.busy_people[person] = False
        self.workloads[person] -= 1
        self.max_workload = max(1, int(self.workloads.max()))
        return -reward

    def step(self, action: Iterable[int]):
        if self.terminated:
            raise RuntimeError("Episode has finished; call reset().")
        if not self._has_valid_action():
            self.terminated = True
            self.outcome = "infeasible"
            return self._observation(), 0.0, True, False, self._info()
        try:
            decoded = decode_action(list(action))
            if decoded.kind == SEAT and decoded.quantity == -1 and 0 <= decoded.group_index < self.group_count and 0 <= decoded.hall_index < self.hall_count:
                quantities = self.valid_seating_quantities(decoded.group_index, decoded.hall_index)
                decoded = DecodedAction(decoded.kind, decoded.group_index, decoded.hall_index, decoded.person_index, quantities[-1] if quantities else -1)
            error = self._validate(decoded)
        except (ValueError, TypeError, IndexError) as exc:
            decoded, error = None, str(exc)
        self.step_count += 1
        if error:
            truncated = self.step_count >= self.max_steps
            return self._observation(), INVALID_ACTION_PENALTY, False, truncated, {**self._info(), "invalid_action": error}
        assert decoded is not None
        reward = 0.0
        if decoded.kind == SEAT:
            group, hall = decoded.group_index, decoded.hall_index
            self.remaining_students[group] -= decoded.quantity
            self.placement_students[group, hall] += decoded.quantity
            self.hall_occupancy[hall] += decoded.quantity
            self.hall_group[hall] = group
            reward = seating_reward(decoded.quantity)
        elif decoded.kind == ASSIGN_INVIGILATOR:
            group, hall, person = decoded.group_index, decoded.hall_index, decoded.person_index
            assigned_before = self._group_invigilators(group)
            if self.group_is_ger[group]: self.ger_assignments[group] += 1
            else: self.placement_invigilators[group, hall] += 1
            self.busy_people[person] = True
            self.workloads[person] += 1
            self.max_workload = max(self.max_workload, int(self.workloads[person]))
            requirement = self.group_ger_required[group] if self.group_is_ger[group] else required_invigilators(int(self.group_students[group]))
            reward = invigilation_reward(assigned_before, requirement, is_ger=bool(self.group_is_ger[group]))
            self.assignments[person] = (group, None if self.group_is_ger[group] else hall, reward)
        else:
            self._advance_slot()

        if self._slot_complete() and decoded.kind != ADVANCE:
            self._advance_slot()
        self.terminated = self.slot_position >= len(self.active_slots)
        if self.terminated:
            self.outcome = "success"
            reward += COMPLETION_REWARD
        elif not self._has_valid_action():
            self.terminated = True
            self.outcome = "infeasible"
        truncated = self.step_count >= self.max_steps and not self.terminated
        return self._observation(), reward, self.terminated, truncated, self._info()

    def _advance_slot(self) -> None:
        self.slot_position += 1
        self.hall_occupancy.fill(0)
        self.hall_group.fill(-1)
        self.hall_available.fill(True)
        self.busy_people.fill(False)
        self.assignments.clear()
        if self.slot_position < len(self.active_slots): self.available_people = self.availability[self.slot_position].copy()

    def _observation(self) -> np.ndarray:
        self.group_complete = np.asarray([self._group_staffed(group) for group in range(self.group_count)], dtype=bool)
        return self.observations.build()

    def _info(self) -> dict[str, Any]:
        return {"time_slot": self.active_slots[self.slot_position] if self.slot_position < len(self.active_slots) else None,
                "phase": self.phase, "outcome": self.outcome,
                "completed_groups": int(sum(self._group_staffed(group) for group in range(self.group_count)))}

    def render(self) -> None:
        print(self._info())
