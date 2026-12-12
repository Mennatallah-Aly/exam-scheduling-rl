from __future__ import annotations

import math


INVALID_ACTION_PENALTY = -1.0
COMPLETION_REWARD = 2.0


def seating_reward(student_count: int) -> float:
    return student_count / 30.0


def invigilation_reward(assigned_before: int, group_requirement: int, *, is_ger: bool) -> float:
    if is_ger:
        return 1.0
    return 1.0 if assigned_before < group_requirement else -0.5


def required_invigilators(student_count: int) -> int:
    return math.ceil(student_count / 30) if student_count else 0
