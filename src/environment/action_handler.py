from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


SEAT = 0
ASSIGN_INVIGILATOR = 1
ADVANCE = 2
QUANTITIES = (1, 5, 10, *range(20, 301, 10))
REMAINDER_QUANTITY_INDEX = len(QUANTITIES)


@dataclass(frozen=True)
class DecodedAction:
    kind: int
    group_index: int
    hall_index: int
    person_index: int
    quantity: int


def decode_action(action: Sequence[int]) -> DecodedAction:
    """Decode ``[kind, group, hall, person, quantity_index]``.

    The quantity index selects a value from :data:`QUANTITIES`.  The final
    index, :data:`REMAINDER_QUANTITY_INDEX`, selects the exact feasible
    remainder, so each state can express the MDP's required ``L`` action.
    """
    if len(action) != 5:
        raise ValueError("An action must have five values: kind, group, hall, person, quantity.")
    kind, group, hall, person, quantity_index = (int(value) for value in action)
    if not 0 <= quantity_index <= REMAINDER_QUANTITY_INDEX:
        raise ValueError("quantity index is outside the fixed action encoding.")
    quantity = -1 if quantity_index == REMAINDER_QUANTITY_INDEX else QUANTITIES[quantity_index]
    return DecodedAction(kind, group, hall, person, quantity)
