from __future__ import annotations

import numpy as np
from gymnasium import spaces


class ObservationBuilder:

    def __init__(self, environment: "ExamSchedulingEnv") -> None:
        self.env = environment
        self.size = (2 + environment.group_count * 3 + environment.hall_count * 3
                     + environment.person_count * 3 + environment.group_count * environment.hall_count * 2)
        self.space = spaces.Box(low=0.0, high=1.0, shape=(self.size,), dtype=np.float32)

    def build(self) -> np.ndarray:
        env = self.env
        values: list[float] = [env.slot_position / max(1, len(env.active_slots))]
        values.append(float(env.phase == "invigilation"))
        values.extend(env.remaining_students / np.maximum(1, env.group_students))
        values.extend(env.group_complete.astype(np.float32))
        values.extend(env.ger_assignments / np.maximum(1, env.group_ger_required))
        values.extend(env.hall_occupancy / np.maximum(1, env.hall_capacities))
        values.extend((env.hall_group + 1) / max(1, env.group_count))
        values.extend(env.hall_available.astype(np.float32))
        values.extend(env.available_people.astype(np.float32))
        values.extend(env.busy_people.astype(np.float32))
        values.extend(env.workloads / max(1, env.max_workload))
        values.extend((env.placement_students / np.maximum(1, env.hall_capacities)[None, :]).ravel())
        # Divide by a fixed bound so different staffing counts stay distinguishable.
        values.extend((env.placement_invigilators / max(1, env.person_count)).ravel())
        return np.asarray(values, dtype=np.float32)
