from collections.abc import Callable

import numpy as np

from src.agent.replay_buffer import Transition
from src.environment import ExamSchedulingEnv
from src.environment.action_handler import ASSIGN_INVIGILATOR
from src.training.metrics import schedule_metrics
from src.training.scheduling import Scenario, candidate_actions, reset_scenario

ActionSelection = Callable[[np.ndarray, np.ndarray], np.ndarray]
OnTransition = Callable[[Transition], float | None]


def run_episode(
    env: ExamSchedulingEnv,
    base_availability: np.ndarray,
    scenario: Scenario,
    seed: int,
    choose_action: ActionSelection,
    train_on: OnTransition | None = None,
) -> dict:
    observation, info = reset_scenario(env, base_availability, scenario, seed)
    actions = candidate_actions(env)
    terminated = truncated = disruption_applied = False
    episode_return = 0.0
    steps = invalid_actions = staff_conflicts = 0
    losses = []
    current_staff: set[int] = set()

    while not (terminated or truncated):
        slot = info["time_slot"]
        if scenario.disruption and not disruption_applied and slot == scenario.disruption[0]:
            _, person, hall = scenario.disruption
            # Trigger the supplied disruption on entering its slot.
            episode_return += env.apply_disruption(person_id=person or None, hall_id=hall or None)
            disruption_applied = True
            observation = env.observations.build()
            actions = candidate_actions(env)

        # The environment reports infeasibility on step when its mask is empty.
        action = choose_action(observation, actions) if len(actions) else np.zeros(5, dtype=np.int16)
        following, reward, terminated, truncated, info = env.step(action)
        if "invalid_action" in info:
            invalid_actions += 1
        elif len(actions) and action[0] == ASSIGN_INVIGILATOR:
            person = int(action[3])
            staff_conflicts += person in current_staff
            current_staff.add(person)
        if slot != info["time_slot"]:
            current_staff.clear()

        following_actions = candidate_actions(env) if not terminated else np.empty((0, 5), dtype=np.int16)
        if train_on is not None:
            loss = train_on(Transition(observation, action, reward, following, following_actions, terminated))
            if loss is not None:
                losses.append(loss)
        observation, actions = following, following_actions
        episode_return += reward
        steps += 1

    return {
        "outcome": "truncated" if truncated else info["outcome"],
        "episode_return": round(episode_return, 6),
        "steps": steps,
        "invalid_actions": invalid_actions,
        "disruption_applied": disruption_applied,
        "mean_loss": round(float(np.mean(losses)), 6) if losses else None,
        **schedule_metrics(env, staff_conflicts),
    }
