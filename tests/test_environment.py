from pathlib import Path

import numpy as np

from src.environment.action_handler import ASSIGN_INVIGILATOR, QUANTITIES, REMAINDER_QUANTITY_INDEX, SEAT
from src.environment.exam_env import ExamSchedulingEnv


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_reset_returns_observation_in_declared_space():
    env = ExamSchedulingEnv(DATA_DIR)
    observation, info = env.reset(seed=7)
    assert env.observation_space.contains(observation)
    assert info["time_slot"] is not None


def test_invalid_action_is_penalized_without_state_change():
    env = ExamSchedulingEnv(DATA_DIR)
    before, _ = env.reset()
    observation, reward, terminated, truncated, info = env.step([SEAT, env.group_count - 1, 0, 0, 0])
    assert reward == -1.0
    assert not terminated and not truncated
    assert "invalid_action" in info
    np.testing.assert_array_equal(before, observation)


def test_valid_seating_updates_placement_and_reward():
    env = ExamSchedulingEnv(DATA_DIR)
    env.reset()
    group = int(env._current_groups()[0])
    hall = 0
    quantity = env.valid_seating_quantities(group, hall)[0]
    action_quantity_index = QUANTITIES.index(quantity)
    _, reward, _, _, info = env.step([SEAT, group, hall, 0, action_quantity_index])
    assert reward == quantity / 30
    assert env.placement_students[group, hall] == quantity
    assert "invalid_action" not in info


def test_double_booking_is_rejected():
    env = ExamSchedulingEnv(DATA_DIR)
    env.reset()
    group = int(env._current_groups()[0])
    hall = 0
    seat_current_slot(env)
    available_person = int(np.flatnonzero(env.available_people)[0])
    env.step([ASSIGN_INVIGILATOR, group, hall, available_person, 0])
    _, reward, _, _, info = env.step([ASSIGN_INVIGILATOR, group, hall, available_person, 0])
    assert reward == -1.0
    assert "invalid_action" in info


def seat_current_slot(env):
    for group in env._current_groups():
        group = int(group)
        while env.remaining_students[group]:
            choices = np.flatnonzero(env.action_masks()["seating"][group, :, REMAINDER_QUANTITY_INDEX])
            assert len(choices)
            _, _, terminated, _, info = env.step([SEAT, group, int(choices[0]), 0, REMAINDER_QUANTITY_INDEX])
            assert not terminated, info


def test_seating_phase_and_joint_masks():
    env = ExamSchedulingEnv(DATA_DIR)
    env.reset()
    group = int(env._current_groups()[0])
    assert env.action_masks()["seating"][group, 0, REMAINDER_QUANTITY_INDEX]
    assert not env.action_masks()["invigilation"].any()
    _, reward, _, _, info = env.step([ASSIGN_INVIGILATOR, group, 0, 0, 0])
    assert reward == -1 and "finish seating" in info["invalid_action"]
    seat_current_slot(env)
    assert env.phase == "invigilation"
    assert not env.action_masks()["seating"].any()
    assert env.action_masks()["invigilation"].any()


def test_quantities_follow_specification():
    assert QUANTITIES == (1, 5, 10, *range(20, 301, 10))
    env = ExamSchedulingEnv(DATA_DIR)
    assert 14 in env.valid_seating_quantities(int(env._current_groups()[0]), 0)


def test_observation_distinguishes_staff_counts():
    env = ExamSchedulingEnv(DATA_DIR)
    env.reset()
    env.placement_invigilators[0, 0] = 1
    first = env._observation()
    env.placement_invigilators[0, 0] = 2
    second = env._observation()
    assert not np.array_equal(first, second)
    assert env.observation_space.contains(second)


def test_disruption_reverses_assignment_and_prevents_reward_farming():
    env = ExamSchedulingEnv(DATA_DIR)
    env.reset()
    seat_current_slot(env)
    group = int(env._current_groups()[0])
    hall = int(np.flatnonzero(env.placement_students[group])[0])
    person = int(np.flatnonzero(env.available_people)[0])
    _, reward, _, _, _ = env.step([ASSIGN_INVIGILATOR, group, hall, person, 0])
    assert env.apply_disruption(person_id=env.person_ids[person]) == -reward
    assert env.placement_invigilators[group, hall] == 0
    assert not env.available_people[person]
    assert not env.action_masks()["invigilation"][group, hall, person]
    replacement = int(np.flatnonzero(env.action_masks()["invigilation"][group, hall])[0])
    _, replacement_reward, _, _, _ = env.step([ASSIGN_INVIGILATOR, group, hall, replacement, 0])
    assert replacement_reward == reward
    assert env.placement_invigilators[group, hall] == 1


def test_hall_disruption_returns_students_and_reverses_rewards():
    env = ExamSchedulingEnv(DATA_DIR)
    env.reset()
    seat_current_slot(env)
    group = int(env._current_groups()[0])
    hall = int(np.flatnonzero(env.placement_students[group])[0])
    count = int(env.placement_students[group, hall])
    person = int(np.flatnonzero(env.available_people)[0])
    _, staff_reward, _, _, _ = env.step([ASSIGN_INVIGILATOR, group, hall, person, 0])
    adjustment = env.apply_disruption(hall_id=env.hall_ids[hall])
    assert adjustment == -count / 30 - staff_reward
    assert env.remaining_students[group] == count
    assert env.placement_invigilators[group, hall] == 0
    assert not env.hall_available[hall]
    assert not env.action_masks()["seating"][group, hall].any()


def test_infeasible_episode_is_distinct_from_success():
    env = ExamSchedulingEnv(DATA_DIR)
    env.reset()
    for hall in env.hall_ids:
        env.apply_disruption(hall_id=hall)
    assert not env.action_masks()["seating"].any()
    _, _, terminated, truncated, info = env.step([SEAT, 0, 0, 0, 0])
    assert terminated and not truncated
    assert info["outcome"] == "infeasible"


def test_staff_shortage_is_infeasible():
    env = ExamSchedulingEnv(DATA_DIR)
    env.reset()
    seat_current_slot(env)
    for person in env.person_ids:
        env.apply_disruption(person_id=person)
    _, _, terminated, truncated, info = env.step([ASSIGN_INVIGILATOR, 0, 0, 0, 0])
    assert terminated and not truncated
    assert info["outcome"] == "infeasible"
