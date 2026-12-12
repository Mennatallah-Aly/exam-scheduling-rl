from random import Random

import numpy as np
import torch

from src.agent.dqn_agent import DQNAgent, DQNConfig
from src.agent.replay_buffer import ReplayBuffer, Transition
from src.environment import ExamSchedulingEnv
from src.environment.action_handler import SEAT, decode_action
from src.training.scheduling import candidate_actions


def test_vectorized_masks_match_environment_validation():
    env = ExamSchedulingEnv()
    rng = Random(4)
    env.reset(seed=7)
    phases = set()
    for _ in range(55):
        masks = env.action_masks()
        phases.add(env.phase)
        for group in env._current_groups():
            for hall in range(env.hall_count):
                regular = env.valid_seating_quantities(group, hall)
                for quantity in (0, 7, 32):
                    action = decode_action([SEAT, group, hall, 0, quantity])
                    if action.quantity == -1 and regular:
                        action = type(action)(SEAT, group, hall, 0, regular[-1])
                    assert bool(masks["seating"][group, hall, quantity]) == (env._validate(action) is None)
                for person in range(env.person_count):
                    action = decode_action([1, group, hall, person, 0])
                    accepted = env._validate(action) is None
                    if env.group_is_ger[group] and hall != 0:
                        accepted = False
                    assert bool(masks["invigilation"][group, hall, person]) == accepted
        actions = candidate_actions(env)
        assert len(actions)
        _, _, terminated, truncated, _ = env.step(actions[rng.randrange(len(actions))])
        assert not terminated and not truncated
    assert phases == {"seating", "invigilation"}


def test_dqn_ignores_terminal_and_padding_in_target():
    class FixedQ(torch.nn.Module):
        def forward(self, _observations, actions):
            return -actions[:, :, 1].float()

    agent = DQNAgent(2, (3, 8, 2, 2, 2), DQNConfig(hidden_size=8), 7)
    agent.target = FixedQ()
    state = np.zeros(2, dtype=np.float32)
    action = np.zeros(5, dtype=np.int16)
    a = np.array([[0, 2, 0, 0, 0], [0, 3, 0, 0, 0]], dtype=np.int16)
    b = np.array([[0, 4, 0, 0, 0]], dtype=np.int16)
    batch = [
        Transition(state, action, 1.0, state, a, False),
        Transition(state, action, 1.0, state, b, False),
        Transition(state, action, 1.0, state, a, True),
    ]
    torch.testing.assert_close(agent._next_values(batch), torch.tensor([-2.0, -4.0, 0.0]))


def test_replay_overwrites_old_transitions_and_agent_reloads(tmp_path):
    shape = (3, 2, 2, 2, 2)
    agent = DQNAgent(2, shape, DQNConfig(hidden_size=8, batch_size=2), 7)
    state = np.zeros(2, dtype=np.float32)
    actions = np.array([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=np.int16)
    replay = ReplayBuffer(capacity=2, seed=7)
    for reward in range(3):
        item = Transition(state, actions[0], float(reward), state, actions, False)
        replay.add(item)
        agent.replay.add(item)
    assert {item.reward for item in replay.sample(2)} == {1.0, 2.0}
    assert np.isfinite(agent.learn())
    path = tmp_path / "checkpoint.zip"
    agent.save(path)
    reloaded = DQNAgent.load(path, 2, shape)
    np.testing.assert_array_equal(reloaded.choose_action(state, actions), agent.choose_action(state, actions))
