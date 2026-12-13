import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from src.agent.dqn_agent import DQNAgent, DQNConfig
from src.agent.replay_buffer import Transition
from src.environment import ExamSchedulingEnv
from src.training.rollout import run_episode
from src.training.scheduling import DATA_ROOT, greedy_action, load_scenarios

PROJECT_ROOT = DATA_ROOT.parent
TRAIN_SET = ("base", "L1_MILD_R1", "L2_MEDIUM_R1", "L3_HARD_R1")
VALIDATION_SET = ("L1_MILD_R2", "L2_MEDIUM_R2", "L3_HARD_R2")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CPU DQN on the team's scheduling environment.")
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--target-sync", type=int, default=100, help="Copy the online weights after this many updates.")
    parser.add_argument("--validate-every", type=int, default=6)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/best_dqn_model.zip")
    parser.add_argument("--history", type=Path, default=PROJECT_ROOT / "results/training_curves.csv")
    args = parser.parse_args()
    if min(args.episodes, args.target_sync, args.validate_every) < 1:
        parser.error("Episode count, validation interval, and target interval must be positive.")

    torch.set_num_threads(1)
    env = ExamSchedulingEnv(args.data_root / "raw")
    scenarios = load_scenarios(args.data_root)
    base_availability = env.availability.copy()
    agent = DQNAgent(
        env.observation_space.shape[0], tuple(int(size) for size in env.action_space.nvec),
        DQNConfig(target_sync=args.target_sync), args.seed,
    )
    warmup_rng = np.random.default_rng(args.seed + 10_000)
    steps = 0
    best = None

    def train_on(transition: Transition) -> float | None:
        nonlocal steps
        steps += 1
        agent.replay.add(transition)
        if steps >= 256 and steps % 4 == 0:
            return agent.learn()
        return None

    args.history.parent.mkdir(parents=True, exist_ok=True)
    with args.history.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for episode in range(1, args.episodes + 1):
            scenario = scenarios[TRAIN_SET[(episode - 1) % len(TRAIN_SET)]]
            epsilon = max(0.05, 1.0 - 0.95 * (episode - 1) / max(1, 0.8 * args.episodes))

            def choose(observation: np.ndarray, actions: np.ndarray) -> np.ndarray:
                # Mix feasible greedy demonstrations into early exploration only.
                if steps < 1_000 and warmup_rng.random() < 0.7:
                    return greedy_action(env, actions)
                return agent.choose_action(observation, actions, epsilon)

            actual = run_episode(env, base_availability, scenario, args.seed + episode, choose, train_on)
            row = {"episode": episode, "scenario": scenario.name, "epsilon": round(epsilon, 6),
                   "updates": agent.updates, **actual,
                   "validation_success_rate": None, "validation_completion_rate": None,
                   "validation_seating_rate": None, "validation_return": None, "checkpoint_selected": False}
            if episode % args.validate_every == 0 or episode == args.episodes:
                validation = [
                    run_episode(env, base_availability, scenarios[name], args.seed, agent.choose_action)
                    for name in VALIDATION_SET
                ]
                key = (
                    sum(item["outcome"] == "success" for item in validation),
                    float(np.mean([item["completion_rate"] for item in validation])),
                    float(np.mean([item["seating_rate"] for item in validation])),
                    float(np.mean([item["episode_return"] for item in validation])),
                )
                row.update(validation_success_rate=round(key[0] / len(validation), 6),
                           validation_completion_rate=round(key[1], 6),
                           validation_seating_rate=round(key[2], 6), validation_return=round(key[3], 6))
                if best is None or key > best:
                    agent.save(args.model)
                    row["checkpoint_selected"] = True
                    best = key
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            print(f"Episode {episode:02d}/{args.episodes}: {scenario.name} {actual['outcome']}, "
                  f"return={actual['episode_return']:.1f}, completion={actual['completion_rate']:.1%}, "
                  f"updates={agent.updates}, validation={row['validation_success_rate']}", flush=True)


if __name__ == "__main__":
    main()
