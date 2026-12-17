import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.agent.dqn_agent import DQNAgent
from src.environment import ExamSchedulingEnv
from src.training.metrics import conflict_report, student_exam_overlaps
from src.training.rollout import run_episode
from src.training.scheduling import DATA_ROOT, greedy_action, load_scenarios

PROJECT_ROOT = DATA_ROOT.parent
TEST_SET = ("L1_MILD_R3", "L2_MEDIUM_R3", "L3_HARD_R3", "L4_PEAK_STRESS_R3", "L5_DAY_ABSENCES_R3")
DISRUPTION_SET = ("SC01", "SC06", "SC11", "SC16")
REQUIRED_INPUTS = (
    "raw/exams.csv", "raw/registrations.csv", "raw/halls.csv", "raw/invigilators.csv",
    "raw/ta_availability.csv", "metadata/ta_scenario_summary.csv",
    "test_cases/ta_availability_scenarios.csv", "test_cases/disruption_scenarios.csv",
)


def summary_lines(results: list[dict]) -> list[str]:
    lines = []
    for policy in dict.fromkeys(row["policy"] for row in results):
        lines.append(policy)
        for suite in dict.fromkeys(row["suite"] for row in results):
            group = [row for row in results if row["policy"] == policy and row["suite"] == suite]
            successes = sum(row["outcome"] == "success" for row in group)
            completion = np.mean([row["completion_rate"] for row in group])
            returns = np.mean([row["episode_return"] for row in group])
            lines.append(f"  {suite}: {successes}/{len(group)} successes, "
                         f"mean group completion {completion:.1%}, mean return {returns:.2f}")
    return lines


def print_summary(results: list[dict]) -> None:
    print("\n".join(summary_lines(results)))


def choose_data_root(input_dir: Path | None, bundled: Path) -> Path:
    """Use a mounted dataset only when it has every file the environment reads."""
    if input_dir is None:
        return bundled
    missing = [name for name in REQUIRED_INPUTS if not (input_dir / name).is_file()]
    if not missing:
        print(f"Using the dataset mounted at {input_dir}", flush=True)
        return input_dir
    if input_dir.is_dir() and any(input_dir.iterdir()):
        print(f"{input_dir} does not have the expected layout (missing {missing[0]}); "
              f"using the dataset baked into the image.", flush=True)
    else:
        print(f"No dataset mounted at {input_dir}; using the dataset baked into the image.", flush=True)
    return bundled


def write_outputs(out_dir: Path, results: list[dict], lines: list[str]) -> None:
    """Write the run to a mounted output folder; skip quietly when there is none."""
    if not out_dir.is_dir() or not os.access(out_dir, os.W_OK):
        print(f"No writable {out_dir}; results were printed only.", flush=True)
        return
    try:
        with (out_dir / "dqn_evaluation.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as error:
        print(f"Could not write to {out_dir}: {error}; results were printed only.", flush=True)
        return
    print(f"Wrote {out_dir / 'summary.txt'} and {out_dir / 'dqn_evaluation.csv'}", flush=True)


def load_run(data_root: Path, model: Path) -> tuple[ExamSchedulingEnv, dict, DQNAgent]:
    env = ExamSchedulingEnv(data_root / "raw")
    scenarios = load_scenarios(data_root)
    missing = [name for name in TEST_SET + DISRUPTION_SET if name not in scenarios]
    if missing:
        raise KeyError(f"scenario {missing[0]} is not in the dataset")
    dimensions = (env.observation_space.shape[0], tuple(int(size) for size in env.action_space.nvec))
    return env, scenarios, DQNAgent.load(model, *dimensions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a saved DQN with reference scheduling policies on CPU.")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/best_dqn_model.zip")
    parser.add_argument("--ablation-model", type=Path)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, help="Write one CSV row per rollout.")
    parser.add_argument("--conflict-output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--demo", action="store_true", help="Evaluate the saved DQN once per scenario, without baselines.")
    parser.add_argument("--input-dir", type=Path, help="Use this dataset instead of --data-root when it has the full layout.")
    parser.add_argument("--out-dir", type=Path, help="Also write summary.txt and dqn_evaluation.csv here when writable.")
    args = parser.parse_args()

    torch.set_num_threads(1)
    bundled = args.data_root
    args.data_root = choose_data_root(args.input_dir, bundled)
    try:
        env, scenarios, agent = load_run(args.data_root, args.model)
    except (OSError, KeyError, ValueError) as error:
        if args.data_root == bundled:
            raise
        print(f"Could not use {args.data_root} ({error}); using the dataset baked into the image.", flush=True)
        args.data_root = bundled
        env, scenarios, agent = load_run(args.data_root, args.model)
    base_availability = env.availability.copy()
    dimensions = (env.observation_space.shape[0], tuple(int(size) for size in env.action_space.nvec))
    ablation = DQNAgent.load(args.ablation_model, *dimensions) if args.ablation_model else None
    overlaps = student_exam_overlaps(env, args.data_root / "raw")

    tests = [("base", "base")]
    tests += [("held_out_regular", name) for name in TEST_SET[:3]]
    tests += [("held_out_stress", name) for name in TEST_SET[3:]]
    tests += [("slot_disruption", name) for name in DISRUPTION_SET]

    results = []
    for suite, name in tests:
        scenario = scenarios[name]
        for seed in [args.seeds[0]] if args.demo else args.seeds:
            rng = np.random.default_rng(seed)
            policies = {"dqn": agent.choose_action}
            if not args.demo:
                policies.update(random=lambda _obs, actions: actions[rng.integers(len(actions))],
                                greedy=lambda _obs, actions: greedy_action(env, actions))
            if ablation is not None:
                policies["dqn_sync_every_update"] = ablation.choose_action
            for policy, choose in policies.items():
                metrics = run_episode(env, base_availability, scenario, seed, choose)
                results.append({
                    "policy": policy, "suite": suite, "scenario": name, "seed": seed,
                    "short_staffed_original_layout": scenario.short_staffed_original_layout,
                    "student_exam_overlaps": overlaps,
                    **{key: value for key, value in metrics.items() if key != "mean_loss"},
                })

    lines = summary_lines(results) + [f"Student overlaps on the base fixed timetable: {overlaps}"]
    print("\n".join(lines), flush=True)
    if args.out_dir is not None:
        write_outputs(args.out_dir, results, lines)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    if args.conflict_output:
        report = conflict_report(env, args.data_root / "test_cases")
        args.conflict_output.parent.mkdir(parents=True, exist_ok=True)
        args.conflict_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
