import argparse
import csv
import json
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


def print_summary(results: list[dict]) -> None:
    for policy in dict.fromkeys(row["policy"] for row in results):
        print(policy)
        for suite in dict.fromkeys(row["suite"] for row in results):
            group = [row for row in results if row["policy"] == policy and row["suite"] == suite]
            successes = sum(row["outcome"] == "success" for row in group)
            completion = np.mean([row["completion_rate"] for row in group])
            returns = np.mean([row["episode_return"] for row in group])
            print(f"  {suite}: {successes}/{len(group)} successes, "
                  f"mean group completion {completion:.1%}, mean return {returns:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a saved DQN with reference scheduling policies on CPU.")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/best_dqn_model.zip")
    parser.add_argument("--ablation-model", type=Path)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, help="Write one CSV row per rollout.")
    parser.add_argument("--conflict-output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--demo", action="store_true", help="Evaluate the saved DQN once per scenario, without baselines.")
    parser.add_argument("--submission", action="store_true", help="Read the supplied /data dataset and write results to /out.")
    args = parser.parse_args()

    if args.submission:
        args.data_root = Path("/data")
        args.output = Path("/out/results.csv")
        args.demo = True
        required = ("exams.csv", "registrations.csv", "halls.csv", "invigilators.csv", "ta_availability.csv")
        missing = [name for name in required if not (args.data_root / "raw" / name).is_file()]
        if missing:
            message = "Missing dataset files in /data/raw: " + ", ".join(missing)
            print(message, flush=True)
            Path("/out/status.json").write_text(json.dumps({"status": "error", "message": message}, indent=2) + "\n")
            raise SystemExit(1)
        print("Reading dataset from /data/raw", flush=True)

    torch.set_num_threads(1)
    try:
        env = ExamSchedulingEnv(args.data_root / "raw")
        dimensions = (env.observation_space.shape[0], tuple(int(size) for size in env.action_space.nvec))
        agent = DQNAgent.load(args.model, *dimensions)
    except (ValueError, KeyError, IndexError, OSError) as error:
        if not args.submission:
            raise
        message = f"Cannot evaluate the supplied dataset: {error}"
        print(message, flush=True)
        Path("/out/status.json").write_text(json.dumps({"status": "error", "message": message}, indent=2) + "\n")
        raise SystemExit(1) from error
    base_availability = env.availability.copy()
    scenario_files = (args.data_root / "test_cases" / "ta_availability_scenarios.csv",
                      args.data_root / "metadata" / "ta_scenario_summary.csv",
                      args.data_root / "test_cases" / "disruption_scenarios.csv")
    if args.submission and not all(path.is_file() for path in scenario_files):
        from src.training.scheduling import Scenario
        print("No complete scenario dataset supplied; evaluating the base timetable only.", flush=True)
        scenarios = {"base": Scenario("base")}
    else:
        scenarios = load_scenarios(args.data_root)
    ablation = DQNAgent.load(args.ablation_model, *dimensions) if args.ablation_model else None
    overlaps = student_exam_overlaps(env, args.data_root / "raw")

    tests = [("base", "base")]
    tests += [("held_out_regular", name) for name in TEST_SET[:3]]
    tests += [("held_out_stress", name) for name in TEST_SET[3:]]
    tests += [("slot_disruption", name) for name in DISRUPTION_SET]
    if args.submission:
        tests = [(suite, name) for suite, name in tests if name in scenarios]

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

    print_summary(results)
    print(f"Student overlaps on the base fixed timetable: {overlaps}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        if args.submission:
            print(f"Results written to {args.output}", flush=True)
    if args.conflict_output:
        report = conflict_report(env, args.data_root / "test_cases")
        args.conflict_output.parent.mkdir(parents=True, exist_ok=True)
        args.conflict_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
