import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from src.training.scheduling import DATA_ROOT, rows

RESULTS = DATA_ROOT.parent / "results"


def plot_training(standard: Path, ablation: Path, output: Path) -> None:
    figure, (reward, validation) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
    for path, label, color in ((standard, "Target sync every 100 updates", "#176a6b"),
                               (ablation, "Target sync every update", "#9c4d25")):
        data = rows(path)
        episodes = [int(row["episode"]) for row in data]
        returns = [float(row["episode_return"]) for row in data]
        window = 5
        running = [np.mean(returns[max(0, i - window + 1):i + 1]) for i in range(len(returns))]
        reward.plot(episodes, returns, color=color, alpha=0.22)
        reward.plot(episodes, running, label=label, color=color)
        checks = [row for row in data if row["validation_completion_rate"]]
        validation.plot([int(row["episode"]) for row in checks],
                        [100 * float(row["validation_completion_rate"]) for row in checks],
                        marker="o", label=label, color=color)
    reward.set(ylabel="Episode return", title="DQN training and target-network ablation")
    reward.legend()
    validation.set(xlabel="Training episode", ylabel="Validation groups completed (%)", ylim=(0, 105))
    for axis in (reward, validation):
        axis.grid(axis="y", alpha=0.22)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_evaluation(path: Path, output: Path) -> None:
    data = rows(path)
    policies = list(dict.fromkeys(row["policy"] for row in data))
    suites = ("base", "held_out_regular", "held_out_stress", "slot_disruption")
    widths = 0.77 / len(policies)
    figure, axis = plt.subplots(figsize=(10, 4.7), layout="constrained")
    for index, policy in enumerate(policies):
        values = [
            100 * np.mean([float(row["completion_rate"]) for row in data
                           if row["policy"] == policy and row["suite"] == suite])
            for suite in suites
        ]
        offset = (index - (len(policies) - 1) / 2) * widths
        label = "DQN (sync every update)" if policy == "dqn_sync_every_update" else policy.upper() if policy == "dqn" else policy.capitalize()
        axis.bar(np.arange(len(suites)) + offset, values, widths, label=label)
    axis.set_xticks(range(len(suites)), ("Base timetable", "Held-out availability", "Held-out stress", "Slot disruptions"))
    axis.set(ylabel="Mean groups completed (%)", ylim=(0, 105), title="Scheduling performance by evaluation suite")
    axis.legend(loc="lower left")
    axis.grid(axis="y", alpha=0.22)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot recorded training and held-out rollout results.")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    folder = args.results
    plot_training(folder / "training_curves.csv", folder / "ablation_training.csv",
                  folder / "training_curves.png")
    plot_evaluation(folder / "dqn_results.csv", folder / "evaluation_comparison.png")


if __name__ == "__main__":
    main()
