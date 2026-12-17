# Exam Seating and Invigilation Scheduling

DSAI 402 Reinforcement Learning project, team 27.

The DQN assigns students to halls and invigilators to exams in the
university's fixed Fall 2026 midterm timetable. It uses the
[team environment](docs/environment_usage.md) and
[MDP specification](docs/mdp_specification.md). See the
[measured results and limitations](docs/dqn_results.md).

## Run the submitted image

```console
docker pull mennaly/dsai402-2627-27:final
docker run --rm mennaly/dsai402-2627-27:final
```

The image needs no arguments, no GPU and no network. It loads the saved
model, evaluates it on the base timetable, the held-out availability and
stress scenarios and the slot disruptions, and prints the results. It
finishes in about 10 seconds on CPU. Nothing is trained at run time.

The image also follows the lab grading contract:

- it runs as a non-root user and writes nothing outside `/tmp` and `/out`;
- it reads `/data` only when that folder holds the full dataset layout
  (`raw/`, `metadata/`, `test_cases/` as in [data](data)); an empty or
  different `/data` is reported and the dataset baked into the image is used;
- when `/out` is mounted and writable it writes `summary.txt` and
  `dqn_evaluation.csv` there.

```console
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges --memory 8g --cpus 4 \
  -v "$PWD/sample_out":/out:rw mennaly/dsai402-2627-27:final
```

## Run the saved model without Docker

Use Python 3.12 from the repository root.

```console
python -m pip install -r requirements-lock.txt
python -m src.training.evaluate_agent --demo
python -m pytest -q
```

## Reproduce the results

```console
python -m src.training.train --episodes 48 --seed 7 --target-sync 100
python -m src.training.train --episodes 48 --seed 7 --target-sync 1 --model models/ablation_dqn_model.zip --history results/ablation_training.csv
python -m src.training.evaluate_agent --ablation-model models/ablation_dqn_model.zip --output results/dqn_results.csv --conflict-output results/student_conflicts.json
python -m src.training.plot_results
```

- [Training CSV](results/training_curves.csv) and [training curves](results/training_curves.png)
- [Target-network ablation training CSV](results/ablation_training.csv)
- [Evaluation CSV](results/dqn_results.csv) and [evaluation comparison](results/evaluation_comparison.png)
- [Fixed-timetable conflict detection on the injected examples](results/student_conflicts.json)

## Repository layout

| Part | Team member | Main files |
|---|---|---|
| Data preparation and MDP specification | Mennatallah | `data/`, `src/data/`, `docs/mdp_specification.md`, `tests/test_data.py` |
| Gymnasium environment | Rudaina | `src/environment/`, `docs/environment_usage.md`, `tests/test_environment.py` |
| Non-RL baselines and evaluation metrics | Aya | `src/baselines/`, `src/evaluation/`, `results/baseline_*`, `tests/test_baselines.py` |
| DQN agent and training | Moamen | `src/agent/`, `src/training/`, `models/`, `results/`, `tests/test_dqn.py` |

## Baselines

The DQN is compared with two non-RL reference policies that run in the same
environment on the same legal actions (`src/training/evaluate_agent.py`):

- **Random** picks a legal action uniformly.
- **Greedy** seats the largest waiting group in the smallest hall that fits
  it whole (otherwise the largest free hall) and gives each staffing duty to
  the invigilator with the lowest workload so far.

`src/baselines/` and `src/evaluation/` hold an earlier **timetabling
pre-study**: Random and Greedy place whole exams into slots, halls and TA
teams on the small synthetic datasets in `data/small`, `data/medium` and
`data/large` (`make_sample_data.py`). It checks the constraint metrics on toy
instances and does not use the final environment, so its numbers
([CSV](results/baseline_results.csv)) are not comparable with the DQN's.
Rerun it with `python -m src.evaluation.evaluate_baselines`.

## Implementation

The network estimates a state value and one advantage for each field of the
team's joint action. It sums the selected advantages to score complete actions.
Ranking the environment's legal candidates keeps the network output small and
preserves dependencies between the action fields. Seating actions use the
maximum feasible placement for the chosen group and hall.

Training uses experience replay, epsilon-greedy action selection, a Huber
loss and a periodically synchronized target network. During the first 1,000
environment steps, 70% of the actions come from the Greedy policy as
demonstrations. Validation scenarios select the checkpoint by full-episode
successes, completed groups, seated students and return, in that order; the
saved model was selected at episode 6 (357 updates), the first validation
in which every validation episode succeeded. The ablation changes the target
synchronization interval only.

The default checkpoint was trained on the base timetable and the first
mild, medium and hard availability replicates. Validation uses their second
replicates. Testing uses the third replicates, two higher-stress scenarios
and four disruptions. The same timetable appears throughout.

## Data

The exam schedule, halls and invigilator duties come from the university's
Fall 2026 midterm schedule, supplied by the project mentor, with
invigilator names replaced by IDs P01-P40. Student registrations and availability scenarios are
synthetic, and hall capacities are estimates (largest observed seating plus
5%). The detector reports student conflicts in the fixed timetable; moving
exams between slots is outside the environment's action space. Details:
[data gaps](data/metadata/data_gaps.csv) and
[decisions](data/metadata/decisions.csv).

## AI assistance

OpenAI Codex and Claude Code assisted with the DQN implementation, evaluation, tests,
packaging, figures and documentation. The published metrics were computed
by running the repository code on the supplied data.
