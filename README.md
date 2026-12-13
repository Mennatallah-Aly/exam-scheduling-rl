# Exam Seating and Invigilation Scheduling

The DQN assigns students to halls and invigilators to exams in the team's
fixed timetable. It uses the [team environment](docs/environment_usage.md)
and [MDP specification](docs/mdp_specification.md). See the
[measured results and limitations](docs/dqn_results.md).

## Run the saved model on CPU

Use Python 3.12 from the repository root.

```console
python -m pip install -r requirements-dqn.txt
python -m src.training.evaluate_agent --demo
python -m pytest -q
```

The demo loads [the saved PyTorch checkpoint](models/best_dqn_model.zip)
and prints episode success, mean group completion and return for the base
timetable, held-out availability scenarios and slot disruptions. The model's
file uses PyTorch's ZIP serialization format.

The same evaluation is the Docker image's default command.

```console
docker build -t mennaly/exam-scheduling-rl:final .
docker run --rm mennaly/exam-scheduling-rl:final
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

## Implementation

The network estimates a state value and one advantage for each field of the
team's joint action. It sums the selected advantages to score complete actions.
Ranking the environment's legal candidates keeps the network output small and
preserves dependencies between the action fields. Seating actions use the
maximum feasible placement for the chosen group and hall.

Training uses experience replay, epsilon-greedy action selection, a Huber
loss and a periodically synchronized target network. The first 1,000 steps
mix greedy choices into exploration. Validation scenarios select the
checkpoint by full-episode successes, completed groups, seated students and
return, in that order. The ablation changes the target synchronization
interval only.

The default checkpoint was trained on the base timetable and the first
mild, medium and hard availability replicates. Validation uses their second
replicates. Testing uses the third replicates, two higher-stress scenarios
and four disruptions. The same timetable appears throughout. The Random
and Greedy comparison policies share the DQN's legal action candidates.

The exam schedule supplies source counts. Student registrations and
availability scenarios are synthetic, and hall capacities are estimates.
The detector reports student conflicts in the fixed timetable. Exam-slot
changes are outside the environment's action space.

## AI assistance

OpenAI Codex and Claude Code assisted with the DQN implementation, evaluation, tests,
packaging, figures and documentation. The published metrics were computed
by running the repository code on the supplied data.

