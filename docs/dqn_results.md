# DQN Results

All numbers below come from running the repository code on CPU:
`results/training_curves.csv`, `results/ablation_training.csv`,
`results/dqn_results.csv` and `results/student_conflicts.json`. Each policy
was evaluated with seeds 101, 102 and 103 on every scenario.

## Setup

| Item | Value |
|---|---|
| Network | 2 hidden layers of 96 units, value head + one advantage head per action field |
| Optimizer | Adam, learning rate 0.0003, Huber loss |
| Discount | 0.99 |
| Replay buffer | 8,000 transitions, batch 32 |
| Training | 48 episodes, seed 7 |
| Target network | synchronized every 100 updates (ablation: every update) |
| Training scenarios | base timetable, L1/L2/L3 availability replicate 1 |
| Validation scenarios | L1/L2/L3 replicate 2, every 6 episodes |
| Test scenarios | L1/L2/L3 replicate 3, L4 peak stress, L5 day absences, slot disruptions SC01, SC06, SC11, SC16 |

## Evaluation

Successes are full episodes in which every exam group was seated and staffed.

| Suite | Policy | Successes | Groups completed | Mean return | Invigilators used | Extra duties from fragmentation |
|---|---|---|---|---|---|---|
| Base timetable | DQN | 3/3 | 100.0% | 365.47 | 37.0 | 3.0 |
| | Random | 3/3 | 100.0% | 358.97 | 40.0 | 16.0 |
| | Greedy | 3/3 | 100.0% | 366.47 | 40.0 | 1.0 |
| | DQN, sync every update | 3/3 | 100.0% | 364.47 | 37.0 | 5.0 |
| Held-out availability (L1-L3) | DQN | 9/9 | 100.0% | 365.47 | 38.0 | 3.0 |
| | Random | 3/9 | 50.9% | 198.28 | 39.2 | 9.3 |
| | Greedy | 9/9 | 100.0% | 366.47 | 40.0 | 1.0 |
| | DQN, sync every update | 9/9 | 100.0% | 364.47 | 38.7 | 5.0 |
| Held-out stress (L4, L5) | DQN | 0/6 | 24.5% | 115.77 | 33.0 | 2.0 |
| | Random | 0/6 | 25.2% | 113.18 | 35.7 | 6.0 |
| | Greedy | 0/6 | 24.5% | 114.27 | 36.5 | 1.0 |
| | DQN, sync every update | 0/6 | 24.5% | 114.27 | 35.0 | 2.0 |
| Slot disruptions | DQN | 12/12 | 100.0% | 365.34 | 37.3 | 3.3 |
| | Random | 12/12 | 100.0% | 358.84 | 40.0 | 16.3 |
| | Greedy | 12/12 | 100.0% | 366.47 | 40.0 | 1.0 |
| | DQN, sync every update | 12/12 | 100.0% | 364.47 | 37.0 | 5.0 |

![Evaluation comparison](../results/evaluation_comparison.png)

## What the numbers show

- **DQN vs Random.** On the held-out availability scenarios the DQN completed
  9 of 9 episodes; Random completed 3 of 9 and about half of the groups.
- **DQN vs Greedy.** Both complete every feasible scenario. Greedy reaches a
  slightly higher return (366.47 vs 365.47) and creates fewer extra duties.
  The DQN uses fewer distinct invigilators (37-38 vs 40) but spreads duties
  less evenly (workload standard deviation about 6.4 vs 0.16).
- **Stress scenarios.** All six L4/L5 test episodes are short-staffed under
  the original hall layout, so no policy can complete them. Every policy stops
  at about a quarter of the groups. The remaining violations there are
  supervision-ratio and GER staffing shortfalls; no policy produced a staff
  conflict, a hall over capacity or an invalid action.
- **No constraint violations** in any feasible scenario, for any policy.

## Target-network ablation

The ablation changes only the synchronization interval (every update instead
of every 100). Both runs used seed 7 and 48 episodes.

- Validation group completion with sync every 100 updates recovered to 100%
  from episode 24 onward and stayed there.
- With sync every update it dropped to about 75% at episodes 18, 36 and 42
  and to about 26% at episode 48.
- Both runs selected their checkpoint at episode 6, the first validation in
  which all validation episodes succeeded, so their test results are close.
  The difference shows in training stability, not in the saved models.

![Training curves](../results/training_curves.png)

## Student conflict detection

The fixed timetable has no student overlaps. On the injected examples the
detector found all 30 same-slot overlaps and all 30 daily-limit violations
with no false positives (precision 1.0, recall 1.0).

## Limitations

- One training seed per configuration; the ablation is indicative, not a
  statistical comparison.
- Student registrations and availability scenarios are synthetic, and hall
  capacities are estimates.
- The agent assigns halls and invigilators to a fixed timetable. Moving exams
  between slots is outside the action space.
- The Greedy baseline already solves every feasible test scenario, so these
  scenarios do not separate the DQN from a strong heuristic.
- The DQN does not beat Greedy. Greedy supplied 70% of the actions during the
  first 1,000 training steps as demonstrations, and the saved checkpoint comes
  from episode 6 (357 updates), so the policy stays close to Greedy's.
- Workload fairness is the DQN's main weakness for the domain: it uses fewer
  distinct invigilators but gives some of them far more duties (workload
  standard deviation about 6.3 vs 0.16 for Greedy). The reward has no
  fairness term. In the real schedule each invigilator has 7 to 8 duties.
- An episode ends at the first time slot that cannot be fully staffed, so in
  the short-staffed L4/L5 scenarios the later slots are never scheduled. An
  operational tool would schedule the remaining slots and report the
  shortage instead.
- The timetabling pre-study in `results/baseline_results.csv` uses small
  synthetic datasets and a different task (placing exams into slots), so its
  numbers are not comparable with the table above.
