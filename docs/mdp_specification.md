# MDP Specification

## Exam Seating and Invigilation Scheduling



## 1. Problem Description

The goal is to create a valid exam schedule by:

1. Seating the students of every exam in examination halls.
2. Assigning invigilators to every exam session.

The exam timetable is fixed. Each exam already has a date and a time slot. The agent does not change the timetable; it decides **where students sit** and **who invigilates**.

### 1.1. Key Terms

| Term | Definition | Dataset |
|---|---|---|
| `exam_group` | All students registered in the same course in the same time slot. This is the unit that is seated. | One row per course in `courses.csv` (`course_code` + `ts_id`) |
| `section` | One `exam_group` placed in one hall (the university's original seating arrangement). Used only as the baseline, never as an agent input. | One row per session in `exams.csv` (`exam_id`) |
| `placement` | A pair `(exam_group, hall)` with more than zero students seated by the agent. Invigilators are assigned to placements. | Built by the agent |
| Time slot (`ts_id`) | One of 7 daily slots (08:30, 09:45, 11:00, 12:15, 13:30, 14:45, 16:00), 60 minutes each. | `timeslots.csv` |

> `exam_id` in `exams.csv` is not an agent-level object. It represents the university's original choice of hall for a section. The agent creates its own placements.

### 1.2. Exam Types

Exam types are identified by `exam_type` in `exams.csv` and `courses.csv`.

| Type | Meaning | Student Seating Task | Invigilator Task |
|---|---|---|---|
| `STUDENT_SEATING` | Normal exam with a known student count (48 exam groups) | Yes | Yes |
| `INVIGILATION_ONLY_GER` | GER exam (SCH courses), with no student count (5 sessions) | No | Yes (fixed requirement) |

GER exams are fixed sessions. Their hall and time slot come from the dataset, and the agent does not seat students for them.

They still occupy their hall in that time slot, and their invigilators are assigned like any other duty.

### 1.3. Order of Decisions

Invigilator requirements depend on how many students sit in each hall. Therefore, decisions follow this order inside every time slot:

1. **Seating phase:** All students of all exam groups in the time slot are seated.
2. **Staffing phase:** Invigilators are assigned to the placements of the time slot and to the fixed GER sessions.

A placement can receive invigilators only after the seating of its `exam_group` is complete.

Time slots are processed chronologically.

---

## 2. State (S)

The state includes:

- For each `exam_group`: the number of students still unseated.
- For each placement `(exam_group, hall)`: the number of students seated.
- For each hall and time slot: remaining capacity and the exam group or GER session occupying it.
- For each placement and GER session: the number of invigilators assigned and the number still required.
- For each `exam_group`: the total number of invigilators assigned across all its placements.
- For each invigilator and time slot: availability (from the selected availability scenario) and whether the invigilator is already assigned.
- Hall availability, including any hall disruptions.
- The current time slot and current phase (seating or staffing).
- Invigilator workload so far, measured by the number of assigned duties per invigilator.

The state is updated after every action.

---

## 3. Actions (A)

### 3.1. Seat Students

**Action:** `(exam_group, hall, k)`

Places `k` students of the selected `exam_group` in the selected `hall`.

Conditions:

- The `exam_group` is of type `STUDENT_SEATING` and belongs to the current time slot.
- The hall is available in that time slot.
- The hall is free or already used by the same `exam_group`.
- A hall cannot host two different exam groups in the same time slot.
- A hall occupied by a GER session cannot be used for student seating.
- `0 < k ≤ remaining unseated students` of the `exam_group`.
- `k ≤ remaining capacity` of the hall.

#### Discrete Seating Actions

To avoid an excessively large action space, the agent does not choose every possible value of `k`.

For each `(exam_group, hall)` pair, define:

`L = min(remaining unseated students, remaining hall capacity)`

The available values of `k` are selected from the following discrete set:

`K = {1, 5, 10, 20, 30, 40, ..., 300, L}`

Only positive values not exceeding `L` are included, and duplicate values are removed.

The final option `L` allows the agent to fill the available capacity or seat all remaining students when necessary.

This design reduces the number of possible seating actions while preserving the ability to complete the seating allocation.

Seating is block-based rather than student-by-student because hall constraints depend on the number of students, not on their identities.

Individual student registrations are used only for the timetable-level checks in Section 6B.

### 3.2. Assign Invigilator

**Action:** `(person, placement)`

The `placement` can be either:

- A student placement `(exam_group, hall)`.
- A fixed GER session.

Conditions:

- Seating of the `exam_group` must be complete before assigning invigilators to its placements. This condition is not needed for GER sessions.
- The placement must still need invigilators.
- The invigilator must be available in the time slot.
- The invigilator must not have another duty in the same time slot.
- The invigilator must not already be assigned to the same placement.

An extra invigilator beyond the required number of a placement is not allowed during normal operation. Such actions are masked and can only be tested in relaxed-masking experiments.

The agent does not distinguish between `PROTECTOR` and `SUPERVISOR`. Both roles count toward the required number of invigilators.

### 3.3. Action Masking

In normal mode, actions that violate hard constraints (Section 6A) are masked.

The same feasibility rules and hard constraints must be used by the RL agent, random baseline, and greedy baseline during the main evaluation.

Action masking can be disabled or relaxed in separate ablation experiments to measure its effect on scheduling performance and constraint violations.

---

## 4. Transition (T)

### 4.1. After a Seating Action

After seating `k` students:

- The number of students seated in the placement increases by `k`.
- The number of unseated students in the `exam_group` decreases by `k`.
- The remaining capacity of the hall decreases by `k`.
- The hall is marked as occupied by this `exam_group` for the current time slot.

When the `exam_group` has no unseated students left, its seating is complete.

At that point, invigilator actions for its placements become available.

The required number of invigilators for each placement is calculated as:

`required(placement) = ceil(students seated in the placement / 30)`

The minimum staffing requirement for the entire exam group is:

`R_g = ceil(total students in the exam_group / 30)`

The total number of invigilators assigned across all placements of the same exam group is tracked separately from the requirements of individual placements.

### 4.2. After an Invigilator Assignment

After assigning an invigilator:

- The invigilator is added to the placement.
- The number of invigilators still required by the placement decreases.
- The invigilator becomes busy for the time slot.
- The invigilator's workload counter increases.
- The total number of invigilators assigned to the corresponding `exam_group` increases.

The reward for this assignment depends on the total number of invigilators already assigned to that `exam_group`, as described in Section 5.

### 4.3. Constraint Violations

When masking is relaxed, the environment records:

- Hall capacity violations.
- Invigilator double-bookings.
- Assignments to unavailable invigilators.
- Extra invigilators assigned beyond a placement's requirement.

These violations are used for evaluating the effect of relaxing action masking.

### 4.4. Dynamic Disruptions

Dynamic disruptions are supported through `disruption_scenarios.csv` and `ta_availability_scenarios.csv`.

**Case 1: An assigned invigilator becomes unavailable**

1. The existing assignment is cancelled.
2. The placement's missing-invigilator count increases.
3. The agent attempts to assign another available invigilator.

**Case 2: A hall becomes unavailable**

1. The seating allocation of that hall is removed.
2. The affected students return to the unseated pool of their `exam_group`.
3. All invigilator assignments of the affected placement are cancelled.
4. The cancelled invigilators become available again, provided they are not assigned to another duty.
5. The seating of the affected `exam_group` is reopened.
6. The agent re-seats the students in the remaining available halls.
7. Invigilator requirements are recalculated using `ceil(seated students / 30)` for the new placements.
8. The agent assigns invigilators again.

The fixed exam timetable is preserved in all cases.

---

## 5. Reward (R)

The following are the initial reward values. They can be tuned during experiments, and the reward terms can be studied through ablation experiments.

| Event | Reward |
|---|---:|
| Seating `k` students through a valid action | `+k / 30` |
| Invigilator assignment within the exam group's minimum staffing requirement | `+1` |
| Invigilator assignment beyond the exam group's minimum staffing requirement, but required by a placement | `-0.5` |
| Extra invigilator beyond a placement's requirement | Not allowed in normal mode; masked |
| Invigilator double-booking or unavailable assignment | `-1` when masking is relaxed |
| Exceeding hall capacity | `-1` when masking is relaxed |
| Completing a valid schedule | `+2` |

### 5.1. Seating Reward

The reward is proportional to the number of students seated.

For an action that places `k` students, the reward is `+k/30`.

This ensures that splitting the same seating allocation into more or fewer actions does not change the total seating reward.

Seating all 4,949 students yields approximately 165 reward points.

### 5.2. Invigilator Reward

The staffing reward is calculated at the `exam_group` level rather than independently for every placement.

For each student `exam_group`, define:

`R_g = ceil(total students in the exam_group / 30)`

The first `R_g` valid invigilator assignments across all placements of that exam group receive:

`+1 each`

Any additional invigilator assignment required to complete another placement of the same exam group receives:

`-0.5 each`

This prevents the agent from receiving additional positive rewards simply by splitting students across more halls.

Each placement must still receive its own required number of invigilators to satisfy the completion conditions.

**Example:**

An exam group contains 150 students.

- Minimum requirement for the entire group: `ceil(150/30) = 5`.
- If the agent uses 5 placements, each containing 30 students, it needs 5 invigilators and receives `+5`.
- If the agent uses 10 placements, each containing 15 students, it needs 10 invigilators to satisfy the placement requirements.
- The first 5 assignments receive `+5`.
- The remaining 5 assignments receive `-2.5`.

Therefore, the agent is encouraged to avoid unnecessary fragmentation.

For GER sessions, the fixed `required_invigilators` value is used. Each valid assignment up to that requirement receives `+1`.

### 5.3. Penalties

Extra invigilators beyond the required number of a placement are masked during normal operation.

Other constraint violations are penalized when action masking is relaxed.

### 5.4. Completion Reward

The agent receives `+2` when:

- All students are seated.
- Every placement has its required invigilators.
- Every GER session has its required invigilators.
- No hard constraint is violated.

### 5.5. Student Conflicts

Student overlap and the daily exam limit are not part of the reward. They are handled separately as described in Section 6B.

---

## 6. Constraints

### 6A. Hard Constraints Enforced by the Environment

The environment enforces the following constraints:

1. **Hall capacity:** The number of students seated in a hall must not exceed its capacity in that time slot.

2. **One exam group per hall per time slot:** A hall cannot host two different exam groups or a GER session and an exam group in the same time slot.

3. **Invigilator availability:** An invigilator can only be assigned to time slots where they are available.

4. **No overlapping duties:** An invigilator cannot supervise two sessions in the same time slot.

5. **Unique assignment:** The same invigilator cannot be assigned twice to the same placement.

6. **Seating completeness:** All students of every `STUDENT_SEATING` exam group must be seated for successful completion.

7. **Required invigilators:**
   - For a `STUDENT_SEATING` placement: `ceil(seated students / 30)`.
   - For an `INVIGILATION_ONLY_GER` session: the fixed value in the `required_invigilators` column of `exams.csv`.

8. **Role handling:** `PROTECTOR` and `SUPERVISOR` both count toward the requirement. The agent does not distinguish between them.

9. **No placement overstaffing in normal mode:** A placement cannot receive more invigilators than its calculated requirement.

The minimum staffing rule for student placements is one invigilator per 30 students.

The upper bound of one invigilator per 25 students is not enforced.

> The dataset column `exams.required_invigilators` represents the requirement for the university's original sections. For the agent's placements, the requirement is recalculated from the number of students actually seated in each placement.

### 6B. Timetable-Level Checks: Detect and Report

Because the exam timetable is fixed, changing hall assignments cannot solve student timetable conflicts.

These conflicts are checked separately from the agent's seating and invigilation decisions, using individual student registrations.

The checks include:

1. **Student exam overlap:** A student must not have two exams in the same time slot.

2. **Daily exam limit:** A student must not have more than two exams per day.

The agent does not repair these conflicts.

**Evaluation**

Conflict detection is evaluated using precision and recall against `injected_conflicts.csv`, on `registrations_with_conflicts.csv`.

The test data contains:

- 30 injected same-slot overlaps.
- 30 injected daily-limit violations.

The clean `registrations.csv` contains no conflicts.

---

## 7. Episode Termination

### 7.1. Successful Completion

An episode is successfully completed when:

- All students are seated.
- Every placement has its required invigilators.
- Every GER session has its required invigilators.
- No hard constraint is violated.

### 7.2. No Feasible Action

The episode ends if no valid action remains.

Examples include:

- Not enough available invigilators.
- Not enough available hall capacity.
- No feasible hall remaining for the unseated students.

### 7.3. Incomplete Episodes

Some availability scenarios may be infeasible by design.

Therefore, an episode that cannot complete all assignments is evaluated using the percentage of required assignments filled.

The results are reported separately for:

- Student seating completion.
- Invigilation completion.

This allows the system to measure partial scheduling performance instead of treating every incomplete episode as a completely invalid result.

---

## 8. Dataset Assumptions

### 8.1. Source

The dataset is based on the Fall 2026 midterm timetable of the CSAI faculty (7–14 November 2026), together with labelled synthetic and derived tables.

Tables carry a `source` column with one of the following values:

- `REAL`
- `DERIVED`
- `ASSUMED`
- `SYNTHETIC`

### 8.2. Dataset Size

| Item | Value |
|---|---:|
| Exam sections in the university timetable (`exams.csv`) | 72 |
| `STUDENT_SEATING` sections | 67 |
| `INVIGILATION_ONLY_GER` sessions | 5 |
| Seating exam groups (`courses.csv`) | 48 |
| Students to seat | 4,949 |
| Halls | 19 |
| Invigilators | 40 (`P01`–`P40`) |
| Invigilators required by the original university layout (`ceil(n/30)` + GER) | 208 (200 + 8) |
| Real university invigilator duties | 306 |

### 8.3. Data Assumptions

- Student and invigilator identifiers are anonymized.
- Student registrations are synthetic; seat counts per exam match the real counts.
- The clean registration set contains no conflicts.
- Hall capacities are estimated, not official. `capacity_assumed` is calculated as the largest observed seat count plus 5%, rounded up to the nearest 10.
- The 19 halls in the timetable are treated as the complete hall inventory.
- A hall is available whenever it is not occupied or marked unavailable.
- Only the 40 listed invigilators can be assigned.
- The invigilator ratio counts `PROTECTOR` and `SUPERVISOR` together.
- The minimum staffing rule is `ceil(n/30)`; the upper limit of one invigilator per 25 students is not enforced.
- GER sessions are invigilation-only. Their halls and time slots are fixed by the dataset, they have no seating task, and they occupy their hall and assigned invigilators.
- Exam duration is 60 minutes with 15-minute gaps, resulting in 7 slots per day.

### 8.4. Baseline

The university's real invigilator assignment is stored in `baseline_assignments.csv` and contains 306 duties.

It is over-staffed relative to the minimum rule:

- The university used 298 duties for the 67 student seating sections.
- The minimum rule `ceil(n/30)` requires 200 invigilators for those original sections.
- 33 of the 67 seating sections use more invigilators than required.
- The real timetable has approximately 7–8 duties per invigilator.

The agent should be compared with the university baseline using:

- Number of invigilators used.
- Percentage of required assignments filled.
- Invigilator workload fairness.
- Scheduling conflicts.
- Hall capacity violations.

Additional algorithmic baselines include random and greedy assignment.

All methods must use the same feasibility rules during the main evaluation.

### 8.5. Difficulty Scenarios

| File | Content |
|---|---|
| `ta_availability.csv` | Easy case, feasible by construction |
| `ta_availability_scenarios.csv` | Unavailable cells for 15 harder scenarios (5 levels × 3 replicates) |
| `ta_scenario_summary.csv` | Summary of the 15 availability scenarios |
| `disruption_scenarios.csv` | 10 invigilator-unavailable and 6 hall-unavailable events |

Additional notes:

- 9 of the 15 availability scenarios are feasible.
- 6 are infeasible by design (`necessarily_infeasible = True`).
- The scenario summary was computed for the university's original section layout. Since the agent creates its own placements, `necessarily_infeasible` should be treated as a guide rather than a guaranteed result for every agent-generated schedule.
- The busiest slot under the minimum rule is Sunday, 8 November 2026, at 13:30, requiring 37 of the 40 invigilators, leaving 3 spare.

### 8.6. Evaluation Metrics

The system is evaluated using:

1. Invigilator double-bookings.
2. Hall overcrowding cases.
3. Percentage of required assignments filled, reported separately for seating and invigilation.
4. Student-conflict detection precision and recall.
5. Invigilators used versus required versus the university baseline.
6. Invigilator workload fairness.
7. Cumulative reward.
8. Recovery performance under disruption scenarios.
9. Number of placements created per exam group.
10. Additional invigilators used because of placement fragmentation.

---

## 9. Points to Confirm with the Mentor

The following assumptions require mentor confirmation:

1. The staffing ratio counts all invigilators (`PROTECTOR` and `SUPERVISOR`) and uses only the minimum `ceil(n/30)`, without enforcing an upper limit of one per 25 students.

2. GER sessions are invigilation-only, with fixed halls and fixed invigilator requirements.

3. Student overlaps and daily-limit violations are detected and reported, not repaired by the agent.

4. When invigilators or halls are insufficient, the episode is evaluated using the percentage of assignments completed rather than being declared entirely invalid.

5. The agent may choose any available hall and any valid split of students for an exam group, rather than keeping the university's original section layout.

6. Official hall capacities and real student registrations should replace estimated and synthetic values when they become available.

7. The reward design gives positive staffing reward only up to the minimum requirement of the entire `exam_group`, while additional invigilators required by fragmented placements receive a penalty.

8. The discrete seating action set is suitable for the selected RL algorithm and can be adjusted based on training performance.

