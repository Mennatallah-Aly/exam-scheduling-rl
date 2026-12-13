# Exam Seating and Invigilation Scheduling
## Markov Decision Process (MDP) Specification

### 1. Project Overview

The goal of this project is to develop a Reinforcement Learning (RL) system that generates valid exam seating and invigilation assignments.

The agent is responsible for:
1. Assigning students to available examination halls.
2. Respecting hall capacities and examination schedules.
3. Assigning available invigilators to the required hall placements.
4. Handling disruptions, such as unavailable invigilators or halls.
5. Producing a complete schedule while minimizing unnecessary invigilator assignments.

The examination timetable is considered fixed. The agent optimizes student seating and invigilator assignments without changing examination dates or time slots.

---

### 2. Dataset Description

The dataset contains synthetic and anonymized examination information.

The main dataset includes:

| Component | Quantity |
|---|---:|
| Students | 1,388 |
| Registrations | 4,949 |
| Courses | 53 |
| Examination groups | 48 |
| Examination records | 72 |
| Student-seating examination sections | 67 |
| GER sessions | 5 |
| Halls | 19 |
| Invigilators | 40 |
| Time slots | 49 |
| Active examination time slots | 33 |

A course examination group represents all students registered in the same course at the same time slot. It is identified using the combination of `course_code` and `ts_id`.

The dataset distinguishes between:

- **Exam Group:** A course examination at a specific time slot.
- **Section:** An examination section in the original university layout, identified by `exam_id`.
- **Placement:** A combination of an examination group and a hall in which students are seated.

The original dataset contains 67 student-seating sections distributed across 48 examination groups, in addition to 5 GER sessions.

GER sessions are invigilation-only sessions. They do not require student seating, but they have fixed invigilator requirements.

**Dataset assumptions:**

- Student registrations are synthetic or anonymized.
- Hall capacities are estimated rather than officially confirmed.
- The 19 halls represent the available hall inventory in the dataset.
- Both `PROTECTOR` and `SUPERVISOR` count toward the required invigilator ratio.
- The examination timetable is fixed.

---

### 3. Problem Formulation

The problem is modeled as a Markov Decision Process:

\[
MDP=(S,A,P,R,\gamma)
\]

Where:

- \(S\): The set of possible scheduling states.
- \(A\): The set of possible seating and invigilation actions.
- \(P\): The state transition function.
- \(R\): The reward function.
- \(\gamma\): The discount factor used by the RL algorithm.

The agent processes examination time slots chronologically. For each time slot, it completes student seating before assigning invigilators.

---

### 4. State Space (S)

The state represents the current scheduling situation.

It contains the following information:

#### 4.1 Student Seating Information

- Number of students still waiting to be seated in each examination group.
- Number of students already seated in each placement.
- Current hall occupancy.
- Remaining capacity of each hall.
- The examination group assigned to each occupied hall.

#### 4.2 Invigilation Information

- Invigilators assigned to each placement.
- Number of invigilators currently assigned to each examination group.
- Number of invigilators still required by each placement.
- Invigilator availability for the current time slot.
- Invigilator assignments and workload.
- Invigilators already occupied during the current time slot.

#### 4.3 Scheduling Information

- Current examination time slot.
- Current scheduling phase (seating or invigilation).
- Hall availability.
- Hall disruption status.
- GER session requirements and assignments.

The state is updated after every valid action.

---

### 5. Action Space (A)

The agent performs two main types of actions:

1. Student seating actions.
2. Invigilator assignment actions.

#### 5.1 Student Seating Action

The seating action is represented as:

\[
a_{seat}=(exam\_group,hall,k)
\]

Where:

- `exam_group`: The examination group being assigned.
- `hall`: The selected examination hall.
- `k`: The number of students to seat in that hall.

A seating action is valid only if:

1. The examination group belongs to the current time slot.
2. The selected hall is available.
3. The hall is not occupied by a different examination group during the same time slot.
4. The hall is not unavailable because of a disruption.
5. The selected number of students is positive.
6. The number of students does not exceed the remaining students or the remaining hall capacity.

A hall may contain multiple placements only when they belong to the same examination group and time slot.

**Discrete Seating Action Values**

To avoid an unlimited action space, the agent uses a discrete set of possible seating quantities.

The base action values are:

\[
K_{base}=\{1,5,10,20,30,40,\ldots,300\}
\]

For each state, calculate:

\[
L=\min(\text{remaining students},\text{remaining hall capacity})
\]

The valid seating quantities are the base values that do not exceed \(L\), together with \(L\) itself when it is positive.

Duplicate values are removed.

This allows the agent to choose either a predefined seating quantity or the exact remaining number of students or available seats.

**Implementation note:** Since the valid values depend on the current state, the environment and RL agent must agree on how these actions are encoded. For example, they can use a fixed action representation with an action mask, or another consistent action-encoding approach. This must be agreed upon by the environment and agent developers before implementation.

#### 5.2 Invigilator Assignment Action

The invigilation action is represented as:

\[
a_{inv}=(person,placement)
\]

Where:

- `person`: The selected invigilator.
- `placement`: The placement requiring invigilation.

An assignment is valid only if:

1. The invigilator is available during the current time slot.
2. The invigilator is not already assigned to another examination at the same time.
3. The invigilator is not already assigned to the same placement.
4. The placement still requires an additional invigilator.
5. The assignment does not violate any hard scheduling constraint.

The `PROTECTOR` and `SUPERVISOR` roles both count toward the required invigilator ratio.

#### 5.3 GER Assignment Actions

GER sessions do not require student seating.

Their invigilator assignments are handled separately using the fixed requirements specified in the dataset.

The agent may assign available invigilators to GER sessions until their required numbers are fulfilled.

---

### 6. State Transition Function (P)

The transition function describes how the environment changes after an action.

#### 6.1 After a Seating Action

When the agent assigns \(k\) students to a hall:

- The number of unseated students in the examination group decreases by \(k\).
- The number of seated students in the selected placement increases by \(k\).
- The hall occupancy increases by \(k\).
- The remaining hall capacity decreases by \(k\).
- The placement's invigilator requirement is updated.

If the action is invalid, the environment rejects it or penalizes it in experiments where invalid actions are explicitly allowed.

#### 6.2 After an Invigilator Assignment

When an invigilator is assigned:

- The invigilator is added to the selected placement.
- The number of currently assigned invigilators increases.
- The number of missing invigilators decreases.
- The invigilator becomes unavailable for another examination during the same time slot.
- The invigilator's workload is updated.

#### 6.3 During Disruptions

The environment may introduce disruptions such as:

- An invigilator becoming unavailable.
- A hall becoming unavailable.

When a hall becomes unavailable, its affected seating assignments must be reconsidered according to the environment's recovery rules.

When an invigilator becomes unavailable, the affected assignment is cancelled and the placement requires a replacement if it still needs that invigilator.

The environment must update the state immediately after a disruption so that the agent works with the current availability and assignment information.

---

### 7. Scheduling Constraints

The generated schedule must respect the following constraints.

#### 7.1 Hall Capacity

The number of students assigned to a hall must never exceed its capacity.

\[
\text{Hall Occupancy}\leq\text{Hall Capacity}
\]

#### 7.2 One Examination Group per Hall per Time Slot

A hall cannot host two different examination groups during the same time slot.

Multiple placements in the same hall are allowed only when they belong to the same examination group.

#### 7.3 Invigilator Availability

An invigilator can only be assigned if they are available during the examination time slot.

#### 7.4 No Double Booking

An invigilator cannot supervise two examinations at the same time.

#### 7.5 Invigilator-to-Student Ratio

Each placement requires:

\[
R_p=\left\lceil\frac{N_p}{30}\right\rceil
\]

Where:

- \(R_p\): Minimum required invigilators for the placement.
- \(N_p\): Number of students seated in that placement.

The minimum number of invigilators required for an examination group is:

\[
R_g=\left\lceil\frac{N_g}{30}\right\rceil
\]

Where \(N_g\) is the total number of students in the examination group.

Both `PROTECTOR` and `SUPERVISOR` assignments count toward these requirements.

The placement-level requirement is a hard constraint. The group-level requirement is used to guide the reward function and discourage unnecessary fragmentation.

#### 7.6 GER Requirements

GER sessions have fixed invigilator requirements.

The agent must fulfill these requirements without assigning students to halls.

#### 7.7 Student Timetable Conflicts

Student timetable conflicts are detected and reported separately.

The conflict dataset contains:

- Same-time examination overlaps.
- Students assigned more than two examinations in one day.

These conflicts are evaluated using the conflict-related dataset files. The agent is not responsible for changing the fixed examination timetable or repairing these registration conflicts.

---

### 8. Reward Function (R)

The reward function encourages the agent to create a valid and efficient schedule.

#### 8.1 Seating Reward

For every valid seating action:

\[
R_{seat}=\frac{k}{30}
\]

Where \(k\) is the number of students seated by the action.

This encourages the agent to seat students efficiently.

#### 8.2 Invigilator Assignment Reward

For normal student-seating examination groups:

- The first \(R_g\) valid invigilator assignments across all placements of the group receive \(+1\) each.
- Additional assignments needed to satisfy the individual placement requirements receive \(-0.5\) each.

This encourages the agent to fulfill the group-level minimum while discouraging unnecessary additional invigilators caused by splitting students across too many placements.

An assignment that exceeds the placement's required number of invigilators is not allowed during normal operation.

#### 8.3 GER Assignment Reward

For GER sessions, each valid assignment that fulfills a fixed invigilator requirement receives:

\[
R_{GER}=+1
\]

Assignments beyond the fixed requirement are not allowed.

#### 8.4 Invalid Action Penalty

During experiments where action masking is relaxed, invalid actions receive:

\[
R_{invalid}=-1
\]

In normal operation, action masking should prevent invalid actions whenever possible.

#### 8.5 Completion Reward

When all scheduling requirements are satisfied, the agent receives:

\[
R_{completion}=+2
\]

Completion requires:

- All students to be seated.
- All placements to have their required invigilators.
- All GER requirements to be fulfilled.
- No hard constraint violations.

#### 8.6 Reward Handling During Disruptions

Invigilator rewards must reflect the current valid assignments rather than repeatedly rewarding the same staffing requirement.

When an invigilator assignment is cancelled because of a disruption, the reward contribution associated with that assignment must be reversed.

A replacement assignment is then rewarded according to the updated number of currently assigned invigilators for the examination group.

This prevents repeated assignment and cancellation cycles from generating artificial positive rewards.

---

### 9. Episode Termination

An episode is considered successfully completed when:

1. All students have been assigned to halls.
2. All placements have received their required invigilators.
3. All GER sessions have received their fixed invigilator requirements.
4. No hard scheduling constraints are violated.

An episode may also terminate unsuccessfully when no feasible actions remain and the schedule is incomplete.

The environment should distinguish between successful completion and an incomplete or infeasible schedule.

---

### 10. Dataset and Availability Handling

The base invigilator availability table contains records for all 40 invigilators across the 33 time slots that contain scheduled examination sessions.

The remaining 16 time slots in the full timetable contain no examination sessions and therefore have no availability records.

Missing records for these unused time slots must not be interpreted as invigilator unavailability.

The dataset also includes disruption and availability scenarios for evaluating the system under different operating conditions.

There are 15 availability scenarios, representing 5 availability levels with 3 repetitions each.

The original-layout feasibility analysis identifies:

- 9 feasible scenarios.
- 6 infeasible scenarios.

These results describe feasibility under the original examination layout. They do not necessarily determine whether a scenario is feasible after the RL agent changes student placements.

---

### 11. Evaluation Metrics

The RL agent will be evaluated against non-RL approaches using the same feasibility rules.

The evaluation will consider:

| Metric | Purpose |
|---|---|
| Completion Rate | Percentage of episodes that produce complete schedules. |
| Hall Capacity Violations | Number of hall capacity violations. |
| Invigilator Double Bookings | Number of invigilators assigned to overlapping examinations. |
| Student Conflict Precision and Recall | Ability to identify timetable conflicts. |
| Invigilators Used | Total number of assigned invigilators. |
| Invigilator Workload Fairness | How evenly duties are distributed. |
| Cumulative Reward | Total reward collected during an episode. |
| Disruption Recovery | Ability to recover after hall or invigilator disruptions. |
| Placements per Exam Group | Number of hall placements created for each group. |
| Extra Invigilators Due to Fragmentation | Additional invigilators required because students are split across multiple placements. |

The main comparison will include:

- Reinforcement Learning agent.
- Random baseline.
- Greedy baseline.

All approaches must follow the same feasibility constraints to ensure a fair comparison.

Action masking may be relaxed in separate ablation experiments to study the effect of invalid actions.

---

### 12. Dataset Validation Summary

The dataset was checked for structural consistency and relationships between its main files.

The validation results include:

- All registration records reference existing students and courses.
- No duplicate student-course registrations were found in the clean registration dataset.
- The total number of registrations matches the total number of students across the 48 student-seating examination groups.
- All examination records match their corresponding course and time-slot combinations.
- No duplicate examination IDs were found.
- Hall capacity assumptions match the documented estimation formula.
- The baseline schedule contains no invigilator double bookings.
- The baseline schedule contains no hall double bookings.
- The injected conflict dataset contains 60 conflicts: 30 overlap conflicts and 30 daily-limit conflicts.
- The disruption dataset contains 16 disruption events.
- The availability scenario dataset contains 15 scenarios.

The original baseline contains 306 invigilator duties:

- 298 student-examination duties.
- 8 GER duties.

The minimum staffing requirement under the original layout is 208 invigilators' duties, while the baseline contains 306 assignments. This difference reflects additional staffing caused by the original placement structure.

These checks support the structural consistency of the dataset under its documented assumptions. They do not establish that the synthetic data or estimated hall capacities represent official university records.

---

### 13. Implementation Coordination

The following decisions must be coordinated between the team members:

1. **Environment and Agent:** Agree on a consistent encoding for the discrete seating action set and its state-dependent action mask.
2. **Reward Implementation:** Ensure that cancelled invigilator assignments do not generate repeated positive rewards.
3. **Disruption Handling:** Define how affected student placements and invigilator assignments are updated after disruptions.
4. **Evaluation:** Ensure that RL, random, and greedy approaches use the same feasibility constraints.
5. **Action Masking:** Keep normal operation restricted to valid actions and use relaxed masking only for clearly defined experiments.

---

### 14. Open Questions for Mentor Confirmation

The following points should be confirmed with the project mentor:

1. Is counting both `PROTECTOR` and `SUPERVISOR` toward the invigilator-to-student ratio acceptable?
2. Should the ratio remain one invigilator for every 30 students?
3. Are the fixed GER invigilator requirements modeled correctly?
4. Should student timetable conflicts remain separate from the agent's optimization problem?
5. Is partial completion acceptable when no feasible actions remain?
6. Is the proposed discrete seating action representation suitable for the selected RL algorithm?
7. Are the reward values appropriate for balancing seating efficiency and invigilator minimization?
8. Can the estimated hall capacities and synthetic registrations be used for the project evaluation?

---

### 15. Expected Outcome

The expected outcome is an RL-based scheduling system that:

- Assigns all students to available examination halls.
- Respects hall capacities and fixed examination time slots.
- Assigns available invigilators without double booking.
- Fulfills placement-level and GER staffing requirements.
- Responds to hall and invigilator disruptions.
- Reduces unnecessary invigilator assignments.
- Produces schedules that can be evaluated against random and greedy baselines.

The final objective is to generate valid, efficient, and disruption-aware examination seating and invigilation schedules.