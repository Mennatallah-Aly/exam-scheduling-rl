# Exam scheduling environment

Install and test from the project folder:

```console
python -m pip install -r requirements.txt
python -m pytest -v -p no:cacheprovider tests/test_environment.py
```

Create an environment with `ExamSchedulingEnv()` from `src.environment`.
`reset()` returns `(observation, info)`, and `step(action)` returns the normal
Gymnasium five values. `info["phase"]` is `seating` or `invigilation`, and
`info["outcome"]` is `in_progress`, `success`, or `infeasible`. A time limit
is reported separately using Gymnasium's `truncated` flag.

Each action has five integer fields: `[kind, group, hall, person, quantity]`.
Kind 0 seats students, kind 1 assigns an invigilator, and kind 2 advances a
completed slot (slots normally advance automatically). Group, hall, and
person indices correspond to `env.groups`, `env.hall_ids`, and
`env.person_ids`. Quantity is an index into `QUANTITIES` in
`src.environment.action_handler`; the final index selects the exact number
of remaining students or seats, whichever is smaller. Fields not used by an
action can be zero. GER staffing uses hall index zero.

Call `env.action_masks()` to get the valid *joint* choices. The `seating`
mask is indexed `[group, hall, quantity]`, and `invigilation` is indexed
`[group, hall, person]`. Select a true entry from the applicable mask and
assemble an action. `advance` indicates whether advancing is valid. These
joint masks are not the independent component masks accepted by
`MultiDiscrete.sample(mask=...)`; an agent must select from the joint mask.
An invalid action is rejected with a -1 reward and an explanation in
`info["invalid_action"]`.

The observation is a normalized vector in the order implemented in
`src/environment/observation.py`. It includes phase, remaining students,
GER progress, hall availability, placement sizes, and actual invigilator
counts. All students in the current time slot must be seated before any
invigilators can be assigned.

To simulate a disruption between steps, call either
`env.apply_disruption(hall_id="...")` or
`env.apply_disruption(person_id="...")` with an ID from the environment.
The method returns a reward adjustment which the caller must add to its
episode total. Hall closures return students to the queue and cancel their
staff; unavailable invigilators lose their current assignment. Availability
changes apply to the current time slot. The next `step` reports an
infeasible outcome if the disruption leaves no valid action.