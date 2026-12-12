from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.environment import ExamSchedulingEnv
from src.training.scheduling import rows


def student_conflicts(env: ExamSchedulingEnv, registrations: Path) -> dict[str, Counter]:
    slots = defaultdict(set)
    for group in env.groups:
        slots[group["course_code"]].add(group["ts_id"])
    scheduled = {
        (row["student_id"], row["course_code"], slot)
        for row in rows(registrations)
        for slot in slots[row["course_code"]]
    }
    return {
        "SAME_SLOT_OVERLAP": Counter((student, slot) for student, _, slot in scheduled),
        "DAILY_LIMIT_EXCEEDED": Counter((student, slot.split("_")[0]) for student, _, slot in scheduled),
    }


def student_exam_overlaps(env: ExamSchedulingEnv, data_dir: Path) -> int:
    conflicts = student_conflicts(env, data_dir / "registrations.csv")
    return sum(count > 1 for count in conflicts["SAME_SLOT_OVERLAP"].values())


def conflict_report(env: ExamSchedulingEnv, test_dir: Path) -> dict:
    observed = student_conflicts(env, test_dir / "registrations_with_conflicts.csv")
    labels = rows(test_dir / "injected_conflicts.csv")
    report = {}
    for kind, limit in (("SAME_SLOT_OVERLAP", 1), ("DAILY_LIMIT_EXCEEDED", 2)):
        expected = {row["student_id"] for row in labels if row["conflict_type"] == kind}
        flagged = {student for (student, _), count in observed[kind].items() if count > limit}
        found = len(expected & flagged)
        report[kind] = {
            "expected_students": len(expected),
            "flagged_students": len(flagged),
            "true_positives": found,
            "precision": round(found / max(1, len(flagged)), 6),
            "recall": round(found / max(1, len(expected)), 6),
        }
    return report


def schedule_metrics(env: ExamSchedulingEnv, staff_conflicts: int) -> dict:
    placed = env.placement_students
    required = (placed + 29) // 30
    filled = np.minimum(env.placement_invigilators, required)
    ger_filled = np.minimum(env.ger_assignments, env.group_ger_required)
    required_total = int(required.sum() + env.group_ger_required.sum())
    completed = int(env.group_complete.sum())
    seated = int(placed.sum())
    student_total = int(env.group_students.sum())
    hall_overflow = sum(
        int(np.count_nonzero(placed[np.asarray(env.group_slots) == slot].sum(axis=0) > env.hall_capacities))
        for slot in env.active_slots
    )
    return {
        "completed_groups": completed,
        "total_groups": env.group_count,
        "completion_rate": round(completed / max(1, env.group_count), 6),
        "students_seated": seated,
        "total_students": student_total,
        "seating_rate": round(seated / max(1, student_total), 6),
        "staffing_rate": round(int(filled.sum() + ger_filled.sum()) / max(1, required_total), 6),
        "staff_conflicts": staff_conflicts,
        "hall_capacity_violations": hall_overflow,
        "supervision_ratio_violations": int(np.count_nonzero(env.placement_invigilators < required)),
        "ger_staffing_violations": int(np.count_nonzero(env.ger_assignments < env.group_ger_required)),
        "invigilators_used": int(np.count_nonzero(env.workloads)),
        "invigilation_duties": int(env.workloads.sum()),
        "hall_placements": int(np.count_nonzero(placed)),
        "extra_duties_due_to_fragmentation": int(required_total - env.group_ger_required.sum()
                                                 - ((placed.sum(axis=1) + 29) // 30).sum()),
        "staff_workload_std": round(float(env.workloads.std()), 6),
    }
