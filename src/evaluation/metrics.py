from collections import defaultdict

def evaluate_schedule(schedule, exams_df, students_df, halls_df):
    exam_info = exams_df.set_index("exam_id").to_dict("index")
    hall_cap = halls_df.set_index("hall_id")["capacity"].to_dict()
    student_exams = students_df.groupby("student_id")["exam_id"].apply(list).to_dict()
    exam_to_slot = {row["exam_id"]: row["timeslot"] for row in schedule if row["timeslot"] is not None}
    assigned_count = hall_overcrowding = supervision_violations = 0
    ta_slot_usage, hall_slot_usage = defaultdict(int), defaultdict(int)
    for row in schedule:
        ex_id, slot, hall, tas = row["exam_id"], row["timeslot"], row["hall_id"], row["ta_ids"]
        if slot is None or hall is None:
            continue
        assigned_count += 1
        if exam_info[ex_id]["num_students"] > hall_cap[hall]:
            hall_overcrowding += 1
        if len(tas) < exam_info[ex_id]["required_tas"]:
            supervision_violations += 1
        hall_slot_usage[(slot, hall)] += 1
        for ta in tas:
            ta_slot_usage[(slot, ta)] += 1
    ta_conflicts = sum(c - 1 for c in ta_slot_usage.values() if c > 1)
    hall_conflicts = sum(c - 1 for c in hall_slot_usage.values() if c > 1)
    student_overlaps = sum(len(s) - len(set(s)) for s in ([exam_to_slot[e] for e in ex_list if e in exam_to_slot] for ex_list in student_exams.values()))
    return {"completion_rate": round((assigned_count / len(exams_df)) * 100.0, 2), "student_overlaps": student_overlaps, "ta_conflicts": ta_conflicts, "hall_overcrowding": hall_overcrowding, "hall_conflicts": hall_conflicts, "supervision_violations": supervision_violations}
