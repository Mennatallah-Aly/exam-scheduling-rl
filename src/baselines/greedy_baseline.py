def run_greedy_baseline(exams_df, students_df, halls_df, tas_df, num_slots=8):
    sorted_exams = exams_df.sort_values(by="num_students", ascending=False)
    sorted_halls = halls_df.sort_values(by="capacity", ascending=True)
    all_tas = tas_df["ta_id"].tolist()
    exam_students = students_df.groupby("exam_id")["student_id"].apply(set).to_dict()
    used_halls, used_tas = set(), set()
    slot_students = {s: set() for s in range(num_slots)}
    schedule = []
    for _, row in sorted_exams.iterrows():
        ex_id, n_students, req_tas = row["exam_id"], row["num_students"], int(row["required_tas"])
        enrolled = exam_students.get(ex_id, set())
        placed = False
        for slot in range(num_slots):
            if not enrolled.isdisjoint(slot_students[slot]):
                continue
            valid_hall = next((h["hall_id"] for _, h in sorted_halls.iterrows() if h["capacity"] >= n_students and (slot, h["hall_id"]) not in used_halls), None)
            if valid_hall is None:
                continue
            free_tas = [t for t in all_tas if (slot, t) not in used_tas]
            if len(free_tas) < req_tas:
                continue
            chosen_tas = free_tas[:req_tas]
            used_halls.add((slot, valid_hall))
            for t in chosen_tas:
                used_tas.add((slot, t))
            slot_students[slot].update(enrolled)
            schedule.append({"exam_id": ex_id, "timeslot": slot, "hall_id": valid_hall, "ta_ids": chosen_tas})
            placed = True
            break
        if not placed:
            schedule.append({"exam_id": ex_id, "timeslot": None, "hall_id": None, "ta_ids": []})
    return schedule
