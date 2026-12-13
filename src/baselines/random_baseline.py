import numpy as np

def run_random_baseline(exams_df, halls_df, tas_df, num_slots=8, seed=42):
    rng = np.random.default_rng(seed)
    halls = halls_df["hall_id"].tolist()
    tas = tas_df["ta_id"].tolist()
    schedule = []
    for _, row in exams_df.iterrows():
        req_tas = min(int(row["required_tas"]), len(tas))
        schedule.append({"exam_id": row["exam_id"], "timeslot": int(rng.integers(0, num_slots)), "hall_id": str(rng.choice(halls)), "ta_ids": rng.choice(tas, size=req_tas, replace=False).tolist()})
    return schedule
