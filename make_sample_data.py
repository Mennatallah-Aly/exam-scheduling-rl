import os
import pandas as pd
import numpy as np

def generate_dataset(folder, num_exams, num_students, num_halls, num_tas, seed=42):
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    halls = pd.DataFrame({"hall_id": [f"H_{i}" for i in range(1, num_halls + 1)], "capacity": rng.choice([50, 80, 120, 150], size=num_halls)})
    tas = pd.DataFrame({"ta_id": [f"TA_{i}" for i in range(1, num_tas + 1)], "max_shifts": [5] * num_tas})
    student_counts = rng.integers(30, 145, size=num_exams)
    exams = pd.DataFrame({"exam_id": [f"EX_{i}" for i in range(1, num_exams + 1)], "num_students": student_counts, "required_tas": np.ceil(student_counts / 50).astype(int)})
    enrollments = [{"student_id": f"S_{s_id}", "exam_id": ex} for s_id in range(1, num_students + 1) for ex in rng.choice(exams["exam_id"], size=min(3, num_exams), replace=False)]
    halls.to_csv(f"{folder}/halls.csv", index=False)
    tas.to_csv(f"{folder}/tas.csv", index=False)
    exams.to_csv(f"{folder}/exams.csv", index=False)
    pd.DataFrame(enrollments).to_csv(f"{folder}/students.csv", index=False)

if __name__ == "__main__":
    generate_dataset("data/small", 10, 200, 3, 8, 42)
    generate_dataset("data/medium", 25, 600, 6, 18, 43)
    generate_dataset("data/large", 50, 1500, 10, 35, 44)
    print("Generated Small, Medium, and Large datasets!")
