import os
import pandas as pd
import matplotlib.pyplot as plt
from src.baselines.random_baseline import run_random_baseline
from src.baselines.greedy_baseline import run_greedy_baseline
from src.evaluation.metrics import evaluate_schedule

os.makedirs("results", exist_ok=True)
datasets = [("Small (10 exams)", "data/small", 6), ("Medium (25 exams)", "data/medium", 10), ("Large (50 exams)", "data/large", 15)]
results = []
for label, folder, num_slots in datasets:
    exams_df, students_df, halls_df, tas_df = pd.read_csv(f"{folder}/exams.csv"), pd.read_csv(f"{folder}/students.csv"), pd.read_csv(f"{folder}/halls.csv"), pd.read_csv(f"{folder}/tas.csv")
    for method_name, sched in [("Random", run_random_baseline(exams_df, halls_df, tas_df, num_slots=num_slots)), ("Greedy", run_greedy_baseline(exams_df, students_df, halls_df, tas_df, num_slots=num_slots))]:
        metrics = evaluate_schedule(sched, exams_df, students_df, halls_df)
        metrics["dataset"], metrics["method"] = label, method_name
        results.append(metrics)

df_res = pd.DataFrame(results)[["dataset", "method", "completion_rate", "student_overlaps", "ta_conflicts", "hall_overcrowding", "hall_conflicts", "supervision_violations"]]
df_res.to_csv("results/baseline_results.csv", index=False)
print("\n=== BASELINE EVALUATION RESULTS ===")
print(df_res.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
df_res.pivot(index="dataset", columns="method", values="student_overlaps").plot(kind="bar", ax=axes[0], rot=0, color=["#2ca02c", "#d62728"])
axes[0].set_title("Student Exam Overlaps (Lower is Better)")
axes[0].set_ylabel("Number of Overlaps")
df_res.pivot(index="dataset", columns="method", values="completion_rate").plot(kind="bar", ax=axes[1], rot=0, color=["#2ca02c", "#1f77b4"])
axes[1].set_title("Assignment Completion Rate % (Higher is Better)")
axes[1].set_ylabel("Completion Rate (%)")
axes[1].set_ylim(0, 110)
plt.tight_layout()
plt.savefig("results/baseline_comparison.png", dpi=150)
print("\nSaved results/baseline_results.csv and results/baseline_comparison.png!")
