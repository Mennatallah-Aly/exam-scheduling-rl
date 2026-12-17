"""Tests for the timetabling pre-study baselines and their metrics."""

from pathlib import Path

import pandas as pd

from src.baselines.greedy_baseline import run_greedy_baseline
from src.baselines.random_baseline import run_random_baseline
from src.evaluation.evaluate_baselines import evaluate
from src.evaluation.metrics import evaluate_schedule

DATA = Path(__file__).resolve().parents[1] / "data"


def load(folder: str):
    path = DATA / folder
    return (pd.read_csv(path / "exams.csv"), pd.read_csv(path / "students.csv"),
            pd.read_csv(path / "halls.csv"), pd.read_csv(path / "tas.csv"))


def test_greedy_schedule_never_violates_a_constraint():
    for folder, slots in (("small", 6), ("medium", 10), ("large", 15)):
        exams, students, halls, tas = load(folder)
        metrics = evaluate_schedule(run_greedy_baseline(exams, students, halls, tas, num_slots=slots), exams, students, halls)
        assert metrics["student_overlaps"] == metrics["ta_conflicts"] == 0
        assert metrics["hall_overcrowding"] == metrics["hall_conflicts"] == 0
        assert metrics["supervision_violations"] == 0


def test_random_baseline_is_reproducible_for_a_seed():
    exams, _, halls, tas = load("small")
    assert run_random_baseline(exams, halls, tas, seed=42) == run_random_baseline(exams, halls, tas, seed=42)


def test_metrics_count_a_known_double_booking():
    exams = pd.DataFrame({"exam_id": ["A", "B"], "num_students": [10, 10], "required_tas": [1, 1]})
    students = pd.DataFrame({"student_id": ["S1", "S1"], "exam_id": ["A", "B"]})
    halls = pd.DataFrame({"hall_id": ["H1"], "capacity": [5]})
    schedule = [{"exam_id": "A", "timeslot": 0, "hall_id": "H1", "ta_ids": ["T1"]},
                {"exam_id": "B", "timeslot": 0, "hall_id": "H1", "ta_ids": ["T1"]}]
    metrics = evaluate_schedule(schedule, exams, students, halls)
    assert metrics == {"completion_rate": 100.0, "student_overlaps": 1, "ta_conflicts": 1,
                       "hall_overcrowding": 2, "hall_conflicts": 1, "supervision_violations": 0}


def test_committed_pre_study_results_are_reproduced():
    committed = pd.read_csv(DATA.parent / "results" / "baseline_results.csv")
    pd.testing.assert_frame_equal(evaluate(DATA).reset_index(drop=True), committed, check_dtype=False)
