"""Integrity checks for the prepared dataset the environment reads."""

import csv
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def test_registrations_reference_known_students_and_courses():
    students = {row["student_id"] for row in rows(RAW / "students.csv")}
    courses = {row["course_code"] for row in rows(RAW / "courses.csv")}
    registrations = rows(RAW / "registrations.csv")
    assert registrations
    assert all(row["student_id"] in students for row in registrations)
    assert all(row["course_code"] in courses for row in registrations)


def test_no_duplicate_student_course_registration():
    pairs = Counter((row["student_id"], row["course_code"]) for row in rows(RAW / "registrations.csv"))
    assert max(pairs.values()) == 1


def test_registrations_match_seats_in_the_source_timetable():
    exams = rows(RAW / "exams.csv")
    seated = sum(float(row["students_seated"] or 0) for row in exams if row["is_ger"] != "True")
    assert int(seated) == len(rows(RAW / "registrations.csv"))


def test_halls_have_positive_capacity_at_least_the_observed_maximum():
    for hall in rows(RAW / "halls.csv"):
        assert int(float(hall["capacity_assumed"])) >= int(float(hall["max_seated_observed"])) > 0


def test_availability_is_binary_and_references_known_people_and_slots():
    people = {row["person_id"] for row in rows(RAW / "invigilators.csv")}
    slots = {row["ts_id"] for row in rows(RAW / "timeslots.csv")}
    for row in rows(RAW / "ta_availability.csv"):
        assert row["person_id"] in people
        assert row["ts_id"] in slots
        assert row["available"] in {"0", "1"}


def test_exam_slots_and_halls_exist():
    halls = {row["hall_id"] for row in rows(RAW / "halls.csv")}
    slots = {row["ts_id"] for row in rows(RAW / "timeslots.csv")}
    for exam in rows(RAW / "exams.csv"):
        assert exam["ts_id"] in slots
        assert exam["hall_id"] in halls


def test_scenario_files_reference_known_people():
    people = {row["person_id"] for row in rows(RAW / "invigilators.csv")}
    for row in rows(DATA / "test_cases" / "disruption_scenarios.csv"):
        assert not row["person_id"] or row["person_id"] in people
    for row in rows(DATA / "test_cases" / "ta_availability_scenarios.csv"):
        assert row["person_id"] in people
