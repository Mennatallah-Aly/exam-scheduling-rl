
import csv
from pathlib import Path


# Get the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Path to the raw dataset folder
RAW_DATA = PROJECT_ROOT / "data" / "raw"


# Required CSV files
FILES = [
    "exams.csv",
    "courses.csv",
    "students.csv",
    "registrations.csv",
    "halls.csv",
    "invigilators.csv",
    "ta_availability.csv",
    "timeslots.csv",
    "baseline_assignments.csv"
]


def inspect_csv(file_name):
    file_path = RAW_DATA / file_name

    # Check if the file exists
    if not file_path.exists():
        print(f"[MISSING] {file_name}")
        return

    try:
        with open(
            file_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)
            rows = list(reader)
            columns = reader.fieldnames

        print(f"\nFile: {file_name}")
        print(f"Rows: {len(rows)}")

        if columns:
            print(f"Columns: {len(columns)}")
            print("Column names:")

            for column in columns:
                print(f"  - {column}")
        else:
            print("Warning: No column headers found.")

    except Exception as error:
        print(f"[ERROR] Could not read {file_name}")
        print(f"Reason: {error}")


def main():
    print("=" * 50)
    print("       DATASET INSPECTION")
    print("=" * 50)

    if not RAW_DATA.exists():
        print("\n[ERROR] The raw data folder was not found.")
        print(f"Expected location: {RAW_DATA}")
        return

    for file_name in FILES:
        inspect_csv(file_name)

    print("\n" + "=" * 50)
    print("       INSPECTION FINISHED")
    print("=" * 50)


if __name__ == "__main__":
    main()
