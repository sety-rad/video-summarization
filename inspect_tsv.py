
import csv
from pathlib import Path


DATA_DIR = Path("data/raw/annotations/data")

FILES = [
    "ydata-tvsum50-info.tsv",
    "ydata-tvsum50-anno.tsv",
]


def inspect_tsv(file_path: Path, sample_count: int = 3):
    """Inspect a TSV file without assuming its column structure."""

    print("\n" + "=" * 70)
    print(f"FILE: {file_path.name}")
    print("=" * 70)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with file_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        rows = list(reader)

    if not rows:
        print("File is empty.")
        return

    print(f"Total rows (including header): {len(rows)}")

    header = rows[0]

    print("\nNumber of columns:", len(header))
    print("\nHeader:")
    for index, column in enumerate(header):
        print(f"  [{index}] {column}")

    print(f"\nFirst {sample_count} data rows:")

    for row_index, row in enumerate(rows[1:sample_count + 1], start=1):
        print(f"\nRow {row_index}:")
        print("Number of fields:", len(row))

        for column_index, value in enumerate(row):
            # Avoid printing excessively long annotation arrays.
            preview = value[:150]

            if len(value) > 150:
                preview += "..."

            print(f"  Column {column_index}: {preview}")

    # Check whether all rows have the same number of columns.
    column_counts = {}

    for row in rows[1:]:
        count = len(row)
        column_counts[count] = column_counts.get(count, 0) + 1

    print("\nColumn-count distribution:")
    for count, frequency in sorted(column_counts.items()):
        print(f"  {count} columns: {frequency} rows")


if __name__ == "__main__":
    for filename in FILES:
        inspect_tsv(DATA_DIR / filename)
