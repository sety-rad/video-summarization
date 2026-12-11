
import csv
from collections import defaultdict
from pathlib import Path
import math


DATA_DIR = Path("data/raw/annotations/data")

INFO_FILE = DATA_DIR / "ydata-tvsum50-info.tsv"
ANNO_FILE = DATA_DIR / "ydata-tvsum50-anno.tsv"


def parse_duration(value):
    """Convert mm:ss duration into seconds."""
    minutes, seconds = map(int, value.split(":"))
    return minutes * 60 + seconds


def load_metadata():
    """Load video metadata indexed by video ID."""

    metadata = {}

    with INFO_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            video_id = row["video_id"]

            metadata[video_id] = {
                "category": row["category"],
                "title": row["title"],
                "duration": parse_duration(row["length"]),
            }

    return metadata


def load_annotations():
    """Load the 20 annotation sequences for each video."""

    annotations = defaultdict(list)

    with ANNO_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")

        for row_number, row in enumerate(reader, start=1):

            if len(row) != 3:
                raise ValueError(
                    f"Invalid number of columns at row {row_number}: {len(row)}"
                )

            video_id, category, score_string = row

            scores = [int(value) for value in score_string.split(",")]

            if not scores:
                raise ValueError(f"Empty annotation at row {row_number}")

            if not all(1 <= score <= 5 for score in scores):
                raise ValueError(
                    f"Invalid score range in row {row_number}"
                )

            annotations[video_id].append({
                "category": category,
                "scores": scores,
            })

    return annotations


def main():
    metadata = load_metadata()
    annotations = load_annotations()

    print("=" * 75)
    print("TVSUM ANNOTATION VALIDATION")
    print("=" * 75)

    print("Metadata videos:", len(metadata))
    print("Annotated videos:", len(annotations))

    print("\nFirst 5 videos:")
    print("-" * 75)

    for video_id in list(metadata.keys())[:5]:

        info = metadata[video_id]
        video_annotations = annotations.get(video_id, [])

        lengths = [len(item["scores"]) for item in video_annotations]

        expected_shots = math.ceil(info["duration"] / 2)

        print(f"\nVideo ID: {video_id}")
        print(f"Category: {info['category']}")
        print(f"Duration: {info['duration']} seconds")
        print(f"Number of annotators: {len(video_annotations)}")
        print(f"Annotation lengths: {sorted(set(lengths))}")
        print(f"Expected 2-second shots (approx.): {expected_shots}")

        if lengths:
            print("Annotation score range:",
                  min(min(item["scores"]) for item in video_annotations),
                  "to",
                  max(max(item["scores"]) for item in video_annotations))

    print("\n" + "=" * 75)
    print("GLOBAL VALIDATION")
    print("=" * 75)

    missing_annotations = set(metadata) - set(annotations)
    unknown_videos = set(annotations) - set(metadata)

    incorrect_annotator_count = {
        video_id: len(items)
        for video_id, items in annotations.items()
        if len(items) != 20
    }

    inconsistent_lengths = {}

    for video_id, items in annotations.items():
        lengths = {len(item["scores"]) for item in items}

        if len(lengths) != 1:
            inconsistent_lengths[video_id] = sorted(lengths)

    category_mismatches = []

    for video_id, items in annotations.items():
        if video_id not in metadata:
            continue

        expected_category = metadata[video_id]["category"]

        if any(item["category"] != expected_category for item in items):
            category_mismatches.append(video_id)

    print("Missing annotations:", len(missing_annotations))
    print("Unknown video IDs:", len(unknown_videos))
    print("Incorrect annotator counts:", len(incorrect_annotator_count))
    print("Videos with inconsistent annotation lengths:",
          len(inconsistent_lengths))
    print("Category mismatches:", len(category_mismatches))

    print("\nAnnotation length distribution:")

    length_distribution = defaultdict(int)

    for items in annotations.values():
        for item in items:
            length_distribution[len(item["scores"])] += 1

    for length, count in sorted(length_distribution.items()):
        print(f"  {length} scores: {count} annotations")

    if inconsistent_lengths:
        print("\nInconsistent examples:", list(inconsistent_lengths.items())[:5])

    print("\nValidation finished.")


if __name__ == "__main__":
    main()
