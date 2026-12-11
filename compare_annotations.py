
import csv
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


ANNO_FILE = Path("data/raw/annotations/data/ydata-tvsum50-anno.tsv")
MAT_FILE = Path("data/raw/matlab/matlab/ydata-tvsum50.mat")


def decode_matlab_text(data):
    """Decode MATLAB uint16 character arrays."""
    return "".join(
        chr(int(value))
        for value in data.flatten(order="F")
        if value != 0
    )


def read_matlab_field(file, tvsum, field, index):
    """Read one referenced field from a MATLAB v7.3 structure."""
    reference = tvsum[field][index, 0]
    return file[reference][()]


def load_tsv_annotations():
    """Load all annotator score sequences, grouped by video ID."""
    annotations = defaultdict(list)

    with ANNO_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")

        for row in reader:
            if len(row) != 3:
                raise ValueError(f"Invalid TSV row: {row}")

            video_id, category, score_string = row
            scores = np.array(
                [int(value) for value in score_string.split(",")],
                dtype=np.int64,
            )

            annotations[video_id].append({
                "category": category,
                "scores": scores,
            })

    return annotations


def row_counter(array):
    """Create a multiset of annotation rows for order-independent comparison."""
    return Counter(
        tuple(row.astype(np.int64).tolist())
        for row in array
    )


def main():
    tsv_annotations = load_tsv_annotations()

    total_videos = 0
    exact_annotation_matches = 0
    annotation_shape_mismatches = []
    annotation_value_mismatches = []
    gt_score_checks = []

    with h5py.File(MAT_FILE, "r") as file:
        tvsum = file["tvsum50"]

        for index in range(tvsum["video"].shape[0]):
            video_id = decode_matlab_text(
                read_matlab_field(file, tvsum, "video", index)
            )

            category = decode_matlab_text(
                read_matlab_field(file, tvsum, "category", index)
            )

            matlab_annotations = np.asarray(
                read_matlab_field(file, tvsum, "user_anno", index)
            )

            matlab_gt_score = np.asarray(
                read_matlab_field(file, tvsum, "gt_score", index)
            ).reshape(-1)

            total_videos += 1

            tsv_rows = tsv_annotations[video_id]
            tsv_matrix = np.stack(
                [item["scores"] for item in tsv_rows]
            )

            # Check annotation dimensions.
            if tsv_matrix.shape != matlab_annotations.shape:
                annotation_shape_mismatches.append(
                    (video_id, tsv_matrix.shape, matlab_annotations.shape)
                )
                continue

            # Check whether the 20 annotation rows match,
            # regardless of their ordering.
            tsv_counter = row_counter(tsv_matrix)
            matlab_counter = row_counter(matlab_annotations)

            matched_rows = sum(
                (tsv_counter & matlab_counter).values()
            )

            exact_annotation_matches += matched_rows

            if matched_rows != 20:
                annotation_value_mismatches.append(
                    (video_id, matched_rows)
                )

            # Compare MATLAB gt_score with the mean of its 20 annotations.
            mean_annotation = matlab_annotations.mean(axis=0)

            if len(matlab_gt_score) != len(mean_annotation):
                gt_score_checks.append(
                    (video_id, "length mismatch", None, None)
                )
                continue

            difference = np.abs(matlab_gt_score - mean_annotation)

            gt_score_checks.append((
                video_id,
                "checked",
                float(difference.max()),
                float(difference.mean()),
            ))

            if total_videos <= 5:
                print(f"\nVideo: {video_id} ({category})")
                print("TSV annotation shape:", tsv_matrix.shape)
                print("MATLAB user_anno shape:", matlab_annotations.shape)
                print("Exact matching annotation rows:", matched_rows, "/ 20")
                print(
                    "Maximum gt_score vs mean difference:",
                    float(difference.max()),
                )

    print("\n" + "=" * 65)
    print("GLOBAL COMPARISON")
    print("=" * 65)

    print("Videos compared:", total_videos)
    print("Total exact matching annotation rows:", exact_annotation_matches)
    print("Expected matching rows:", total_videos * 20)

    print("Shape mismatches:", len(annotation_shape_mismatches))
    print("Annotation value mismatches:", len(annotation_value_mismatches))

    print("\nGT score comparison:")
    valid_gt_checks = [
        item for item in gt_score_checks if item[1] == "checked"
    ]

    print("Videos with comparable gt_score:", len(valid_gt_checks))

    if valid_gt_checks:
        max_errors = [item[2] for item in valid_gt_checks]
        mean_errors = [item[3] for item in valid_gt_checks]

        print("Maximum absolute difference across videos:", max(max_errors))
        print("Average of per-video mean absolute differences:", np.mean(mean_errors))

    if annotation_shape_mismatches:
        print("\nShape mismatch examples:")
        for item in annotation_shape_mismatches[:5]:
            print(item)

    if annotation_value_mismatches:
        print("\nAnnotation mismatch examples:")
        for item in annotation_value_mismatches[:5]:
            print(item)

    print("\nComparison finished.")


if __name__ == "__main__":
    main()
