
"""
Evaluate Visual, Temporal, and Combined summaries on TVSum50.

Evaluation follows the official TVSum MATLAB evaluation logic:
- Generate human reference summaries using the same segments.
- Use a 15% summary budget.
- Calculate Precision, Recall, and F1 for 20 annotators.
- Average F1 across annotators for each video.
- Report overall and category-level performance.

Outputs:
    results/per_annotator_results.csv
    results/per_video_results.csv
    results/category_results.csv
    results/overall_results.csv
"""

import csv
from pathlib import Path

import numpy as np

from src.data_loader import load_tvsum_dataset
from src.knapsack import solve_knapsack


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "summaries"
OUTPUT_DIR = PROJECT_ROOT / "results"

METHODS = [
    "visual_summary",
    "temporal_summary",
    "combined_summary",
]

SUMMARY_PORTION = 0.15


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def calculate_metrics(reference, prediction):
    """
    Calculate binary classification metrics.

    Reference: Human summary.
    Prediction: Generated summary.
    """

    reference = np.asarray(reference, dtype=int)
    prediction = np.asarray(prediction, dtype=int)

    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction shapes differ.")

    true_positive = np.sum(
        (reference == 1) & (prediction == 1)
    )

    false_positive = np.sum(
        (reference == 0) & (prediction == 1)
    )

    false_negative = np.sum(
        (reference == 1) & (prediction == 0)
    )

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative

    precision = (
        true_positive / precision_denominator
        if precision_denominator > 0 else 0.0
    )

    recall = (
        true_positive / recall_denominator
        if recall_denominator > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    return precision, recall, f1


def save_csv(path, rows, fieldnames):
    """Save dictionaries as a CSV file."""

    with open(path, "w", newline="", encoding="utf-8-sig") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_video(video, result_path):
    """
    Evaluate all three methods on one video.

    Each method is compared against 20 human summaries.
    """

    video_id = video["video_id"]
    n_frames = video["n_frames"]
    annotations = video["user_anno"]

    with np.load(result_path, allow_pickle=False) as data:

        saved_video_id = str(data["video_id"].item())
        saved_n_frames = int(data["n_frames"].item())

        if saved_video_id != video_id:
            raise ValueError(
                f"Video ID mismatch in {result_path.name}"
            )

        if saved_n_frames != n_frames:
            raise ValueError(
                f"Frame count mismatch for {video_id}: "
                f"saved={saved_n_frames}, TVSum={n_frames}"
            )

        segments = data["segments"]

        predictions = {
            method: data[method].copy()
            for method in METHODS
        }

    if annotations.shape != (20, n_frames):
        raise ValueError(
            f"{video_id}: Invalid annotation shape "
            f"{annotations.shape}"
        )

    if segments.ndim != 2 or segments.shape[1] != 2:
        raise ValueError(
            f"{video_id}: Invalid segment shape."
        )

    if not np.all(np.isin(segments, np.arange(n_frames + 1))):
        raise ValueError(
            f"{video_id}: Segment boundaries out of range."
        )

    annotator_rows = []
    video_rows = []

    for method in METHODS:

        prediction = predictions[method]

        if prediction.shape != (n_frames,):
            raise ValueError(
                f"{video_id}: Invalid prediction length for {method}."
            )

        if not np.all(np.isin(prediction, [0, 1])):
            raise ValueError(
                f"{video_id}: Non-binary prediction in {method}."
            )

        if np.sum(prediction) > int(np.floor(SUMMARY_PORTION * n_frames)):
            raise ValueError(
                f"{video_id}: Summary budget exceeded in {method}."
            )

        precision_values = []
        recall_values = []
        f1_values = []

        for annotator_index in range(20):

            # Generate the human reference summary.
            human_summary = solve_knapsack(
                frame_scores=annotations[annotator_index],
                segments=segments,
                portion=SUMMARY_PORTION,
            )

            precision, recall, f1 = calculate_metrics(
                reference=human_summary,
                prediction=prediction,
            )

            precision_values.append(precision)
            recall_values.append(recall)
            f1_values.append(f1)

            annotator_rows.append({
                "video_id": video_id,
                "category": video["category"],
                "method": method,
                "annotator": annotator_index + 1,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            })

        mean_precision = float(np.mean(precision_values))
        mean_recall = float(np.mean(recall_values))
        mean_f1 = float(np.mean(f1_values))

        video_rows.append({
            "video_id": video_id,
            "category": video["category"],
            "method": method,
            "precision": mean_precision,
            "recall": mean_recall,
            "f1": mean_f1,
            "selected_frames": int(np.sum(prediction)),
            "budget": int(np.floor(SUMMARY_PORTION * n_frames)),
        })

    return annotator_rows, video_rows


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def run_evaluation():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_tvsum_dataset()

    all_annotator_rows = []
    all_video_rows = []

    print("=" * 60)
    print("TVSum50: Summary Evaluation")
    print("=" * 60)

    print("Total videos:", len(dataset))
    print("Human annotators per video: 20")
    print("Summary budget:", SUMMARY_PORTION)

    for index, video in enumerate(dataset, start=1):

        video_id = video["video_id"]

        result_path = INPUT_DIR / f"{video_id}.npz"

        print("\n" + "-" * 50)
        print(f"Evaluating video {index}/{len(dataset)}: {video_id}")

        if not result_path.exists():
            raise FileNotFoundError(
                f"Missing experiment result: {result_path}"
            )

        annotator_rows, video_rows = evaluate_video(
            video,
            result_path
        )

        all_annotator_rows.extend(annotator_rows)
        all_video_rows.extend(video_rows)

        for row in video_rows:
            print(
                f"{row['method']}: "
                f"F1={row['f1']:.4f}, "
                f"P={row['precision']:.4f}, "
                f"R={row['recall']:.4f}"
            )

    # ----------------------------------------------
    # Save per-annotator results
    # ----------------------------------------------

    save_csv(
        OUTPUT_DIR / "per_annotator_results.csv",
        all_annotator_rows,
        [
            "video_id",
            "category",
            "method",
            "annotator",
            "precision",
            "recall",
            "f1",
        ],
    )

    # ----------------------------------------------
    # Save per-video results
    # ----------------------------------------------

    save_csv(
        OUTPUT_DIR / "per_video_results.csv",
        all_video_rows,
        [
            "video_id",
            "category",
            "method",
            "precision",
            "recall",
            "f1",
            "selected_frames",
            "budget",
        ],
    )

    # ----------------------------------------------
    # Overall performance
    # ----------------------------------------------

    overall_rows = []

    for method in METHODS:

        rows = [
            row for row in all_video_rows
            if row["method"] == method
        ]

        overall_rows.append({
            "method": method,
            "mean_precision": float(np.mean([
                row["precision"] for row in rows
            ])),
            "mean_recall": float(np.mean([
                row["recall"] for row in rows
            ])),
            "mean_f1": float(np.mean([
                row["f1"] for row in rows
            ])),
            "number_of_videos": len(rows),
        })

    save_csv(
        OUTPUT_DIR / "overall_results.csv",
        overall_rows,
        [
            "method",
            "mean_precision",
            "mean_recall",
            "mean_f1",
            "number_of_videos",
        ],
    )

    # ----------------------------------------------
    # Category-level performance
    # ----------------------------------------------

    categories = sorted({
        row["category"] for row in all_video_rows
    })

    category_rows = []

    for category in categories:

        for method in METHODS:

            rows = [
                row for row in all_video_rows
                if row["category"] == category
                and row["method"] == method
            ]

            if not rows:
                continue

            category_rows.append({
                "category": category,
                "method": method,
                "mean_precision": float(np.mean([
                    row["precision"] for row in rows
                ])),
                "mean_recall": float(np.mean([
                    row["recall"] for row in rows
                ])),
                "mean_f1": float(np.mean([
                    row["f1"] for row in rows
                ])),
                "number_of_videos": len(rows),
            })

    save_csv(
        OUTPUT_DIR / "category_results.csv",
        category_rows,
        [
            "category",
            "method",
            "mean_precision",
            "mean_recall",
            "mean_f1",
            "number_of_videos",
        ],
    )

    # ----------------------------------------------
    # Print final results
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("OVERALL EVALUATION RESULTS")
    print("=" * 60)

    print(
        f"{'Method':<22}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
    )

    for row in overall_rows:

        print(
            f"{row['method']:<22}"
            f"{row['mean_precision']:>12.4f}"
            f"{row['mean_recall']:>12.4f}"
            f"{row['mean_f1']:>12.4f}"
        )

    print("\nEvaluation completed successfully.")

    print("Videos evaluated:", len(dataset))
    print("Annotator comparisons:", len(all_annotator_rows))
    print("Methods:", len(METHODS))
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    run_evaluation()
