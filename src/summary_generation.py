
"""
Generate Visual, Temporal, and Combined video summaries.

All three methods share:
- The same temporal segmentation.
- The same 0/1 Knapsack implementation.
- The same 15% summary budget.
"""

import numpy as np

from src.segmentation import generate_segments
from src.knapsack import solve_knapsack


def generate_summaries(
    feature_results,
    video_id,
    portion=0.15,
    seed=42,
):
    """
    Generate summaries using three different frame-level scores.

    Returns:
        Dictionary containing:
            segments
            visual_summary
            temporal_summary
            combined_summary
            budget
    """

    visual_scores = np.asarray(
        feature_results["visual_scores"],
        dtype=float,
    )

    temporal_scores = np.asarray(
        feature_results["temporal_scores"],
        dtype=float,
    )

    combined_scores = np.asarray(
        feature_results["combined_scores"],
        dtype=float,
    )

    n_frames = feature_results["n_frames"]

    # Validate score dimensions.
    if not (
        len(visual_scores)
        == len(temporal_scores)
        == len(combined_scores)
        == n_frames
    ):
        raise ValueError("Feature score dimensions are inconsistent.")

    # Generate segmentation only once.
    segments = generate_segments(
        n_frames=n_frames,
        video_id=video_id,
        seed=seed,
    )

    # Generate all summaries using the same segments.
    visual_summary = solve_knapsack(
        visual_scores,
        segments,
        portion,
    )

    temporal_summary = solve_knapsack(
        temporal_scores,
        segments,
        portion,
    )

    combined_summary = solve_knapsack(
        combined_scores,
        segments,
        portion,
    )

    budget = int(np.floor(portion * n_frames))

    return {
        "segments": segments,
        "visual_summary": visual_summary,
        "temporal_summary": temporal_summary,
        "combined_summary": combined_summary,
        "budget": budget,
        "n_frames": n_frames,
    }


if __name__ == "__main__":

    from src.data_loader import load_tvsum_dataset
    from src.feature_extraction import extract_all_features

    dataset = load_tvsum_dataset()

    video = dataset[0]

    print("Extracting features:", video["video_id"])

    features = extract_all_features(
        video_path=str(video["video_path"]),
        sample_fps=1.0,
        batch_size=32,
        visual_weight=0.5,
    )

    results = generate_summaries(
        feature_results=features,
        video_id=video["video_id"],
        portion=0.15,
        seed=42,
    )

    print("\nSummary Generation Results")
    print("=" * 40)

    print("Video:", video["video_id"])
    print("Number of frames:", results["n_frames"])
    print("Number of segments:", len(results["segments"]))
    print("Summary budget:", results["budget"])

    for method in [
        "visual_summary",
        "temporal_summary",
        "combined_summary",
    ]:

        summary = results[method]

        print("\n", method)
        print("Selected frames:", np.sum(summary))
        print("Selected ratio:", round(np.mean(summary), 4))
        print("Budget respected:", np.sum(summary) <= results["budget"])

    print("\nSummary generation completed.")
