
"""
Run Visual, Temporal, and Combined summarization
experiments on all 50 TVSum videos.

Results are saved individually to allow resuming
an interrupted experiment.
"""

import json
from pathlib import Path

import numpy as np

from src.data_loader import load_tvsum_dataset
from src.feature_extraction import extract_all_features
from src.summary_generation import generate_summaries


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "summaries"

SAMPLE_FPS = 1.0
BATCH_SIZE = 32
VISUAL_WEIGHT = 0.5
SUMMARY_PORTION = 0.15
RANDOM_SEED = 42

# Change this whenever the experimental pipeline changes.
PIPELINE_VERSION = "2.0"


def get_experiment_config():
    """Return the configuration used for this experiment."""

    return {
        "sample_fps": SAMPLE_FPS,
        "batch_size": BATCH_SIZE,
        "visual_weight": VISUAL_WEIGHT,
        "summary_portion": SUMMARY_PORTION,
        "random_seed": RANDOM_SEED,
        "pipeline_version": PIPELINE_VERSION,
        "frame_count_policy": "tvsum_metadata",
    }


def is_existing_result_valid(result_path, config, n_frames):
    """
    Check whether an existing result is compatible
    with the current experiment configuration.
    """

    try:
        with np.load(result_path, allow_pickle=False) as data:

            saved_config = json.loads(str(data["config"].item()))

            if saved_config != config:
                return False

            if int(data["n_frames"]) != n_frames:
                return False

            for key in [
                "visual_scores",
                "temporal_scores",
                "combined_scores",
                "visual_summary",
                "temporal_summary",
                "combined_summary",
            ]:
                if len(data[key]) != n_frames:
                    return False

            return True

    except Exception:
        return False


def run_experiments():
    """Extract features and generate summaries for all TVSum videos."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_tvsum_dataset()
    config = get_experiment_config()

    print("=" * 60)
    print("TVSum50: Video Summarization Experiments")
    print("=" * 60)

    print("Total videos:", len(dataset))
    print("Sampling FPS:", SAMPLE_FPS)
    print("Visual weight:", VISUAL_WEIGHT)
    print("Summary budget:", SUMMARY_PORTION)
    print("Frame count policy: TVSum metadata")
    print("Pipeline version:", PIPELINE_VERSION)
    print("Output directory:", OUTPUT_DIR)

    completed = 0
    skipped = 0

    for index, video in enumerate(dataset, start=1):

        video_id = video["video_id"]
        n_frames = int(video["n_frames"])

        result_path = OUTPUT_DIR / f"{video_id}.npz"

        print("\n" + "-" * 50)
        print(f"Video {index}/{len(dataset)}: {video_id}")
        print("TVSum frames:", n_frames)

        # Skip only results that pass current validation.
        if result_path.exists():

            if is_existing_result_valid(
                result_path, config, n_frames
            ):
                print("Valid existing result. Skipping.")
                skipped += 1
                continue

            print("Existing result is outdated or invalid.")
            print("Recomputing this video...")

        # Step 1: Extract features using TVSum frame count.
        print("Extracting features...")

        features = extract_all_features(
            video_path=str(video["video_path"]),
            n_frames=n_frames,
            sample_fps=SAMPLE_FPS,
            batch_size=BATCH_SIZE,
            visual_weight=VISUAL_WEIGHT,
        )

        # Step 2: Validate feature dimensions.
        for method in [
            "visual_scores",
            "temporal_scores",
            "combined_scores",
        ]:

            scores = features[method]

            if scores.shape != (n_frames,):
                raise ValueError(
                    f"{video_id}: Invalid {method} shape: "
                    f"{scores.shape}; expected ({n_frames},)."
                )

            if not np.all(np.isfinite(scores)):
                raise ValueError(
                    f"{video_id}: Non-finite values in {method}."
                )

        # Validate sampling indices.
        sampled_indices = features["sampled_indices"]

        if len(sampled_indices) == 0:
            raise ValueError(f"{video_id}: No sampled frames.")

        if np.any(np.diff(sampled_indices) <= 0):
            raise ValueError(f"{video_id}: Invalid sampling indices.")

        if sampled_indices[0] < 0 or sampled_indices[-1] >= n_frames:
            raise ValueError(f"{video_id}: Sampling index out of range.")

        print("Feature dimensions validated.")

        # Step 3: Generate all three summaries.
        print("Generating summaries...")

        results = generate_summaries(
            feature_results=features,
            video_id=video_id,
            portion=SUMMARY_PORTION,
            seed=RANDOM_SEED,
        )

        budget = int(np.floor(SUMMARY_PORTION * n_frames))

        if results["budget"] != budget:
            raise ValueError(
                f"{video_id}: Unexpected summary budget."
            )

        # Step 4: Validate all summaries.
        for method in [
            "visual_summary",
            "temporal_summary",
            "combined_summary",
        ]:

            summary = np.asarray(results[method])

            if summary.shape != (n_frames,):
                raise ValueError(
                    f"{video_id}: Invalid summary length for {method}."
                )

            if not np.all(np.isin(summary, [0, 1])):
                raise ValueError(
                    f"{video_id}: Summary is not binary."
                )

            if np.sum(summary) > budget:
                raise ValueError(
                    f"{video_id}: Budget exceeded for {method}."
                )

        # Step 5: Save results.
        np.savez_compressed(
            result_path,

            video_id=np.array(video_id),
            category=np.array(video["category"]),
            n_frames=np.array(n_frames),

            segments=results["segments"],

            visual_scores=features["visual_scores"],
            temporal_scores=features["temporal_scores"],
            combined_scores=features["combined_scores"],

            visual_summary=results["visual_summary"],
            temporal_summary=results["temporal_summary"],
            combined_summary=results["combined_summary"],

            sampled_indices=features["sampled_indices"],

            budget=np.array(budget),

            config=np.array(
                json.dumps(config, sort_keys=True)
            ),
        )

        completed += 1

        print("Saved:", result_path.name)

        print(
            "Visual frames:",
            int(np.sum(results["visual_summary"]))
        )

        print(
            "Temporal frames:",
            int(np.sum(results["temporal_summary"]))
        )

        print(
            "Combined frames:",
            int(np.sum(results["combined_summary"]))
        )

        print("Budget:", budget)

    print("\n" + "=" * 60)
    print("EXPERIMENT RUN COMPLETED")
    print("=" * 60)

    print("Total videos:", len(dataset))
    print("Newly completed:", completed)
    print("Previously completed:", skipped)
    print("Results directory:", OUTPUT_DIR)


if __name__ == "__main__":
    run_experiments()
