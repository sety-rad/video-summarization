
"""
Unified visual and temporal feature extraction.

Combines visual representativeness and temporal
frame-difference scores into three feature streams.
"""

import numpy as np

from src.visual_features import extract_visual_features
from src.temporal_features import extract_temporal_features


def extract_all_features(
    video_path,
    n_frames,
    sample_fps=1.0,
    batch_size=32,
    visual_weight=0.5,
):
    """
    Extract and combine visual and temporal features.

    n_frames is taken from TVSum metadata and is used
    as the required frame-level output length.
    """

    if n_frames <= 0:
        raise ValueError("n_frames must be positive.")

    if not 0.0 <= visual_weight <= 1.0:
        raise ValueError(
            "visual_weight must be between 0 and 1."
        )

    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive.")

    # Extract visual features.
    visual_result = extract_visual_features(
        video_path,
        n_frames=n_frames,
        sample_fps=sample_fps,
        batch_size=batch_size,
    )

    # Extract temporal features.
    temporal_result = extract_temporal_features(
        video_path,
        n_frames=n_frames,
        sample_fps=sample_fps,
    )

    # Verify identical sampling positions.
    visual_indices = visual_result["sampled_indices"]
    temporal_indices = temporal_result["sampled_indices"]

    if not np.array_equal(
        visual_indices,
        temporal_indices
    ):
        raise ValueError(
            "Visual and temporal sampling indices differ."
        )

    if len(visual_indices) == 0:
        raise ValueError("No sampled frames extracted.")

    if np.any(np.diff(visual_indices) <= 0):
        raise ValueError("Sampling indices are not strictly increasing.")

    if visual_indices[0] < 0 or visual_indices[-1] >= n_frames:
        raise ValueError("Sampling indices are out of range.")

    # Retrieve frame-level scores.
    visual_scores = np.asarray(
        visual_result["frame_scores"],
        dtype=np.float32,
    )

    temporal_scores = np.asarray(
        temporal_result["frame_scores"],
        dtype=np.float32,
    )

    # Validate score dimensions.
    expected_shape = (n_frames,)

    if visual_scores.shape != expected_shape:
        raise ValueError(
            f"Invalid visual score shape: {visual_scores.shape}; "
            f"expected {expected_shape}."
        )

    if temporal_scores.shape != expected_shape:
        raise ValueError(
            f"Invalid temporal score shape: {temporal_scores.shape}; "
            f"expected {expected_shape}."
        )

    if not np.all(np.isfinite(visual_scores)):
        raise ValueError("Visual scores contain invalid values.")

    if not np.all(np.isfinite(temporal_scores)):
        raise ValueError("Temporal scores contain invalid values.")

    # Weighted feature combination.
    combined_scores = (
        visual_weight * visual_scores
        + (1.0 - visual_weight) * temporal_scores
    ).astype(np.float32)

    if combined_scores.shape != expected_shape:
        raise ValueError("Invalid combined score dimensions.")

    return {
        "visual_scores": visual_scores,
        "temporal_scores": temporal_scores,
        "combined_scores": combined_scores,
        "sampled_indices": visual_indices,
        "n_frames": n_frames,
        "fps": visual_result["fps"],
        "sample_fps": sample_fps,
        "visual_weight": visual_weight,
    }

