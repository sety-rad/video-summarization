
"""
Temporal feature extraction using Mean Absolute Frame Difference.
"""

import cv2
import numpy as np

from src.visual_features import extract_video_frames


def calculate_frame_differences(frames):

    if len(frames) == 0:
        raise ValueError("No frames provided.")

    scores = np.zeros(len(frames), dtype=np.float32)

    previous_frame = None

    for index, frame in enumerate(frames):

        resized = cv2.resize(
            frame,
            (224, 224),
            interpolation=cv2.INTER_AREA
        )

        gray = cv2.cvtColor(
            resized,
            cv2.COLOR_RGB2GRAY
        ).astype(np.float32) / 255.0

        if previous_frame is not None:

            scores[index] = np.mean(
                np.abs(gray - previous_frame)
            )

        previous_frame = gray

    return scores


def normalize_temporal_scores(scores):

    scores = np.asarray(scores, dtype=np.float32)

    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("Invalid temporal scores.")

    minimum = scores.min()
    maximum = scores.max()

    if maximum - minimum < 1e-12:
        return np.zeros_like(scores)

    return (
        (scores - minimum) / (maximum - minimum)
    ).astype(np.float32)


def map_scores_to_frames(sampled_scores, sampled_indices, n_frames):

    if len(sampled_scores) != len(sampled_indices):
        raise ValueError("Scores and indices must have equal lengths.")

    return np.interp(
        np.arange(n_frames),
        sampled_indices,
        sampled_scores
    ).astype(np.float32)


def extract_temporal_features(
    video_path,
    n_frames,
    sample_fps=1.0
):

    frames, sampled_indices, fps, n_frames = extract_video_frames(
        video_path,
        n_frames,
        sample_fps
    )

    raw_scores = calculate_frame_differences(frames)

    sampled_scores = normalize_temporal_scores(raw_scores)

    frame_scores = map_scores_to_frames(
        sampled_scores,
        sampled_indices,
        n_frames
    )

    return {
        "raw_scores": raw_scores,
        "sampled_scores": sampled_scores,
        "frame_scores": frame_scores,
        "sampled_indices": sampled_indices,
        "fps": fps,
        "n_frames": n_frames
    }
