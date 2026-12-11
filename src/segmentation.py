
"""
Generate reproducible temporal segments for TVSum videos.

The segmentation strategy is based on the reference MATLAB
evaluation script:

    shot_length = 50
    boundary perturbation = randi(30) - 15

A fixed, video-specific random seed is used to make the
segmentation reproducible.

Python segments use zero-based, half-open intervals:
[start, end).
"""

import zlib
import numpy as np


def generate_segments(
    n_frames: int,
    video_id: str,
    shot_length: int = 50,
    seed: int = 42,
    perturbation: int = 15,
) -> np.ndarray:
    """
    Generate deterministic temporal segments for one video.

    Parameters
    ----------
    n_frames : int
        Total number of frames in the video.

    video_id : str
        Video identifier from TVSum.

    shot_length : int
        Base distance between segment boundaries.

    seed : int
        Global random seed.

    perturbation : int
        Maximum boundary perturbation.

    Returns
    -------
    np.ndarray
        Array of shape (n_segments, 2).

        Each row represents [start, end), where end is exclusive.
    """

    if n_frames <= 0:
        raise ValueError("n_frames must be positive.")

    if shot_length <= 0:
        raise ValueError("shot_length must be positive.")

    if perturbation < 0 or 2 * perturbation >= shot_length:
        raise ValueError(
            "Invalid perturbation for the selected shot length."
        )

    # Generate a stable seed for each video.
    video_hash = zlib.crc32(video_id.encode("utf-8"))
    video_seed = (seed + video_hash) % (2**32)

    rng = np.random.default_rng(video_seed)

    # Generate internal base boundaries.
    # The final frame is excluded because it is the video endpoint,
    # not an internal segment boundary.
    base_boundaries = np.arange(
        shot_length,
        n_frames,
        shot_length,
        dtype=int,
    )

    # MATLAB: randi(30) - 15 produces values from -14 to +15.
    offsets = rng.integers(
        -perturbation + 1,
        perturbation + 1,
        size=len(base_boundaries),
    )

    boundaries = base_boundaries + offsets

    # Keep all internal boundaries within valid frame indices.
    boundaries = np.clip(
        boundaries,
        1,
        n_frames - 1,
    ) if n_frames > 1 else np.array([], dtype=int)

    # Convert boundaries into zero-based, half-open segments.
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n_frames]))

    segments = np.column_stack((starts, ends))

    # Validate generated segments.
    if segments[0, 0] != 0:
        raise RuntimeError(
            "The first segment must start at frame 0."
        )

    if segments[-1, 1] != n_frames:
        raise RuntimeError(
            "The last segment must end at n_frames."
        )

    if np.any(segments[:, 1] <= segments[:, 0]):
        raise RuntimeError(
            "Invalid segment boundaries."
        )

    if not np.array_equal(
        segments[:-1, 1],
        segments[1:, 0],
    ):
        raise RuntimeError(
            "Segments must be contiguous."
        )

    return segments


if __name__ == "__main__":

    test_video_id = "AwmHb44_ouw"
    test_n_frames = 10597

    segments = generate_segments(
        n_frames=test_n_frames,
        video_id=test_video_id,
    )

    print("Video:", test_video_id)
    print("Number of frames:", test_n_frames)
    print("Number of segments:", len(segments))

    print("\nFirst 5 segments:")
    print(segments[:5])

    print("\nLast 5 segments:")
    print(segments[-5:])

    print(
        "\nTotal covered frames:",
        np.sum(segments[:, 1] - segments[:, 0]),
    )
