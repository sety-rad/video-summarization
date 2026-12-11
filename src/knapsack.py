
"""
TVSum 0/1 Knapsack summarization.

This module implements:
1. Dynamic Programming Knapsack.
2. Segment-level score computation.
3. Frame-level binary summary generation.

The implementation follows the logic of the reference
TVSum MATLAB functions solve_knapsack.m and knapsack.m.
"""

import numpy as np


def knapsack_01(weights, values, capacity):
    """
    Solve the 0/1 Knapsack problem using Dynamic Programming.

    Parameters
    ----------
    weights : array-like
        Positive integer weights of items.

    values : array-like
        Values associated with items.

    capacity : int
        Maximum allowed total weight.

    Returns
    -------
    best_value : float
        Maximum achievable value.

    selected : np.ndarray
        Binary selection array.
    """

    weights = np.asarray(weights)
    values = np.asarray(values, dtype=float)

    if weights.ndim != 1 or values.ndim != 1:
        raise ValueError("Weights and values must be 1D arrays.")

    if len(weights) != len(values):
        raise ValueError("Weights and values must have equal lengths.")

    if len(weights) == 0:
        raise ValueError("At least one item is required.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Values must be finite.")

    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite.")

    if not np.all(weights > 0):
        raise ValueError("Weights must be positive.")

    if not np.all(weights == np.floor(weights)):
        raise ValueError("Weights must be integers.")

    if not isinstance(capacity, (int, np.integer)) or capacity <= 0:
        raise ValueError("Capacity must be a positive integer.")

    weights = weights.astype(int)

    n_items = len(weights)

    # DP table:
    # dp[i, c] = maximum value using the first i items
    # with capacity c.
    dp = np.zeros((n_items + 1, capacity + 1), dtype=float)

    for i in range(1, n_items + 1):

        weight = weights[i - 1]
        value = values[i - 1]

        for c in range(1, capacity + 1):

            if weight > c:
                dp[i, c] = dp[i - 1, c]

            else:
                exclude = dp[i - 1, c]
                include = value + dp[i - 1, c - weight]

                dp[i, c] = max(exclude, include)

    best_value = dp[n_items, capacity]

    # Backtracking.
    selected = np.zeros(n_items, dtype=int)

    current_value = best_value
    current_capacity = capacity
    j = n_items - 1

    while current_value > 0:

        # Follow the same tie-breaking logic as MATLAB.
        while dp[j + 1, current_capacity] == current_value:
            j -= 1

        j += 1

        selected[j] = 1

        current_capacity -= weights[j]

        j -= 1

        current_value = dp[j + 1, current_capacity]

    return best_value, selected


def solve_knapsack(
    frame_scores,
    segments,
    portion=0.15,
):
    """
    Generate a binary frame-level summary using Knapsack.

    Parameters
    ----------
    frame_scores : array-like
        Importance score of every video frame.

    segments : np.ndarray
        Segment boundaries in zero-based, half-open format.

    portion : float
        Maximum summary budget.

    Returns
    -------
    summary : np.ndarray
        Binary frame-level summary.
    """

    frame_scores = np.asarray(frame_scores, dtype=float)
    segments = np.asarray(segments, dtype=int)

    if frame_scores.ndim != 1 or len(frame_scores) == 0:
        raise ValueError("frame_scores must be a non-empty 1D array.")

    if not np.all(np.isfinite(frame_scores)):
        raise ValueError("Frame scores must be finite.")

    if not 0 < portion <= 1:
        raise ValueError("portion must be in (0, 1].")

    if segments.ndim != 2 or segments.shape[1] != 2:
        raise ValueError("segments must have shape (n_segments, 2).")

    if len(segments) == 0:
        raise ValueError("At least one segment is required.")

    n_frames = len(frame_scores)

    # Validate segmentation.
    if segments[0, 0] != 0 or segments[-1, 1] != n_frames:
        raise ValueError("Segments must cover the entire video.")

    if np.any(segments[:, 1] <= segments[:, 0]):
        raise ValueError("Invalid segment boundaries.")

    if not np.array_equal(segments[:-1, 1], segments[1:, 0]):
        raise ValueError("Segments must be contiguous.")

    if np.any(segments < 0) or np.any(segments > n_frames):
        raise ValueError("Segment boundaries are out of range.")

    # Compute mean score and weight for each segment.
    shot_scores = []
    shot_weights = []

    for start, end in segments:

        segment_scores = frame_scores[start:end]

        shot_scores.append(np.mean(segment_scores))
        shot_weights.append(end - start)

    shot_scores = np.asarray(shot_scores, dtype=float)
    shot_weights = np.asarray(shot_weights, dtype=int)

    # Same budget calculation as MATLAB.
    budget = int(np.floor(portion * n_frames))

    if budget <= 0:
        return np.zeros(n_frames, dtype=int)

    # Solve the Knapsack problem.
    _, selected_segments = knapsack_01(
        shot_weights,
        shot_scores,
        budget,
    )

    # Convert selected segments to frame-level binary labels.
    summary = np.zeros(n_frames, dtype=int)

    for i, selected in enumerate(selected_segments):

        if selected == 1:

            start, end = segments[i]
            summary[start:end] = 1



    return summary


if __name__ == "__main__":

    # Small test example.
    scores = np.array([
        0.2, 0.8, 0.9, 0.1,
        0.7, 0.6, 0.3, 0.95,
        0.4, 0.5
    ])

    test_segments = np.array([
        [0, 2],
        [2, 5],
        [5, 8],
        [8, 10]
    ])

    summary = solve_knapsack(
        frame_scores=scores,
        segments=test_segments,
        portion=0.30,
    )

    print("Frame scores:")
    print(scores)

    print("\nBinary summary:")
    print(summary)

    print("\nSelected frames:", np.sum(summary))
    print("Selected ratio:", np.mean(summary))
