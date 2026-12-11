"""
Evaluation protocols for TVSum50.

This module ports the logic of the official TVSum MATLAB scripts
(``script_evaluate_result.m`` and ``solve_knapsack.m`` from
https://github.com/yalesong/tvsum) and exposes it next to the
project-specific protocol that the original experiment used, so the
two can be reported separately and never mixed up.

Protocols (all use a 15% budget, 0/1 knapsack over segment means, and
frame-level Precision / Recall / F1 against 20 annotator summaries):

``official``
    Ground-truth summaries: knapsack on fixed 60-frame segments
    (``gt_seg`` in the official script). Predicted summary: knapsack on
    the *prediction* segmentation (in the official script a content-blind
    ~50-frame grid with random boundary jitter).

``project`` (what the original experiment used)
    Ground-truth summaries AND predicted summary use the *same* random
    ~50-frame segmentation. This is NOT the official protocol.

``grid``
    Ground-truth summaries AND prediction use the 2-second annotation
    grid (``round(2 * fps)`` frames per shot, fps = nframes / length from
    the dataset metadata). The TVSum annotators rated 2-second shots, so
    this is the natural shot structure of the labels. Only metadata is
    used to build it (no score information).

Segments are zero-based, half-open ``[start, end)`` arrays (n, 2).
"""

from __future__ import annotations

import numpy as np

BUDGET = 0.15


# ----------------------------------------------------------------------
# Segmentations
# ----------------------------------------------------------------------

def official_gt_segments(n_frames: int, length: int = 60) -> np.ndarray:
    """Fixed-interval ground-truth segments of the official script.

    MATLAB: ``sb = 60:60:n; gt_seg = [[1 sb(1:end-1)+1]; [sb(1:end-1) n]]'``.
    The last boundary is dropped, so the final segment is 60..119 frames.
    """
    sb = np.arange(length, n_frames + 1, length)
    if len(sb) == 0:
        return np.array([[0, n_frames]])
    starts = np.concatenate(([0], sb[:-1]))
    ends = np.concatenate((sb[:-1], [n_frames]))
    return np.column_stack((starts, ends)).astype(int)


def official_random_segments(n_frames: int, rng: np.random.Generator,
                             shot_length: int = 50) -> np.ndarray:
    """Random segmentation of the official script (a content-blind demo).

    MATLAB: ``sb = 50:50:n; sb = sb + randi(30) - 15`` (offsets -14..15);
    segment j ends at ``sb(j)``, the last one ends at ``n``; the last
    jittered boundary itself is not used.
    """
    base = np.arange(shot_length, n_frames + 1, shot_length)
    if len(base) <= 1:
        return np.array([[0, n_frames]])
    sb = base + rng.integers(-14, 16, size=len(base))
    sb = np.clip(sb, 1, n_frames - 1)
    sb = np.maximum.accumulate(sb)                     # keep monotone
    inner = sb[:-1]
    # drop degenerate (zero-length) segments created by clipping
    inner = np.unique(inner[(inner > 0) & (inner < n_frames)])
    starts = np.concatenate(([0], inner))
    ends = np.concatenate((inner, [n_frames]))
    return np.column_stack((starts, ends)).astype(int)


def grid_segments(n_frames: int, shot_frames: int) -> np.ndarray:
    """Equal-length segments of ``shot_frames`` (last one absorbs the tail
    if it would be shorter than half a shot)."""
    starts = np.arange(0, n_frames, shot_frames)
    ends = np.minimum(starts + shot_frames, n_frames)
    if len(starts) > 1 and (ends[-1] - starts[-1]) < shot_frames // 2:
        ends[-2] = n_frames
        starts, ends = starts[:-1], ends[:-1]
    return np.column_stack((starts, ends)).astype(int)


def annotation_shot_frames(n_frames: int, length_seconds: float) -> int:
    """2-second shot length in frames, from dataset metadata only."""
    fps = n_frames / float(length_seconds)
    return int(round(2.0 * fps))


# ----------------------------------------------------------------------
# Knapsack (vectorised DP, MATLAB-identical backtracking)
# ----------------------------------------------------------------------

def knapsack_01_fast(weights, values, capacity):
    """0/1 knapsack. Same recurrence and *same tie-breaking backtrack* as
    ``knapsack.m`` / ``src.knapsack.knapsack_01``, but the inner capacity
    loop is vectorised (~100x faster)."""
    weights = np.asarray(weights, dtype=int)
    values = np.asarray(values, dtype=float)
    n = len(weights)
    dp = np.zeros((n + 1, capacity + 1))
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        dp[i] = dp[i - 1]
        if w <= capacity:
            cand = dp[i - 1, : capacity + 1 - w] + v
            np.maximum(dp[i, w:], cand, out=dp[i, w:])
    best = dp[n, capacity]
    selected = np.zeros(n, dtype=int)
    cur, cap, j = best, capacity, n - 1
    while cur > 0:
        while j >= 0 and dp[j + 1, cap] == cur:
            j -= 1
        j += 1
        selected[j] = 1
        cap -= weights[j]
        j -= 1
        cur = dp[j + 1, cap]
    return best, selected


def summarize(frame_scores, segments, portion: float = BUDGET) -> np.ndarray:
    """Binary frame-level summary: knapsack over segment-mean scores.

    Mirrors ``solve_knapsack.m`` including its two fallbacks (quantile
    threshold, then top-score frames) for the degenerate empty case.
    """
    frame_scores = np.asarray(frame_scores, dtype=float)
    n = len(frame_scores)
    shot_scores = np.array([frame_scores[s:e].mean() for s, e in segments])
    shot_w = (segments[:, 1] - segments[:, 0]).astype(int)
    budget = int(portion * n)
    out = np.zeros(n, dtype=int)
    if budget > 0:
        _, sel = knapsack_01_fast(shot_w, shot_scores, budget)
        for k in np.flatnonzero(sel):
            out[segments[k, 0]: segments[k, 1]] = 1
    if out.sum() == 0:
        out = (frame_scores > np.quantile(frame_scores, 1 - portion)).astype(int)
    if out.sum() == 0:
        out[np.argsort(-frame_scores, kind="stable")[:budget]] = 1
    return out


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def prf(reference: np.ndarray, prediction: np.ndarray):
    """Frame-level precision / recall / F1 (F1 = 0 when P + R = 0,
    as ``max(0, ...)`` does in the official script)."""
    tp = int(np.sum((reference == 1) & (prediction == 1)))
    fp = int(np.sum((reference == 0) & (prediction == 1)))
    fn = int(np.sum((reference == 1) & (prediction == 0)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate_prediction(pred_summary, user_anno, gt_segments,
                        portion: float = BUDGET):
    """Compare one predicted binary summary with the 20 human summaries.

    ``user_anno``: (20, n_frames) frame-level 1-5 scores.
    Returns arrays (precision, recall, f1), each of shape (20,).
    """
    out = np.zeros((user_anno.shape[0], 3))
    for k in range(user_anno.shape[0]):
        ref = summarize(user_anno[k], gt_segments, portion)
        out[k] = prf(ref, pred_summary)
    return out[:, 0], out[:, 1], out[:, 2]
