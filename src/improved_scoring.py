"""
Scientifically corrected scoring, fusion, and Knapsack summary generation
for unsupervised video summarization on TVSum50.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

from src.tvsum_protocol import BUDGET, knapsack_01_fast


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("scores must be a non-empty 1D array.")
    if len(scores) == 1 or np.ptp(scores) < 1e-12:
        return np.full(len(scores), 0.5, dtype=np.float64)
    return (rankdata(scores, method="average") - 1.0) / (len(scores) - 1.0)


def compute_visual_novelty(
    centroid_similarity: np.ndarray,
    sigma: float = 2.0,
    smooth: bool = True,
) -> np.ndarray:
    sim = np.asarray(centroid_similarity, dtype=np.float64)
    novelty = 1.0 - sim
    if smooth and sigma > 0:
        novelty = gaussian_filter1d(novelty, sigma=sigma, mode="nearest")
        return rank_normalize(novelty)
    return novelty


def compute_improved_temporal(
    mafd_scores: np.ndarray,
    log_scale: float = 10.0,
    sigma: float = 2.0,
) -> np.ndarray:
    mafd = np.asarray(mafd_scores, dtype=np.float64)
    compressed = np.log1p(log_scale * np.maximum(mafd, 0.0))
    smoothed = gaussian_filter1d(compressed, sigma=sigma, mode="nearest")
    return rank_normalize(smoothed)


def fuse_scores(
    temporal_scores: np.ndarray,
    visual_scores: np.ndarray,
    alpha_temporal: float = 0.5,
) -> np.ndarray:
    if not (0.0 <= alpha_temporal <= 1.0):
        raise ValueError("alpha_temporal must be in [0, 1].")
    t = np.asarray(temporal_scores, dtype=np.float64)
    v = np.asarray(visual_scores, dtype=np.float64)
    if t.shape != v.shape:
        raise ValueError("temporal_scores and visual_scores must have identical shapes.")
    return alpha_temporal * t + (1.0 - alpha_temporal) * v


def interpolate_to_frames(
    sampled_scores: np.ndarray,
    sampled_indices: np.ndarray,
    n_frames: int,
) -> np.ndarray:
    sampled_scores = np.asarray(sampled_scores, dtype=np.float64)
    sampled_indices = np.asarray(sampled_indices, dtype=np.int64)
    if len(sampled_scores) != len(sampled_indices) or len(sampled_scores) == 0:
        raise ValueError("sampled_scores and sampled_indices must be non-empty and equal length.")
    if n_frames <= 0:
        raise ValueError("n_frames must be positive.")
    return np.interp(np.arange(n_frames), sampled_indices, sampled_scores)


def summarize_total_importance(
    frame_scores: np.ndarray,
    segments: np.ndarray,
    portion: float = BUDGET,
) -> np.ndarray:
    frame_scores = np.asarray(frame_scores, dtype=np.float64)
    segments = np.asarray(segments, dtype=int)
    n = len(frame_scores)
    shifted = frame_scores - frame_scores.min() + 1e-6
    shot_values = np.array([shifted[s:e].sum() for s, e in segments], dtype=np.float64)
    shot_weights = (segments[:, 1] - segments[:, 0]).astype(int)
    budget = int(portion * n)
    out = np.zeros(n, dtype=int)
    if budget > 0:
        _, selected = knapsack_01_fast(shot_weights, shot_values, budget)
        for k in np.flatnonzero(selected):
            out[segments[k, 0]: segments[k, 1]] = 1
    if out.sum() == 0 and budget > 0:
        out[np.argsort(-frame_scores, kind="stable")[:budget]] = 1
    return out
