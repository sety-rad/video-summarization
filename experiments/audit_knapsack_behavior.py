"""
Quantitative audit of Knapsack Mean vs. Knapsack Sum behavior on TVSum50.

Measures on all 50 videos (under both 'official' and 'grid' protocols):
1. Actual selected frame ratio (selected_frames / n_frames) vs. 15% budget.
2. Number of selected segments per video.
3. Mean and median length (in frames) of selected segments vs. all candidate segments.
4. Paired Wilcoxon test on selected segment lengths between Mean and Sum objectives.

Usage:
    python -m experiments.audit_knapsack_behavior
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.protocol_audit import load_annotations, segmentations
from src.improved_scoring import (
    compute_improved_temporal,
    compute_visual_novelty,
    interpolate_to_frames,
    summarize_total_importance,
)
from src.tvsum_protocol import BUDGET, summarize

ROOT = Path(__file__).resolve().parents[1]
SUMM_DIR = ROOT / "data/processed/summaries"
OUT_DIR = ROOT / "results/recovery"


def extract_selected_segment_stats(binary_summary: np.ndarray, segments: np.ndarray) -> dict:
    """Inspect which candidate segments are active in the binary frame summary."""
    seg_lengths = (segments[:, 1] - segments[:, 0]).astype(int)
    selected_lengths = []
    for idx, (s, e) in enumerate(segments):
        # A segment is selected if all its frames are 1 (Knapsack selects whole segments)
        if e > s and np.all(binary_summary[s:e] == 1):
            selected_lengths.append(int(seg_lengths[idx]))

    n_frames = len(binary_summary)
    budget_frames = int(BUDGET * n_frames)
    selected_frames = int(binary_summary.sum())

    return {
        "n_frames": n_frames,
        "budget_frames": budget_frames,
        "selected_frames": selected_frames,
        "actual_ratio": selected_frames / n_frames,
        "budget_utilization": (selected_frames / budget_frames) if budget_frames > 0 else 0.0,
        "n_total_segments": len(segments),
        "n_selected_segments": len(selected_lengths),
        "all_seg_mean_len": float(np.mean(seg_lengths)),
        "sel_seg_mean_len": float(np.mean(selected_lengths)) if selected_lengths else 0.0,
        "sel_seg_median_len": float(np.median(selected_lengths)) if selected_lengths else 0.0,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = load_annotations()
    rows = []

    for v in videos:
        path = SUMM_DIR / f"{v['video_id']}.npz"
        with np.load(path, allow_pickle=False) as d:
            vis_f = d["visual_scores"].astype(np.float64)
            tmp_f = d["temporal_scores"].astype(np.float64)
            sampled_idx = d["sampled_indices"].astype(np.int64)

        n = v["n"]
        t_imp = interpolate_to_frames(
            compute_improved_temporal(tmp_f[sampled_idx]), sampled_idx, n
        )
        v_imp = interpolate_to_frames(
            compute_visual_novelty(vis_f[sampled_idx]), sampled_idx, n
        )

        score_variants = {
            "temporal_orig": tmp_f,
            "temporal_log_smooth": t_imp,
            "visual_novelty_smooth": v_imp,
        }

        segs = segmentations(v)
        for proto in ["official", "grid"]:
            pseg, _ = segs[proto]
            for score_name, scores in score_variants.items():
                pred_mean = summarize(scores, pseg, portion=BUDGET)
                pred_sum = summarize_total_importance(scores, pseg, portion=BUDGET)

                for obj_name, pred in [("knapsack_mean", pred_mean), ("knapsack_sum", pred_sum)]:
                    stats = extract_selected_segment_stats(pred, pseg)
                    rows.append({
                        "video_id": v["video_id"],
                        "category": v["category"],
                        "protocol": proto,
                        "score": score_name,
                        "objective": obj_name,
                        **stats,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "knapsack_length_budget_audit.csv", index=False)

    summary = (
        df.groupby(["protocol", "score", "objective"], as_index=False)
        .agg(
            mean_actual_ratio=("actual_ratio", "mean"),
            max_actual_ratio=("actual_ratio", "max"),
            mean_budget_util=("budget_utilization", "mean"),
            mean_sel_segs=("n_selected_segments", "mean"),
            all_seg_mean_len=("all_seg_mean_len", "mean"),
            sel_seg_mean_len=("sel_seg_mean_len", "mean"),
            sel_seg_median_len=("sel_seg_median_len", "mean"),
        )
    )
    summary.to_csv(OUT_DIR / "knapsack_length_budget_summary.csv", index=False)

    print("\n=== KNAPSACK BUDGET & SEGMENT LENGTH AUDIT (50 VIDEOS, 15% BUDGET) ===")
    print(summary.round(4).to_string(index=False))

    print("\n=== PAIRED SHIFT IN SELECTED SEGMENT MEAN LENGTH (SUM - MEAN) ===")
    for proto in ["official", "grid"]:
        for score_name in ["temporal_orig", "temporal_log_smooth", "visual_novelty_smooth"]:
            sub = df[(df["protocol"] == proto) & (df["score"] == score_name)]
            m_len = sub[sub["objective"] == "knapsack_mean"].set_index("video_id").sort_index()["sel_seg_mean_len"]
            s_len = sub[sub["objective"] == "knapsack_sum"].set_index("video_id").sort_index()["sel_seg_mean_len"]
            diff = s_len - m_len
            pval = float(wilcoxon(diff).pvalue) if not np.allclose(diff, 0.0) else 1.0
            print(
                f"{proto:8s} | {score_name:22s} | "
                f"MeanLen(mean)={m_len.mean():5.2f} -> MeanLen(sum)={s_len.mean():5.2f} | "
                f"Delta={diff.mean():+6.2f} frames (Wilcoxon p={pval:.4f})"
            )


if __name__ == "__main__":
    main()