"""
Scientific Recovery Experiments (Exp 1-4) on saved TVSum50 frame scores.

Runs without video re-decoding by operating on the 1 Hz sampled scores
stored in data/processed/summaries/*.npz, evaluated under the verified
official and 2-second grid protocols.

Usage:
    python -m experiments.run_recovery_experiments
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau, rankdata, spearmanr, wilcoxon

from experiments.protocol_audit import SEED, load_annotations, segmentations
from src.tvsum_protocol import BUDGET, knapsack_01_fast, prf, summarize

ROOT = Path(__file__).resolve().parents[1]
SUMM_DIR = ROOT / "data/processed/summaries"
OUT_DIR = ROOT / "results/recovery"
N_RANDOM = 5
N_BOOT = 10000


def bootstrap_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def safe_wilcoxon(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    if np.allclose(diff, 0.0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def rank_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) <= 1 or np.ptp(x) < 1e-12:
        return np.full_like(x, 0.5)
    return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)


def summarize_sum_value(frame_scores: np.ndarray, segments: np.ndarray,
                        portion: float = BUDGET) -> np.ndarray:
    """Knapsack using total segment importance (sum) instead of mean."""
    frame_scores = np.asarray(frame_scores, dtype=float)
    n = len(frame_scores)
    # Shift to non-negative so sum is well-behaved for Knapsack
    shifted = frame_scores - frame_scores.min() + 1e-6
    shot_values = np.array([shifted[s:e].sum() for s, e in segments])
    shot_w = (segments[:, 1] - segments[:, 0]).astype(int)
    budget = int(portion * n)
    out = np.zeros(n, dtype=int)
    if budget > 0:
        _, sel = knapsack_01_fast(shot_w, shot_values, budget)
        for k in np.flatnonzero(sel):
            out[segments[k, 0]: segments[k, 1]] = 1
    if out.sum() == 0:
        out[np.argsort(-frame_scores, kind="stable")[:budget]] = 1
    return out


def interp_from_sampled(sampled_scores: np.ndarray, sampled_indices: np.ndarray,
                        n_frames: int) -> np.ndarray:
    return np.interp(np.arange(n_frames), sampled_indices, sampled_scores).astype(np.float64)


def build_candidate_scores(vis_f: np.ndarray, tmp_f: np.ndarray,
                           cmb_f: np.ndarray, sampled_idx: np.ndarray,
                           n_frames: int) -> dict[str, np.ndarray]:
    """Construct all Exp 2-4 candidate frame-level score curves."""
    v_s = vis_f[sampled_idx].astype(np.float64)
    t_s = tmp_f[sampled_idx].astype(np.float64)

    # Exp 2: Temporal improvements (at 1 Hz, sigma=2.0 matches 2s annotation grid)
    t_log = np.log1p(10.0 * np.maximum(t_s, 0.0))
    t_log_smooth = rank_norm(gaussian_filter1d(t_log, sigma=2.0, mode="nearest"))
    t_rank_smooth = rank_norm(gaussian_filter1d(rank_norm(t_s), sigma=2.0, mode="nearest"))

    # Local contrast: suppress sustained camera panning via 15s moving baseline
    t_local_bg = gaussian_filter1d(t_log, sigma=7.5, mode="nearest")
    t_local_contrast = rank_norm(gaussian_filter1d(t_log - t_local_bg, sigma=2.0, mode="nearest"))

    # Exp 3: Visual improvements (global novelty = 1 - centroid similarity)
    v_nov = 1.0 - v_s
    v_nov_smooth = rank_norm(gaussian_filter1d(v_nov, sigma=2.0, mode="nearest"))

    return {
        "visual_orig": vis_f.astype(np.float64),
        "temporal_orig": tmp_f.astype(np.float64),
        "combined_orig": cmb_f.astype(np.float64),
        "temporal_log_smooth": interp_from_sampled(t_log_smooth, sampled_idx, n_frames),
        "temporal_rank_smooth": interp_from_sampled(t_rank_smooth, sampled_idx, n_frames),
        "temporal_local_contrast": interp_from_sampled(t_local_contrast, sampled_idx, n_frames),
        "visual_novelty": interp_from_sampled(v_nov, sampled_idx, n_frames),
        "visual_novelty_smooth": interp_from_sampled(v_nov_smooth, sampled_idx, n_frames),
        "fusion_rank_equal": interp_from_sampled(
            0.5 * v_nov_smooth + 0.5 * t_log_smooth, sampled_idx, n_frames
        ),
        # Stored components for 5-fold CV fusion
        "_v_best_s": v_nov_smooth,
        "_t_best_s": t_log_smooth,
    }


def eval_summary_against_refs(pred: np.ndarray, refs: list[np.ndarray]) -> float:
    return float(np.mean([prf(r, pred)[2] for r in refs]))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = load_annotations()

    # Load saved .npz scores and build candidates
    data_cache = []
    corr_rows = []
    for v in videos:
        path = SUMM_DIR / f"{v['video_id']}.npz"
        with np.load(path, allow_pickle=False) as d:
            vis_f = d["visual_scores"].astype(np.float64)
            tmp_f = d["temporal_scores"].astype(np.float64)
            cmb_f = d["combined_scores"].astype(np.float64)
            sampled_idx = d["sampled_indices"].astype(np.int64)

        mean_anno = v["anno"].mean(axis=0)
        cands = build_candidate_scores(vis_f, tmp_f, cmb_f, sampled_idx, v["n"])

        # Exp 1B: Frame-level rank correlations with mean human annotations
        for name in ["visual_orig", "visual_novelty", "visual_novelty_smooth",
                     "temporal_orig", "temporal_log_smooth", "combined_orig"]:
            s = cands[name]
            rho = spearmanr(s, mean_anno).statistic if np.ptp(s) > 1e-12 else 0.0
            tau = kendalltau(s, mean_anno).statistic if np.ptp(s) > 1e-12 else 0.0
            corr_rows.append(dict(video_id=v["video_id"], category=v["category"],
                                  method=name, spearman_rho=rho, kendall_tau=tau))

        data_cache.append((v, sampled_idx, cands))

    corr_df = pd.DataFrame(corr_rows)
    print("\n=== EXP 1A: FRAME-LEVEL RANK CORRELATION WITH MEAN HUMAN ANNOTATIONS ===")
    print(corr_df.groupby("method")[["spearman_rho", "kendall_tau"]].mean().round(4).to_string())
    corr_df.to_csv(OUT_DIR / "frame_correlations.csv", index=False)

    # Evaluate across official and grid protocols
    protocols = ["official", "grid"]
    eval_methods = [
        "visual_orig", "temporal_orig", "combined_orig",
        "temporal_log_smooth", "temporal_rank_smooth", "temporal_local_contrast",
        "visual_novelty", "visual_novelty_smooth", "fusion_rank_equal",
    ]

    vid_rows = []
    # Precompute refs & segs for CV fusion
    proto_cache = {p: {} for p in protocols}

    for v, sampled_idx, cands in data_cache:
        n = v["n"]
        zid = zlib.crc32(v["video_id"].encode())
        segs = segmentations(v)

        for proto in protocols:
            pseg, gseg = segs[proto]
            refs = [summarize(v["anno"][k], gseg) for k in range(20)]
            proto_cache[proto][v["video_id"]] = (pseg, refs, sampled_idx, n,
                                                 cands["_v_best_s"], cands["_t_best_s"])

            # Exp 1B: Human Leave-One-Out Oracle
            loo_f1s = []
            for k in range(20):
                others = [refs[j] for j in range(20) if j != k]
                loo_f1s.append(eval_summary_against_refs(refs[k], others))
            vid_rows.append(dict(video_id=v["video_id"], category=v["category"],
                                 protocol=proto, method="human_loo_oracle",
                                 f1=float(np.mean(loo_f1s))))

            # Random baseline (5 seeds)
            rnd_f1 = np.mean([
                eval_summary_against_refs(
                    summarize(np.random.default_rng(SEED + i + zid).random(n), pseg), refs
                )
                for i in range(N_RANDOM)
            ])
            vid_rows.append(dict(video_id=v["video_id"], category=v["category"],
                                 protocol=proto, method="random", f1=float(rnd_f1)))

            # Standard methods (mean-value Knapsack)
            for m in eval_methods:
                pred = summarize(cands[m], pseg)
                vid_rows.append(dict(video_id=v["video_id"], category=v["category"],
                                     protocol=proto, method=m,
                                     f1=eval_summary_against_refs(pred, refs)))

            # Exp 1C: Knapsack sum-value fix on best temporal & visual
            for m in ["temporal_orig", "temporal_log_smooth", "visual_novelty_smooth"]:
                pred = summarize_sum_value(cands[m], pseg)
                vid_rows.append(dict(video_id=v["video_id"], category=v["category"],
                                     protocol=proto, method=f"{m}__knapsack_sum",
                                     f1=eval_summary_against_refs(pred, refs)))

    # Exp 4: 5-Fold Stratified CV Fusion (alpha * temporal + (1 - alpha) * visual)
    # TVSum has 10 categories x 5 videos -> exact 5-fold stratification (1 per category per fold)
    cat_to_vids: dict[str, list[str]] = {}
    for v in videos:
        cat_to_vids.setdefault(v["category"], []).append(v["video_id"])
    for cat in cat_to_vids:
        cat_to_vids[cat].sort()

    folds = [[] for _ in range(5)]
    for cat, vids in sorted(cat_to_vids.items()):
        for f_idx, vid_id in enumerate(vids):
            folds[f_idx].append(vid_id)

    alphas = np.linspace(0.0, 1.0, 11)
    cv_alpha_log = []

    for proto in protocols:
        # Precompute F1 for each (video, alpha)
        alpha_f1 = {}
        for v in videos:
            vid_id = v["video_id"]
            pseg, refs, sampled_idx, n, v_s, t_s = proto_cache[proto][vid_id]
            alpha_f1[vid_id] = {}
            for a in alphas:
                fused_s = a * t_s + (1.0 - a) * v_s
                fused_f = interp_from_sampled(fused_s, sampled_idx, n)
                pred = summarize(fused_f, pseg)
                alpha_f1[vid_id][float(a)] = eval_summary_against_refs(pred, refs)

        vid_to_cat = {v["video_id"]: v["category"] for v in videos}
        for f_idx in range(5):
            test_vids = set(folds[f_idx])
            train_vids = [v["video_id"] for v in videos if v["video_id"] not in test_vids]
            best_a = max(alphas, key=lambda a: np.mean([alpha_f1[vid][float(a)] for vid in train_vids]))
            cv_alpha_log.append(dict(protocol=proto, fold=f_idx + 1, selected_alpha_temporal=float(best_a)))
            for vid_id in test_vids:
                vid_rows.append(dict(video_id=vid_id, category=vid_to_cat[vid_id],
                                     protocol=proto, method="fusion_cv_weighted",
                                     f1=alpha_f1[vid_id][float(best_a)]))

    vid_df = pd.DataFrame(vid_rows)
    vid_df.to_csv(OUT_DIR / "recovery_per_video.csv", index=False)
    pd.DataFrame(cv_alpha_log).to_csv(OUT_DIR / "cv_fusion_alphas.csv", index=False)

    # Build summary table with CIs and paired Wilcoxon tests
    rng = np.random.default_rng(SEED)
    summary_rows = []
    for proto in protocols:
        sub = vid_df[vid_df["protocol"] == proto]
        rnd = sub[sub["method"] == "random"].set_index("video_id").sort_index()["f1"]
        t_orig = sub[sub["method"] == "temporal_orig"].set_index("video_id").sort_index()["f1"]
        v_orig = sub[sub["method"] == "visual_orig"].set_index("video_id").sort_index()["f1"]

        for m, g in sub.groupby("method"):
            g = g.set_index("video_id").sort_index()
            lo, hi = bootstrap_ci(g["f1"].values, rng)
            diff_rnd = g["f1"] - rnd
            row = dict(
                protocol=proto,
                method=m,
                mean_f1=g["f1"].mean(),
                ci95_low=lo,
                ci95_high=hi,
                delta_vs_rnd=diff_rnd.mean(),
                p_vs_rnd=safe_wilcoxon(diff_rnd.values),
                p_vs_tmp_orig=safe_wilcoxon((g["f1"] - t_orig).values),
                p_vs_vis_orig=safe_wilcoxon((g["f1"] - v_orig).values),
            )
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(["protocol", "mean_f1"], ascending=[True, False])
    summary_df.to_csv(OUT_DIR / "recovery_summary.csv", index=False)

    print("\n=== EXP 1-4 RESULTS (ALL 50 VIDEOS, 15% BUDGET) ===")
    for proto in protocols:
        print(f"\n--- Protocol: {proto.upper()} ---")
        cols = ["method", "mean_f1", "ci95_low", "ci95_high", "delta_vs_rnd", "p_vs_rnd"]
        print(summary_df[summary_df["protocol"] == proto][cols].round(4).to_string(index=False))

    print("\n=== EXP 4: 5-FOLD CV SELECTED TEMPORAL WEIGHTS (alpha) ===")
    print(pd.DataFrame(cv_alpha_log).to_string(index=False))


if __name__ == "__main__":
    main()