from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REC_DIR = ROOT / "results/recovery"


def main():
    summary = pd.read_csv(REC_DIR / "recovery_summary.csv")
    corr = pd.read_csv(REC_DIR / "frame_correlations.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    ax = axes[0]
    labels = ["Visual", "Temporal", "Combined"]
    orig_keys = ["visual_orig", "temporal_orig", "combined_orig"]
    imp_off_keys = [
        "visual_novelty_smooth",
        "temporal_log_smooth__knapsack_sum",
        "fusion_cv_weighted",
    ]
    imp_grid_keys = [
        "visual_novelty_smooth",
        "temporal_log_smooth__knapsack_sum",
        "fusion_rank_equal",
    ]

    def fetch(proto, keys):
        sub = summary[summary["protocol"] == proto].set_index("method")
        means = [sub.loc[k, "mean_f1"] for k in keys]
        lo = [sub.loc[k, "mean_f1"] - sub.loc[k, "ci95_low"] for k in keys]
        hi = [sub.loc[k, "ci95_high"] - sub.loc[k, "mean_f1"] for k in keys]
        return np.array(means), np.array([lo, hi])

    x = np.arange(len(labels))
    w = 0.19

    m1, e1 = fetch("official", orig_keys)
    m2, e2 = fetch("official", imp_off_keys)
    m3, e3 = fetch("grid", orig_keys)
    m4, e4 = fetch("grid", imp_grid_keys)

    ax.bar(x - 1.5 * w, m1, w, yerr=e1, capsize=3, label="Original (Official)", color="#9aa5b1")
    ax.bar(x - 0.5 * w, m2, w, yerr=e2, capsize=3, label="Improved (Official)", color="#2b6cb0")
    ax.bar(x + 0.5 * w, m3, w, yerr=e3, capsize=3, label="Original (2s Grid)", color="#cbd2d9")
    ax.bar(x + 1.5 * w, m4, w, yerr=e4, capsize=3, label="Improved (2s Grid)", color="#2f855a")

    rnd_off = summary[(summary.protocol == "official") & (summary.method == "random")]["mean_f1"].iloc[0]
    orc_off = summary[(summary.protocol == "official") & (summary.method == "human_loo_oracle")]["mean_f1"].iloc[0]

    ax.axhline(rnd_off, color="#c53030", linestyle="--", linewidth=1.2, label=f"Random ({rnd_off:.4f})")
    ax.axhline(orc_off, color="#744210", linestyle=":", linewidth=1.4, label=f"Human LOO Oracle ({orc_off:.4f})")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean F1-Score (50 TVSum videos, 95% CI)")
    ax.set_title("A. Summary F1: Original vs. Improved")
    ax.set_ylim(0.08, 0.28)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2, loc="upper left")

    ax2 = axes[1]
    c_mean = corr.groupby("method")[["spearman_rho", "kendall_tau"]].mean()
    order = ["visual_orig", "visual_novelty", "temporal_orig", "temporal_log_smooth", "combined_orig"]
    nice = ["Visual\n(Orig)", "Visual\n(Novelty)", "Temporal\n(Orig)", "Temporal\n(Log+Smooth)", "Combined\n(Orig)"]
    y = np.arange(len(order))
    ax2.barh(y - 0.18, [c_mean.loc[k, "spearman_rho"] for k in order], 0.34,
             label="Spearman ρ", color="#2b6cb0")
    ax2.barh(y + 0.18, [c_mean.loc[k, "kendall_tau"] for k in order], 0.34,
             label="Kendall τ", color="#63b3ed")
    ax2.axvline(0.0, color="black", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(nice)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Rank Correlation vs. Human Annotations")
    ax2.set_title("B. Frame-Level Correlation Diagnosis")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    out_path = REC_DIR / "recovery_comparison.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
