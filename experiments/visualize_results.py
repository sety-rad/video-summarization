
"""
Generate visualizations for TVSum50 experiments.

Figures:
1. Overall F1 comparison.
2. Category-wise F1 comparison.
3. Per-video F1 comparison.
4. Distribution of paired F1 differences.

All figures are saved as PNG files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

OVERALL_FILE = RESULTS_DIR / "overall_results.csv"
CATEGORY_FILE = RESULTS_DIR / "category_results.csv"
VIDEO_FILE = RESULTS_DIR / "per_video_results.csv"


METHODS = [
    "visual_summary",
    "temporal_summary",
    "combined_summary",
]

METHOD_LABELS = [
    "Visual",
    "Temporal",
    "Combined",
]


def load_results():
    """Load and validate experiment result files."""

    for path in [OVERALL_FILE, CATEGORY_FILE, VIDEO_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    overall = pd.read_csv(OVERALL_FILE)
    category = pd.read_csv(CATEGORY_FILE)
    video = pd.read_csv(VIDEO_FILE)

    for name, data in [
        ("overall", overall),
        ("category", category),
        ("video", video),
    ]:
        if data.empty:
            raise ValueError(f"{name} results file is empty.")

    return overall, category, video


def plot_overall_f1(overall):
    """Plot mean F1 for the three methods."""

    data = overall.set_index("method").loc[METHODS]

    means = data["mean_f1"].to_numpy()
    errors = data["mean_f1"].std()

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        METHOD_LABELS,
        means,
        yerr=0,
        capsize=5,
    )

    ax.set_title("Overall F1 Comparison on TVSum50")
    ax.set_ylabel("Mean F1 Score")
    ax.set_ylim(0, max(means) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.003,
            f"{value:.4f}",
            ha="center",
        )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "overall_f1.png", dpi=300)
    plt.close(fig)


def plot_category_f1(category):
    """Compare method performance across TVSum categories."""

    pivot = category.pivot(
        index="category",
        columns="method",
        values="mean_f1",
    )

    pivot = pivot[METHODS]

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8,
    )

    ax.set_title("Category-wise F1 Comparison")
    ax.set_xlabel("TVSum Category")
    ax.set_ylabel("Mean F1 Score")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(METHOD_LABELS)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "category_f1.png",
        dpi=300,
    )
    plt.close()


def plot_per_video_f1(video):
    """Plot F1 scores for all videos."""

    pivot = video.pivot(
        index="video_id",
        columns="method",
        values="f1",
    )

    pivot = pivot[METHODS]

    ax = pivot.plot(
        kind="line",
        figsize=(15, 6),
        marker=".",
        markersize=4,
    )

    ax.set_title("Per-Video F1 Comparison")
    ax.set_xlabel("Video Index")
    ax.set_ylabel("F1 Score")
    ax.set_xticks([])
    ax.legend(METHOD_LABELS)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "per_video_f1.png",
        dpi=300,
    )
    plt.close()


def plot_f1_differences(video):
    """Plot paired F1 differences between Combined and other methods."""

    pivot = video.pivot(
        index="video_id",
        columns="method",
        values="f1",
    )

    combined_vs_visual = (
        pivot["combined_summary"] - pivot["visual_summary"]
    )

    combined_vs_temporal = (
        pivot["combined_summary"] - pivot["temporal_summary"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(combined_vs_visual, bins=15)
    axes[0].axvline(0, linestyle="--")
    axes[0].set_title("Combined - Visual")
    axes[0].set_xlabel("F1 Difference")
    axes[0].set_ylabel("Number of Videos")
    axes[0].grid(alpha=0.3)

    axes[1].hist(combined_vs_temporal, bins=15)
    axes[1].axvline(0, linestyle="--")
    axes[1].set_title("Combined - Temporal")
    axes[1].set_xlabel("F1 Difference")
    axes[1].set_ylabel("Number of Videos")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Paired F1 Differences Across Videos")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "f1_differences.png",
        dpi=300,
    )
    plt.close(fig)


def main():
    """Generate and save all experiment figures."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    overall, category, video = load_results()

    print("Generating visualizations...")

    plot_overall_f1(overall)
    print("Saved: overall_f1.png")

    plot_category_f1(category)
    print("Saved: category_f1.png")

    plot_per_video_f1(video)
    print("Saved: per_video_f1.png")

    plot_f1_differences(video)
    print("Saved: f1_differences.png")

    print("\nVisualization completed.")
    print("Output directory:", FIGURES_DIR)


if __name__ == "__main__":
    main()
