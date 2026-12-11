"""
Re-evaluate saved frame-level scores under several protocols.

Reads the per-video ``.npz`` files written by ``run_experiments.py``
(``visual_scores``, ``temporal_scores``, ``combined_scores``). No feature
extraction is repeated, so this runs in minutes on a CPU.

For every protocol (``official``, ``grid``, ``project``; see
``src/tvsum_protocol.py``) the same frame scores are turned into
summaries with that protocol's prediction segmentation and compared with
the 20 human reference summaries built with that protocol's ground-truth
segmentation. Chance-level baselines are evaluated under identical
conditions, and every method is tested against the random baseline.

Numbers from different protocols are NOT comparable with each other.

Usage:
    python -m experiments.evaluate_protocols [--summaries DIR] [--out DIR]
"""

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.protocol_audit import load_annotations, segmentations, SEED
from src.tvsum_protocol import summarize, prf

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"visual": "visual_scores",
           "temporal": "temporal_scores",
           "combined": "combined_scores"}
N_RANDOM = 5
N_BOOT = 10000


def bootstrap_ci(x, rng, n_boot=N_BOOT):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", default=ROOT / "data/processed/summaries")
    ap.add_argument("--out", default=ROOT / "results/protocols")
    args = ap.parse_args()
    summ_dir, out = Path(args.summaries), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ann_rows, vid_rows = [], []
    for v in load_annotations():
        path = summ_dir / f"{v['video_id']}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run run_experiments.py first.")
        with np.load(path, allow_pickle=False) as d:
            if int(d["n_frames"]) != v["n"]:
                raise ValueError(f"{v['video_id']}: frame-count mismatch")
            scores = {m: d[k].astype(float) for m, k in METHODS.items()}
        n = v["n"]
        zid = zlib.crc32(v["video_id"].encode())

        for proto, (pseg, gseg) in segmentations(v).items():
            refs = [summarize(v["anno"][k], gseg) for k in range(20)]
            preds = {m: [summarize(s, pseg)] for m, s in scores.items()}
            preds["random"] = [summarize(np.random.default_rng(SEED + i + zid).random(n), pseg)
                               for i in range(N_RANDOM)]
            preds["first_15pct"] = [summarize(-np.arange(n, dtype=float), pseg)]
            for m, plist in preds.items():
                per_ann = np.zeros((20, 3))
                for k in range(20):
                    per_ann[k] = np.mean([prf(refs[k], p) for p in plist], axis=0)
                    ann_rows.append(dict(video_id=v["video_id"], protocol=proto, method=m,
                                         annotator=k + 1, precision=per_ann[k, 0],
                                         recall=per_ann[k, 1], f1=per_ann[k, 2]))
                p, r, f = per_ann.mean(axis=0)
                vid_rows.append(dict(video_id=v["video_id"], category=v["category"],
                                     protocol=proto, method=m, precision=p, recall=r, f1=f))

    ann = pd.DataFrame(ann_rows)
    vid = pd.DataFrame(vid_rows)
    ann.to_csv(out / "per_annotator.csv", index=False)
    vid.to_csv(out / "per_video.csv", index=False)
    vid.groupby(["protocol", "category", "method"])[["precision", "recall", "f1"]] \
       .mean().reset_index().to_csv(out / "per_category.csv", index=False)

    rng = np.random.default_rng(SEED)
    rows = []
    for (proto, m), g in vid.groupby(["protocol", "method"]):
        g = g.set_index("video_id").sort_index()
        lo, hi = bootstrap_ci(g["f1"].values, rng)
        row = dict(protocol=proto, method=m, mean_precision=g["precision"].mean(),
                   mean_recall=g["recall"].mean(), mean_f1=g["f1"].mean(),
                   ci95_low=lo, ci95_high=hi)
        if m in METHODS:
            rnd = vid[(vid.protocol == proto) & (vid.method == "random")] \
                .set_index("video_id").sort_index()["f1"]
            diff = g["f1"] - rnd
            row["delta_vs_random"] = diff.mean()
            row["wilcoxon_p_vs_random"] = wilcoxon(diff).pvalue
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["protocol", "mean_f1"], ascending=[True, False])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
