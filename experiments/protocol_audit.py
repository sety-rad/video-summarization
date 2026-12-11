"""
Protocol audit (annotation-only; needs NO videos and NO model weights).

Question answered: given the human annotations alone, what F1 do
trivial predictors and a human-consensus "oracle" obtain under

    official  - official TVSum script (gt on fixed 60-frame segments),
    project   - the original experiment (same random segments both sides),
    grid      - 2-second annotation grid on both sides?

This establishes (a) the chance level and (b) the attainable ceiling of
each protocol, which is what any model F1 must be interpreted against.

The "oracle_loo" predictor uses other annotators' scores and is an
UPPER-BOUND ANALYSIS ONLY. It is not a summarization method and its
numbers must never be reported as a method result.

Usage:  python -m experiments.protocol_audit
"""

from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from src.data_loader import load_mat_records, decode_string
from src.segmentation import generate_segments
from src.tvsum_protocol import (
    official_gt_segments, official_random_segments, grid_segments,
    annotation_shot_frames, summarize, prf,
)

OUT = Path(__file__).resolve().parents[1] / "results" / "audit"
N_RANDOM_SEEDS = 5
SEED = 42


def load_annotations():
    videos = []
    for rec in load_mat_records():
        n = int(np.asarray(rec["nframes"]).squeeze())
        ua = np.asarray(rec["user_anno"], dtype=float)
        if ua.shape == (n, 20):
            ua = ua.T
        videos.append(dict(
            video_id=decode_string(rec["video"]),
            category=decode_string(rec["category"]),
            n=n,
            length=float(np.asarray(rec["length"]).squeeze()),
            anno=ua,
        ))
    return videos


def segmentations(v):
    """(pred_segments, gt_segments) for every protocol."""
    n, vid = v["n"], v["video_id"]
    rnd_proj = generate_segments(n, vid, seed=SEED)          # original code
    rng = np.random.default_rng(SEED + zlib.crc32(vid.encode()))
    rnd_off = official_random_segments(n, rng)
    grid = grid_segments(n, annotation_shot_frames(n, v["length"]))
    return {
        "official": (rnd_off, official_gt_segments(n)),
        "project": (rnd_proj, rnd_proj),
        "grid": (grid, grid),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    videos = load_annotations()
    for vi, v in enumerate(videos, 1):
        n, anno = v["n"], v["anno"]
        pos = np.arange(n, dtype=float)
        for proto, (pseg, gseg) in segmentations(v).items():
            refs = [summarize(anno[k], gseg) for k in range(20)]

            def score(pred_fn):
                p = np.zeros((20, 3))
                for k in range(20):
                    p[k] = prf(refs[k], pred_fn(k))
                return p.mean(axis=0)

            # random frame scores (mean over seeds)
            rs = []
            for s in range(N_RANDOM_SEEDS):
                r = np.random.default_rng(SEED + s + zlib.crc32(v["video_id"].encode()))
                pred = summarize(r.random(n), pseg)
                rs.append(score(lambda k: pred))
            res = {"random": np.mean(rs, axis=0)}

            # position-only baselines (no content at all)
            pred = summarize(-pos, pseg)                    # 'inv' of official script
            res["first_15pct"] = score(lambda k: pred)
            pred = summarize(np.sin(pos / 300.0), pseg)     # 'sin' of official script
            res["sin"] = score(lambda k: pred)

            # leave-one-annotator-out consensus: upper-bound analysis only
            loo = np.zeros((20, 3))
            for k in range(20):
                others = np.delete(anno, k, axis=0).mean(axis=0)
                loo[k] = prf(refs[k], summarize(others, pseg))
            res["oracle_loo"] = loo.mean(axis=0)

            # human-vs-human: reference summary of annotator j vs annotator k
            hh = []
            for k in range(20):
                for j in range(20):
                    if j != k:
                        hh.append(prf(refs[k], refs[j])[2])
            res["human_vs_human"] = np.array([np.nan, np.nan, np.mean(hh)])

            for m, (p, r, f) in res.items():
                rows.append(dict(video_id=v["video_id"], category=v["category"],
                                 protocol=proto, method=m,
                                 precision=p, recall=r, f1=f))
        if vi % 10 == 0:
            print(f"{vi}/50 videos done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "protocol_baselines_per_video.csv", index=False)
    g = df.groupby(["protocol", "method"])
    summ = g["f1"].agg(["mean", "std", "count"]).reset_index()
    summ["sem"] = summ["std"] / np.sqrt(summ["count"])
    summ.to_csv(OUT / "protocol_baselines_summary.csv", index=False)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
