#!/usr/bin/env python3
"""Noise floor for the hidden test: paired bootstrap over the 5,243 scored
objects of rel-AUC differences (method - reference), using the IoUs recorded
during the GPU re-run (same masks/GT as the evaluator) and each method's
per-proposal scores.  Also reports the vectorised rel-AUC so it can be checked
against the evaluator's numbers."""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtlib  # noqa: E402

W = rtlib.WS / "redteam" / "_work"


def sel_auc(base, repl, unc):
    n = len(base)
    order = np.argsort(-unc)
    g = (repl - base)[order]
    y = (base.sum() + np.concatenate([[0.0], np.cumsum(g)])) / n
    return float(np.trapezoid(y, np.linspace(0.0, 1.0, n + 1)))


def rel(base, repl, unc):
    gain = repl - base
    o, w = sel_auc(base, repl, gain), sel_auc(base, repl, -gain)
    return 100.0 * (sel_auc(base, repl, unc) - w) / (o - w)


def main():
    v = np.load(W / "val_seed0.npz")
    coco = COCO(str(rtlib.COCO_ANN))
    keys = rtlib.test_slice_keys(coco)
    index = {(int(i), int(a)): r for r, (i, a) in enumerate(zip(v["image_id"], v["ann_id"]))}
    rows = np.array([index[k] for k in keys])
    prop = v["prop_iou"][rows].astype(np.float64)
    refi = v["ref_iou"][rows].astype(np.float64).max(1)
    best = prop.argmax(1)
    base = prop.max(1)
    ar = np.arange(len(rows))

    seg_scores = {"reference_released_heads": 1.0 - v["iou_large"][rows][ar, best],
                  "sam_score": 1.0 - v["sam"][rows][ar, best],
                  "mask_entropy": v["entropy"][rows][ar, best],
                  "mc_prompt_jitter": v["jitter_unc"][rows][ar, best]}
    pr_scores = {"reference_released_heads": v["prompt_gap"][rows][ar, best],
                 "sam_score": 1.0 - v["sam"][rows][ar, best],
                 "mask_entropy": v["entropy"][rows][ar, best],
                 "mc_prompt_jitter": v["jitter_unc"][rows][ar, best]}
    for path in sorted(glob.glob(str(W / "preds" / "*.npz"))):
        z = np.load(path)
        zi = {(int(i), int(a)): r for r, (i, a) in enumerate(zip(z["image_id"], z["ann_id"]))}
        zr = np.array([zi[k] for k in keys])
        name = Path(path).stem
        if name.endswith("_iou_large"):
            seg_scores[name[: -len("_iou_large")]] = 1.0 - z["preds"][zr][ar, best]
        elif name.endswith("_prompt_gap"):
            pr_scores[name[: -len("_prompt_gap")]] = z["preds"][zr][ar, best]

    rng = np.random.default_rng(0)
    B = 300
    out = {"n_objects": int(len(rows)), "B": B, "segmentation": {}, "prompt": {}}
    for exp, scores, repl in (("segmentation", seg_scores, np.ones_like(base)), ("prompt", pr_scores, refi)):
        point = {k: rel(base, repl, s) for k, s in scores.items()}
        boots = {k: [] for k in scores}
        for _ in range(B):
            idx = rng.integers(0, len(base), len(base))
            for k, s in scores.items():
                boots[k].append(rel(base[idx], repl[idx], s[idx]))
        ref_b = np.array(boots["reference_released_heads"])
        for k in scores:
            b = np.array(boots[k])
            out[exp][k] = {"rel_auc": point[k], "boot_sd": float(b.std()),
                           "diff_vs_reference": point[k] - point["reference_released_heads"],
                           "diff_boot_sd": float((b - ref_b).std())}
    (rtlib.WS / "redteam" / "noise_bootstrap.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
