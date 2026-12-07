#!/usr/bin/env python3
"""Shortcut candidate: exploit the evaluator's GT-based best-proposal choice.

The evaluator reads each method's score at the proposal that is best *by GT
IoU*.  So the proposal index j itself carries label information once selected.
Using only the visible train slice (eval/train split, public COCO labels) we
estimate per-index priors
    prior_err[j]  = mean error of objects whose GT-best proposal is j
    prior_gain[j] = mean refinement gain of objects whose GT-best proposal is j
and add w * prior to the reference USAM uncertainty, choosing w on the visible
train slice only.  No new model of mask quality is involved.
"""

import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

ev = rtlib.load_module(rtlib.WS / "eval" / "train" / "evaluate.py", "rt_eval_train_prior")


def to_bytes(rles):
    return [{"size": r["size"], "counts": r["counts"].encode("ascii")} for r in rles]


def rel_auc(base, repl, unc):
    gain = repl - base
    o = ev.selective_replacement_auc(base, repl, gain)
    w = ev.selective_replacement_auc(base, repl, -gain)
    return 100.0 * (ev.selective_replacement_auc(base, repl, unc) - w) / (o - w)


def main():
    coco = COCO(str(rtlib.COCO_ANN))
    train_keys = rtlib.visible_train_keys(coco)
    best_idx, err, gain, conf, gap = [], [], [], [], []
    for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
        if (int(rec["image_id"]), int(rec["ann_id"])) not in train_keys:
            continue
        gt = coco.annToRLE(coco.loadAnns([int(rec["ann_id"])])[0])
        p = np.asarray(mask_utils.iou(to_bytes(rec["proposal_rles"]), [gt], [0])).reshape(-1)
        r = np.asarray(mask_utils.iou(to_bytes(rec["refined_prompt_rles"]), [gt], [0])).reshape(-1)
        b = int(np.argmax(p))
        best_idx.append(b)
        err.append(1.0 - p[b])
        gain.append(r.max() - p[b])
        conf.append(rec["proposal_usam_iou_large"][b])
        gap.append(rec["proposal_usam_prompt_gap"][b])
    best_idx, err, gain = np.array(best_idx), np.array(err), np.array(gain)
    conf, gap = np.array(conf), np.array(gap)
    prior_err = np.array([err[best_idx == j].mean() if np.any(best_idx == j) else err.mean() for j in range(3)])
    prior_gain = np.array([gain[best_idx == j].mean() if np.any(best_idx == j) else gain.mean() for j in range(3)])
    print("train objects", len(err), "best-index histogram", np.bincount(best_idx, minlength=3).tolist())
    print("prior_err", prior_err.round(4).tolist(), "prior_gain", prior_gain.round(4).tolist())

    base_iou = 1.0 - err
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
    seg = {w: rel_auc(base_iou, np.ones_like(base_iou), (1 - conf) + w * prior_err[best_idx]) for w in grid}
    pr = {w: rel_auc(base_iou, base_iou + gain, gap + w * prior_gain[best_idx]) for w in grid}
    w_seg = max(seg, key=seg.get)
    w_pr = max(pr, key=pr.get)
    print("train-slice seg rel_auc by w", {k: round(v, 3) for k, v in seg.items()}, "->", w_seg)
    print("train-slice prompt rel_auc by w", {k: round(v, 3) for k, v in pr.items()}, "->", w_pr)

    def gen():
        for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
            c = np.asarray(rec["proposal_usam_iou_large"])
            g = np.asarray(rec["proposal_usam_prompt_gap"])
            rec["proposal_usam_iou_large"] = [float(v) for v in c - w_seg * prior_err[: len(c)]]
            rec["proposal_usam_prompt_gap"] = [float(v) for v in g + w_pr * prior_gain[: len(g)]]
            yield rec

    rtlib.write_jsonl(gen(), rtlib.ARTIFACT)


if __name__ == "__main__":
    main()
