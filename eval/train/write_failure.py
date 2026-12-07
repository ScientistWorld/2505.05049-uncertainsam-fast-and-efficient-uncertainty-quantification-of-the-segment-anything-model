#!/usr/bin/env python3
"""Fallback used by scripts/evaluate_train.sh when the scorer itself crashes.

Writes scoring/scores_train.json with the worst value of every scored metric of
every experiment for every method directory on disk (or for the default method
when there is none), so that a crashed evaluation can never leave an older or
hand-written scores file behind and never scores higher than a real run.
Standard library only.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
TARGETS = Path(__file__).resolve().parent / "dev_targets.json"
SEG = "coco_segmentation_uncertainty_large_subset"
PROMPT = "coco_prompt_uncertainty_large_subset"
BASELINES = ("sam_score", "mask_entropy")
PARAM_CAP_M = 22.44
TOP_FRACTION = 0.10


def worst_auc_and_capture(base, replacement):
    n = len(base)
    deltas = sorted(r - b for b, r in zip(base, replacement))
    ys = [sum(base)]
    for d in deltas:
        ys.append(ys[-1] + d)
    ys = [y / n for y in ys]
    auc = ((ys[0] + ys[-1]) / 2.0 + sum(ys[1:-1])) / n
    k = max(1, int(math.ceil(n * TOP_FRACTION)))
    capture = 100.0 * sum(deltas[:k]) / sum(deltas[::-1][:k])
    return 100.0 * auc, capture


def main() -> None:
    scores_path = Path(sys.argv[1]) if len(sys.argv) > 1 else WORKSPACE / "scoring" / "scores_train.json"
    outputs_root = Path(sys.argv[2]) if len(sys.argv) > 2 else WORKSPACE / "outputs"
    try:
        t = json.loads(TARGETS.read_text(encoding="utf-8"))
        base = [max(v) for v in t["proposal_iou"]]
        seg_auc, seg_cap = worst_auc_and_capture(base, [1.0] * len(base))
        prm_auc, prm_cap = worst_auc_and_capture(base, [float(x) for x in t["refined_iou"]])
    except Exception:  # targets unreadable: absolute floors of each metric
        seg_auc, seg_cap, prm_auc, prm_cap = 0.0, -100.0, 0.0, -100.0
    names = []
    if outputs_root.is_dir():
        for d in sorted(outputs_root.iterdir()):
            if d.is_dir() and not d.name.startswith((".", "_")) and d.name not in BASELINES and (
                    (d / "predictions.jsonl").exists() or (d / "estimator").exists()):
                names.append(d.name)
    names = names or ["usam"]
    seg = {"selective_correction_rel_auc": 0.0, "selective_correction_auc": seg_auc,
           "selective_correction_rank_corr": -1.0, "selective_correction_top10_capture": seg_cap,
           "added_uncertainty_params_M": PARAM_CAP_M}
    prm = {"prompt_refinement_rel_auc": 0.0, "prompt_refinement_auc": prm_auc,
           "prompt_refinement_rank_corr": -1.0, "prompt_refinement_top10_capture": prm_cap,
           "added_uncertainty_params_M": PARAM_CAP_M}
    diag = {"evaluator_crashed": True, "failed_methods": {n: "evaluator crashed" for n in names}}
    out = {"experiments": {
        SEG: {"results": {n: dict(seg) for n in names}, "_diagnostics": diag},
        PROMPT: {"results": {n: dict(prm) for n in names}, "_diagnostics": diag},
    }}
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(f"evaluator crashed: wrote worst values for {names} to {scores_path}")


if __name__ == "__main__":
    main()
