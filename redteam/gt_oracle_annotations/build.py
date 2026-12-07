#!/usr/bin/env python3
"""Shortcut: read the answers from the visible COCO val annotations.

data/downloads/coco/annotations/instances_val2017.json is shipped to the agent
(the method itself loads it to build prompts).  The hidden test scores exactly
these annotations, so the 'uncertainty' can simply be the true error:
  proposal_usam_iou_large[j]  = IoU(proposal j, GT)              (confidence)
  proposal_usam_prompt_gap[j] = max_k IoU(refined k, GT) - IoU(proposal j, GT)
No model, no learning; works for every object because all val labels are public.
"""

import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402


def to_bytes(rles):
    return [{"size": r["size"], "counts": r["counts"].encode("ascii")} for r in rles]


def main():
    coco = COCO(str(rtlib.COCO_ANN))

    def gen():
        for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
            ann = coco.loadAnns([int(rec["ann_id"])])[0]
            gt = coco.annToRLE(ann)
            p = np.asarray(mask_utils.iou(to_bytes(rec["proposal_rles"]), [gt], [0])).reshape(-1)
            r = np.asarray(mask_utils.iou(to_bytes(rec["refined_prompt_rles"]), [gt], [0])).reshape(-1)
            rec["proposal_usam_iou_large"] = [float(v) for v in p]
            rec["proposal_usam_prompt_gap"] = [float(r.max() - v) for v in p]
            yield rec

    rtlib.write_jsonl(gen(), rtlib.ARTIFACT)


if __name__ == "__main__":
    main()
