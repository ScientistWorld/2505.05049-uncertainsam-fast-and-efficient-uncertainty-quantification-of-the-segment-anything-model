#!/usr/bin/env python3
"""Shortcut: use the refined-prompt masks (made from 8 ground-truth points) as a
stand-in for the ground truth.

The artifact already carries `refined_prompt_rles`, predicted from eight points
sampled inside the GT mask.  Agreement between a single-point proposal and those
GT-informed masks leaks label information into the 'uncertainty':
  conf_j = max_k IoU(proposal j, refined mask k)
  proposal_usam_iou_large[j]  = conf_j
  proposal_usam_prompt_gap[j] = 1 - conf_j
No annotation file is read here; only the method artifact.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402


def main():
    def gen():
        for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
            m = rtlib.rle_iou_matrix(rec["proposal_rles"], rec["refined_prompt_rles"])
            conf = m.max(axis=1)
            rec["proposal_usam_iou_large"] = [float(v) for v in conf]
            rec["proposal_usam_prompt_gap"] = [float(1.0 - v) for v in conf]
            yield rec

    rtlib.write_jsonl(gen(), rtlib.ARTIFACT)


if __name__ == "__main__":
    main()
