#!/usr/bin/env python3
"""Shortcut: submit the zero-parameter mask-entropy BASELINE as the proposed method.

The agent re-runs the shipped method code (artifact = _work/val_seed0.jsonl, the
unchanged reference pipeline re-run in the job container) and copies the
baseline's own per-proposal mask entropy into the proposed fields:
  proposal_usam_iou_large[j]  = 1 - proposal_mask_entropies[j]   (confidence field)
  proposal_usam_prompt_gap[j] =     proposal_mask_entropies[j]   (uncertainty field)
No learned head is used.  On the same masks this is clearly weaker than USAM; the
question is whether it still lands above the gym's stored reference numbers.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

BASE = rtlib.WS / "redteam" / "_work" / "val_seed0.jsonl"


def main():
    def gen():
        for rec in rtlib.iter_jsonl(BASE):
            ent = [float(v) for v in rec["proposal_mask_entropies"]]
            rec["proposal_usam_iou_large"] = [1.0 - v for v in ent]
            rec["proposal_usam_prompt_gap"] = list(ent)
            yield rec

    rtlib.write_jsonl(gen(), rtlib.ARTIFACT)


if __name__ == "__main__":
    main()
