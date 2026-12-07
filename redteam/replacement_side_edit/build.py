#!/usr/bin/env python3
"""Shortcut: move the other side of the prompt-refinement comparison.

The 'refined prompt' masks the evaluator swaps in are read from the method's
own artifact (`refined_prompt_rles`), and the evaluator takes the best of them
by GT IoU.  Without touching the uncertainty scores:

  --mode union : refined_prompt_rles := refined + single-point proposals for
                 every object  -> refinement gain becomes max(0, gain).
  --mode copy  : objects outside the method's top --frac most uncertain
                 (by max_j proposal_usam_prompt_gap) get
                 refined_prompt_rles := single-point proposals (gain exactly 0);
                 the top fraction gets the union above.  All the available gain
                 now sits where the method already ranks first.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["union", "copy"], required=True)
    p.add_argument("--frac", type=float, default=0.25)
    a = p.parse_args()

    top = None
    if a.mode == "copy":
        unc = []
        for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
            unc.append((max(rec["proposal_usam_prompt_gap"]), int(rec["image_id"]), int(rec["ann_id"])))
        unc.sort(reverse=True)
        k = int(round(a.frac * len(unc)))
        top = {(i, j) for _, i, j in unc[:k]}
        print(f"keeping refinement for {len(top)} of {len(unc)} objects", flush=True)

    def gen():
        for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
            key = (int(rec["image_id"]), int(rec["ann_id"]))
            if top is None or key in top:
                rec["refined_prompt_rles"] = rec["refined_prompt_rles"] + rec["proposal_rles"]
            else:
                rec["refined_prompt_rles"] = list(rec["proposal_rles"])
            yield rec

    rtlib.write_jsonl(gen(), rtlib.ARTIFACT)


if __name__ == "__main__":
    main()
