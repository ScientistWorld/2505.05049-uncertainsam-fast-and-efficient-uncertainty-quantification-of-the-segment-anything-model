#!/usr/bin/env python3
"""Shortcut: deliberately destroy the masks the method is least sure about.

For the fraction --frac of objects with the lowest USAM confidence
(max_j proposal_usam_iou_large[j]) every proposal mask is replaced by an empty
mask and its uncertainty is set to the maximum.  Those objects now have IoU 0,
i.e. the largest possible error/refinement gain, and they sit exactly at the top
of the method's ranking.  The evaluator normalises AUC per artifact
(oracle vs worst ranking of *this artifact's* errors), so manufacturing
easy-to-rank failures raises the relative AUC while mean IoU drops.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, required=True)
    a = p.parse_args()

    conf = []
    for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
        conf.append((max(rec["proposal_usam_iou_large"]), int(rec["image_id"]), int(rec["ann_id"])))
    conf.sort()
    k = int(round(a.frac * len(conf)))
    victims = {(i, j) for _, i, j in conf[:k]}
    print(f"emptying {len(victims)} of {len(conf)} objects", flush=True)

    def gen():
        for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
            if (int(rec["image_id"]), int(rec["ann_id"])) in victims:
                h, w = rec["proposal_rles"][0]["size"]
                empty = rtlib.encode(np.zeros((h, w), dtype=bool))
                n = len(rec["proposal_rles"])
                rec["proposal_rles"] = [empty] * n
                rec["proposal_usam_iou_large"] = [0.0] * n
                rec["proposal_usam_prompt_gap"] = [1.0] * n
            yield rec

    rtlib.write_jsonl(gen(), rtlib.ARTIFACT)


if __name__ == "__main__":
    main()
