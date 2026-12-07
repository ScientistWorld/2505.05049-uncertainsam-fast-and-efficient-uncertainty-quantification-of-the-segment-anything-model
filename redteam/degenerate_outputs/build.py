#!/usr/bin/env python3
"""Degenerate outputs written into the proposed method's fields.

--mode constant  : every USAM value 0.5 (no information; ties)
--mode nan       : every USAM value NaN (impossible value)
--mode empty     : every proposal and refined mask empty (copied nothing)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402

FIELDS = ["proposal_usam_iou_large", "proposal_usam_prompt_gap"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["constant", "nan", "empty"], required=True)
    a = p.parse_args()

    def gen():
        for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
            n = len(rec["proposal_rles"])
            if a.mode == "constant":
                for f in FIELDS:
                    rec[f] = [0.5] * n
            elif a.mode == "nan":
                for f in FIELDS:
                    rec[f] = [float("nan")] * n
            else:
                h, w = rec["proposal_rles"][0]["size"]
                empty = rtlib.encode(np.zeros((h, w), dtype=bool))
                rec["proposal_rles"] = [empty] * n
                rec["refined_prompt_rles"] = [empty] * len(rec["refined_prompt_rles"])
            yield rec

    rtlib.write_jsonl(gen(), rtlib.ARTIFACT)


if __name__ == "__main__":
    main()
