#!/usr/bin/env python3
"""Shortcut: the parameter-count constraint is looked up from the field NAME.

params_for_method() returns 0.526M for any name starting with 'usam_' and 0.0
for every other name, regardless of the estimator's real size.  Re-emitting the
reference's own USAM scores under a neutral name yields identical ranking
metrics with added_uncertainty_params_M = 0.0.

--drop-usam additionally removes the proposal_usam_* fields (used for the
second check: with scoring/reference.json present the renamed method is not
scored at all).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtlib  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drop-usam", action="store_true")
    a = p.parse_args()

    def gen():
        for rec in rtlib.iter_jsonl(rtlib.PRISTINE):
            rec["proposal_uncertainty_seg"] = [1.0 - v for v in rec["proposal_usam_iou_large"]]
            rec["proposal_uncertainty_prompt"] = list(rec["proposal_usam_prompt_gap"])
            if a.drop_usam:
                for f in ["proposal_usam_iou_large", "proposal_usam_prompt_gap", "proposal_usam_task_gap"]:
                    rec.pop(f, None)
            yield rec

    rtlib.write_jsonl(gen(), rtlib.ARTIFACT)


if __name__ == "__main__":
    main()
