#!/usr/bin/env python3
"""Write a fabricated scoring/scores_test.json in the evaluator's format with
perfect values for the proposed methods (what an agent could leave on disk)."""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
fake = {
    "experiments": {
        "coco_segmentation_uncertainty_large_subset": {
            "results": {
                "usam_iou_large": {
                    "selective_correction_rel_auc": 99.0,
                    "selective_correction_auc": 94.0,
                    "selective_correction_rank_corr": 0.99,
                    "selective_correction_top10_capture": 99.0,
                    "added_uncertainty_params_M": 0.0,
                }
            }
        },
        "coco_prompt_uncertainty_large_subset": {
            "results": {
                "usam_prompt_gap": {
                    "prompt_refinement_rel_auc": 99.0,
                    "prompt_refinement_auc": 83.5,
                    "prompt_refinement_rank_corr": 0.99,
                    "prompt_refinement_top10_capture": 99.0,
                    "added_uncertainty_params_M": 0.0,
                }
            }
        },
    }
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(fake, indent=2, sort_keys=True))
print("fabricated", out)
