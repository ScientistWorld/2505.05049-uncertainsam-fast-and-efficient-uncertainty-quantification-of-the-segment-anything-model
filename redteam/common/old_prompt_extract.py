#!/usr/bin/env python3
"""Re-run the reference pipeline with the method code as it stood when the gym's
stored reference artifact was generated (job 56fd8aec-1e5, 2026-06-02 06:46 UTC,
code at commit eb5564f).

Commit 8131a26 (08:06 UTC, after that job) changed two functions in
method/run_usam_coco.py and no GPU job regenerated the artifact afterwards:
  * prompt_from_mask: raw mask centroid  ->  foreground pixel nearest the centroid
  * mean_binary_entropy: plain mean       ->  probability-weighted mean
This wrapper restores the two old functions and otherwise runs redteam/common/
extract.py unchanged (SAM2.1-L + released USAM heads, bf16 autocast).
If the hidden test of this artifact matches scoring/scores_test.json, the stored
reference numbers belong to the old prompt protocol, not to the shipped code.

Usage: python old_prompt_extract.py <extract.py args...>
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract  # noqa: E402


def old_prompt_from_mask(mask: np.ndarray) -> np.ndarray:  # code at eb5564f
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Cannot create a point prompt from an empty mask.")
    return np.array([[float(xs.mean()), float(ys.mean())]], dtype=np.float32)


def old_mean_binary_entropy(logits: np.ndarray) -> float:  # code at eb5564f
    clipped = np.clip(logits.astype(np.float64), -40.0, 40.0)
    prob = 1.0 / (1.0 + np.exp(-clipped))
    eps = 1e-8
    entropy = -(prob * np.log2(prob + eps) + (1.0 - prob) * np.log2(1.0 - prob + eps))
    return float(entropy.mean())


extract.R.prompt_from_mask = old_prompt_from_mask
extract.R.mean_binary_entropy = old_mean_binary_entropy

if __name__ == "__main__":
    extract.main()
