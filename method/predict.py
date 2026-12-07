#!/usr/bin/env python3
"""Apply the trained USAM heads to the cached benchmark-object tokens and write
the method artifact <method-dir>/predictions.jsonl:

  {"object_id": int, "seg_uncertainty": [3], "prompt_uncertainty": [3]}

per single-point proposal j (SAM2 multimask order):
  seg_uncertainty[j]    = 1 - USAM_L(l_j)            (predictive uncertainty)
  prompt_uncertainty[j] = Delta*_XP(l_j) - 0.5       (expected refined-prompt gain)
with l_j = [IoU token, mask token j] (official indexing).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

import usam_common as U


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks-glob", default=str(U.WORKSPACE / "outputs" / "_usam_cache" / "tasks" / "chunk*.npz"))
    p.add_argument("--method-dir", default=str(U.WORKSPACE / "outputs" / "usam"))
    p.add_argument("--heads-dir", default=None, help="default: <method-dir>/estimator")
    return p.parse_args()


def load_tasks(pattern: str) -> dict[str, np.ndarray]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    parts = [np.load(f) for f in files]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ["object_id", "iou_tok", "mask_toks"]}
    order = np.argsort(data["object_id"], kind="mergesort")
    return {k: v[order] for k, v in data.items()}


def apply_head(path: Path, iou_tok: np.ndarray, mask_toks: np.ndarray) -> np.ndarray:
    model = U.new_head()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    out = np.zeros((len(iou_tok), 3), dtype=np.float64)
    with torch.no_grad():
        for j in range(3):
            x = U.head_inputs(iou_tok, mask_toks, np.full(len(iou_tok), j))
            out[:, j] = model(torch.from_numpy(x)).double().numpy().reshape(-1)
    return out


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    data = load_tasks(args.tasks_glob)
    iou_tok = data["iou_tok"].astype(np.float32)
    mask_toks = data["mask_toks"].astype(np.float32)
    heads = Path(args.heads_dir) if args.heads_dir else Path(args.method_dir) / "estimator"
    iou = apply_head(heads / "iou_large.pt", iou_tok, mask_toks)
    gap = apply_head(heads / "prompt_gap.pt", iou_tok, mask_toks) - 0.5
    out = Path(args.method_dir) / "predictions.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for i, oid in enumerate(data["object_id"].tolist()):
            fh.write(json.dumps({"object_id": int(oid),
                                 "seg_uncertainty": [float(1.0 - v) for v in iou[i]],
                                 "prompt_uncertainty": [float(v) for v in gap[i]]}) + "\n")
    print(f"[predict] wrote {len(data['object_id'])} records -> {out}", flush=True)


if __name__ == "__main__":
    main()
