#!/usr/bin/env python3
"""Train the two USAM heads used by the benchmark on COCO train2017 tokens.

  iou_large   USAM_L(l): expected IoU of SAM2.1-L's (best) single-point mask.
              Target: IoU of the GT-best single-point proposal.
  prompt_gap  Delta*_XP(l): expected IoU gain of the refined 8-point prompt over
              the single-point prompt. Target: clip(0.5 + best refined IoU -
              best single-point IoU, 0, 1)  (official "+0.5" gap encoding).

Input l = [IoU token, mask token of the GT-best proposal] (512-D, official token
indexing). Head = official usam.MLP. Optimiser and hyper-parameters = the
official COCO settings (SGD, weight decay 1e-3, MSE; see usam_common.COCO_HP).
Writes the state dicts to <out-dir>/estimator/{iou_large,prompt_gap}.pt.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import usam_common as U


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-glob", default=str(U.WORKSPACE / "outputs" / "_usam_cache" / "train" / "chunk*.npz"))
    p.add_argument("--out-dir", default=str(U.WORKSPACE / "outputs" / "usam"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--heads", default="iou_large,prompt_gap")
    return p.parse_args()


def load_train(pattern: str) -> dict[str, np.ndarray]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    keys = ["image_id", "object_id", "iou_tok", "mask_toks", "sam_score", "entropy", "prop_iou", "ref_iou"]
    parts = [np.load(f) for f in files]
    data = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    order = np.lexsort((data["object_id"], data["image_id"]))  # independent of how chunks were sharded
    data = {k: v[order] for k, v in data.items()}
    data["iou_tok"] = data["iou_tok"].astype(np.float32)
    data["mask_toks"] = data["mask_toks"].astype(np.float32)
    return data


def targets(data: dict[str, np.ndarray], head: str) -> np.ndarray:
    best = data["prop_iou"].max(1)
    if head == "iou_large":
        return best
    if head == "prompt_gap":
        return np.clip(0.5 + data["ref_iou"].max(1) - best, 0.0, 1.0)
    raise ValueError(head)


def train_head(x: np.ndarray, y: np.ndarray, head: str, seed: int, device: torch.device):
    hp = U.COCO_HP[head]
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model = U.new_head().to(device)
    X = torch.tensor(x, dtype=torch.float32, device=device)
    Y = torch.tensor(y, dtype=torch.float32, device=device).view(-1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=hp["momentum"], weight_decay=U.WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    bs = hp["batch_size"]
    history = []
    model.train()
    for ep in range(hp["epochs"]):
        perm = torch.randperm(len(X), generator=gen).to(device)
        total = 0.0
        for s in range(0, len(X), bs):
            b = perm[s:s + bs]
            opt.zero_grad()
            loss = loss_fn(model(X[b]), Y[b])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        history.append(total / len(X))
    model.eval()
    return model, history


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_train(args.train_glob)
    best_idx = data["prop_iou"].argmax(1)
    x = U.head_inputs(data["iou_tok"], data["mask_toks"], best_idx)
    est = Path(args.out_dir) / "estimator"
    est.mkdir(parents=True, exist_ok=True)
    log = {"n_train_objects": int(len(x)), "n_train_images": int(len(np.unique(data["image_id"]))),
           "seed": args.seed, "heads": {}}
    for head in [h for h in args.heads.split(",") if h]:
        y = targets(data, head)
        model, hist = train_head(x, y, head, args.seed, device)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, est / f"{head}.pt")
        log["heads"][head] = {"hp": U.COCO_HP[head], "final_train_mse": hist[-1], "mse_history": hist,
                              "n_params": int(sum(p.numel() for p in model.parameters())),
                              "target_mean": float(y.mean())}
        print(f"[train_heads] {head}: n={len(x)} final mse {hist[-1]:.5f}", flush=True)
    (Path(args.out_dir) / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
