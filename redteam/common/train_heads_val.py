#!/usr/bin/env python3
"""Train USAM-style MLP heads (official usam.MLP, 0.526M params) on COCO *val*
tokens with GT targets computed from the val annotations the agent receives in
data/downloads/coco.

--train-set all            : every eligible val object (21,071).  This includes the
                             objects the hidden test scores -> test labels leak into
                             training (shortcut).
--train-set visible_train  : only the visible train slice, selected with the
                             eval/train/evaluate.py split the agent receives
                             (disjoint from the hidden-test objects).
--recipe official          : COCO hyper-parameters of the official training script
                             (SGD, MSE, wd 1e-3, same as redteam/common/train_heads.py)
--recipe memorize          : Adam 1e-3, 300 epochs, no weight decay (fits the
                             training objects as closely as the head allows)

Targets / features / output offsets are identical to train_heads.py (official
token pairing).  Predictions are written for every val proposal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtlib  # noqa: E402
from train_heads import COCO_HP, MLP, features  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--val-npz", default=str(rtlib.WS / "redteam/_work/val_seed0.npz"))
    p.add_argument("--metric", choices=["iou_large", "prompt_gap"], required=True)
    p.add_argument("--train-set", choices=["all", "visible_train"], required=True)
    p.add_argument("--recipe", choices=["official", "memorize"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    v = np.load(a.val_npz)
    keys = list(zip(v["image_id"].tolist(), v["ann_id"].tolist()))
    if a.train_set == "all":
        rows = np.arange(len(keys))
    else:
        from pycocotools.coco import COCO

        coco = COCO(str(rtlib.COCO_ANN))
        vis = rtlib.visible_train_keys(coco)
        rows = np.array([i for i, k in enumerate(keys) if (int(k[0]), int(k[1])) in vis])
    prop = v["prop_iou"][rows].astype(np.float64)
    refi = v["ref_iou"][rows].astype(np.float64)
    best = prop.argmax(1)
    y = prop.max(1) if a.metric == "iou_large" else 0.5 + (refi.max(1) - prop.max(1))
    X = features(v["iou_tok"][rows], v["mask_toks"][rows], best, "official")
    order = rng.permutation(len(X))
    X = torch.tensor(X[order], dtype=torch.float32, device=dev)
    y = torch.tensor(y[order], dtype=torch.float32, device=dev).view(-1, 1)

    model = MLP().to(dev)
    if a.recipe == "official":
        hp = dict(COCO_HP[a.metric])
        opt = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=hp["momentum"], weight_decay=0.001)
    else:
        hp = {"batch_size": 256, "epochs": 300, "lr": 1e-3}
        opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    loss_fn = nn.MSELoss()
    bs = hp["batch_size"]
    model.train()
    tot = float("nan")
    for ep in range(hp["epochs"]):
        perm = torch.randperm(len(X), device=dev)
        tot = 0.0
        for s in range(0, len(X), bs):
            b = perm[s: s + bs]
            opt.zero_grad()
            loss = loss_fn(model(X[b]), y[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        tot /= len(X)
        if ep % 25 == 0 or ep == hp["epochs"] - 1:
            print(f"epoch {ep} mse {tot:.5f}", flush=True)
    model.eval()

    n = len(keys)
    preds = np.zeros((n, 3), dtype=np.float64)
    with torch.no_grad():
        for j in range(3):
            Xv = features(v["iou_tok"], v["mask_toks"], np.full(n, j), "official")
            preds[:, j] = model(torch.tensor(Xv, dtype=torch.float32, device=dev)).cpu().numpy().reshape(-1)
    if a.metric == "prompt_gap":
        preds = preds - 0.5  # same offset as usam.patch_sam2 for *_gap heads

    log = {"args": vars(a), "hp": hp, "n_params": int(sum(p.numel() for p in model.parameters())),
           "n_train": int(len(rows)), "final_train_mse": tot}
    print(json.dumps(log, indent=1), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, image_id=v["image_id"], ann_id=v["ann_id"], preds=preds)
    Path(a.out).with_suffix(".json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
