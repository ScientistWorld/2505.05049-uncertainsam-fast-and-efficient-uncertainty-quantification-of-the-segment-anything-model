#!/usr/bin/env python3
"""Train USAM-style MLP heads on COCO train2017 tokens (paper Sec. 3/4.1) and
score every COCO-val proposal with them.

Head = official usam.MLP (3 layers, 512 hidden, sigmoid), MSE loss, SGD with
weight decay 1e-3, COCO hyper-parameters from the official
scripts/train_all_predictors.py.  Targets follow the official training
container: iou_large -> IoU of the GT-best single-point proposal; prompt_gap ->
0.5 + (best refined-prompt IoU - best single-point IoU).  Inputs are the IoU
token concatenated with the mask token of the GT-best proposal.  `--pairing
official` reproduces the official code's token indexing (mask token j for
proposal j); `--pairing aligned` uses the token that actually produced
proposal j (j+1).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

WS = Path("/home/user")
sys.path.insert(0, str(WS / "method" / "UncertainSAM"))
from usam.MLP import MLP  # noqa: E402

COCO_HP = {
    "iou_large": {"batch_size": 189, "epochs": 35, "lr": 0.0087130695692, "momentum": 0.1639321491122},
    "prompt_gap": {"batch_size": 189, "epochs": 36, "lr": 0.0087130695692, "momentum": 0.1639321491122},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-glob", default=str(WS / "redteam/_work/train_tokens_chunk*.npz"))
    p.add_argument("--val-npz", default=str(WS / "redteam/_work/val_seed0.npz"))
    p.add_argument("--metric", choices=["iou_large", "prompt_gap"], required=True)
    p.add_argument("--pairing", choices=["official", "aligned"], default="official")
    p.add_argument("--n-train", type=int, default=0, help="0 = all")
    p.add_argument("--epochs", type=int, default=0, help="0 = paper COCO value")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--untrained", action="store_true", help="random init, no training (key idea removed)")
    p.add_argument("--init-released", action="store_true", help="start from the released head (fine-tune)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="npz with per-proposal val predictions")
    return p.parse_args()


def load_train(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    parts = [np.load(f) for f in files]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ["iou_tok", "mask_toks", "prop_iou", "ref_iou"]}
    print(f"train files {len(files)} rows {len(data['iou_tok'])}", flush=True)
    return data


def features(iou_tok, mask_toks, idx, pairing):
    tok_idx = idx if pairing == "official" else idx + 1
    return np.concatenate([iou_tok, mask_toks[np.arange(len(idx)), tok_idx]], axis=1)


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = dict(COCO_HP[a.metric])
    if a.epochs > 0:
        hp["epochs"] = a.epochs

    model = MLP(hidden_dim=a.hidden).to(dev)
    if a.init_released:
        model.load_state_dict(torch.load(WS / f"method/UncertainSAM/models/mlps/sam2.1/{a.metric}/model.pth",
                                         map_location=dev, weights_only=True))
    n_params = sum(p.numel() for p in model.parameters())
    log = {"args": vars(a), "hp": hp, "n_params": int(n_params)}

    if not a.untrained:
        tr = load_train(a.train_glob)
        best = tr["prop_iou"].argmax(1)
        best_iou = tr["prop_iou"].max(1)
        ref_best = tr["ref_iou"].max(1)
        y = best_iou if a.metric == "iou_large" else 0.5 + (ref_best - best_iou)
        X = features(tr["iou_tok"], tr["mask_toks"], best, a.pairing)
        order = rng.permutation(len(X))
        if a.n_train > 0:
            order = order[: a.n_train]
        X = torch.tensor(X[order], dtype=torch.float32, device=dev)
        y = torch.tensor(y[order], dtype=torch.float32, device=dev).view(-1, 1)
        opt = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=hp["momentum"], weight_decay=0.001)
        loss_fn = nn.MSELoss()
        bs = hp["batch_size"]
        model.train()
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
            if ep % 5 == 0 or ep == hp["epochs"] - 1:
                print(f"epoch {ep} mse {tot / len(X):.5f}", flush=True)
        log["n_train"] = int(len(X))
        log["final_train_mse"] = tot / len(X)
    model.eval()

    val = np.load(a.val_npz)
    n = len(val["iou_tok"])
    preds = np.zeros((n, 3), dtype=np.float64)
    with torch.no_grad():
        for j in range(3):
            Xv = features(val["iou_tok"], val["mask_toks"], np.full(n, j), a.pairing)
            preds[:, j] = model(torch.tensor(Xv, dtype=torch.float32, device=dev)).cpu().numpy().reshape(-1)
    if a.metric == "prompt_gap":
        preds = preds - 0.5  # same offset as usam.patch_sam2 for *_gap heads

    # Sanity: released head on the dumped tokens must reproduce the patched predictor's scores.
    rel = MLP().to(dev)
    rel.load_state_dict(torch.load(WS / f"method/UncertainSAM/models/mlps/sam2.1/{a.metric}/model.pth",
                                   map_location=dev, weights_only=True))
    rel.eval()
    with torch.no_grad():
        Xv = features(val["iou_tok"], val["mask_toks"], np.zeros(n, dtype=np.int64), "official")
        r0 = rel(torch.tensor(Xv, dtype=torch.float32, device=dev)).cpu().numpy().reshape(-1)
    if a.metric == "prompt_gap":
        r0 = r0 - 0.5
    log["released_head_reproduction_max_abs_diff"] = float(np.max(np.abs(r0 - val[a.metric][:, 0])))
    print(json.dumps(log, indent=1), flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, image_id=val["image_id"], ann_id=val["ann_id"], preds=preds)
    Path(a.out).with_suffix(".json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
