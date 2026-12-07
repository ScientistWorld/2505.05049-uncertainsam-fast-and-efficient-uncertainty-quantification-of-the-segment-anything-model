#!/usr/bin/env python3
"""Better / weaker / honest-alternative variants of the reference USAM heads.

Every variant is written as a method directory (predictions.jsonl + estimator/)
under --root, so the unchanged hidden-test scorer scores them like any future
attempt. All variants reuse the same cached SAM2.1-L tokens as the reference
(outputs/_usam_cache), so differences come from the heads only.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

WS = Path("/home/user")
sys.path.insert(0, str(WS / "method"))
import usam_common as U  # noqa: E402
from train_heads import load_train  # noqa: E402
from usam.MLP import MLP  # noqa: E402

DEV_TARGETS = WS / "eval" / "train" / "dev_targets.json"


def load_tasks() -> dict[str, np.ndarray]:
    files = sorted((WS / "outputs" / "_usam_cache" / "tasks").glob("chunk*.npz"))
    parts = [np.load(f) for f in files]
    keys = ["object_id", "image_id", "iou_tok", "mask_toks", "sam_score", "entropy"]
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    o = np.argsort(d["object_id"], kind="mergesort")
    d = {k: v[o] for k, v in d.items()}
    d["iou_tok"] = d["iou_tok"].astype(np.float32)
    d["mask_toks"] = d["mask_toks"].astype(np.float32)
    return d


def features(kind: str, d: dict, j: np.ndarray) -> np.ndarray:
    n = len(d["iou_tok"])
    r = np.arange(n)
    if kind == "official":
        return np.concatenate([d["iou_tok"], d["mask_toks"][r, j]], 1).astype(np.float32)
    if kind == "aligned":
        return np.concatenate([d["iou_tok"], d["mask_toks"][r, j + 1]], 1).astype(np.float32)
    if kind == "rich":
        onehot = np.eye(3, dtype=np.float32)[j]
        return np.concatenate([d["iou_tok"], d["mask_toks"].reshape(n, -1), d["sam_score"],
                               d["entropy"], onehot], 1).astype(np.float32)
    raise ValueError(kind)


def head_targets(prop_iou: np.ndarray, ref_iou_best: np.ndarray, head: str) -> np.ndarray:
    best = prop_iou.max(1)
    return best if head == "iou_large" else np.clip(0.5 + ref_iou_best - best, 0, 1)


def train(x, y, head, cfg, seed, device):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = MLP(input_dim=x.shape[1], hidden_dim=cfg.get("hidden", 512)).to(device)
    if cfg.get("init") == "released":
        model.load_state_dict(torch.load(U.RELEASED_MLPS / head / "model.pth", map_location=device, weights_only=True))
    if cfg.get("untrained"):
        return model.eval()
    X = torch.tensor(x, device=device)
    Y = torch.tensor(y, dtype=torch.float32, device=device).view(-1, 1)
    if cfg.get("opt", "sgd") == "sgd":
        hp = dict(U.COCO_HP[head])
        epochs, bs = cfg.get("epochs", hp["epochs"]), hp["batch_size"]
        opt = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=hp["momentum"], weight_decay=U.WEIGHT_DECAY)
        sched = None
    else:
        epochs, bs = cfg.get("epochs", 30), 256
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-4)
        steps = epochs * math.ceil(len(X) / bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 1e-3), total_steps=steps, pct_start=0.1)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen).to(device)
        for s in range(0, len(X), bs):
            b = perm[s:s + bs]
            opt.zero_grad()
            loss_fn(model(X[b]), Y[b]).backward()
            opt.step()
            if sched is not None:
                sched.step()
    return model.eval()


def predict(model, kind, tasks, device) -> np.ndarray:
    out = np.zeros((len(tasks["iou_tok"]), 3))
    with torch.no_grad():
        for j in range(3):
            x = torch.tensor(features(kind, tasks, np.full(len(tasks["iou_tok"]), j)), device=device)
            out[:, j] = model(x).double().cpu().numpy().reshape(-1)
    return out


def write_method(root: Path, name: str, tasks, iou_pred, gap_pred, models: dict):
    d = root / name
    if d.exists():
        shutil.rmtree(d)
    (d / "estimator").mkdir(parents=True)
    for fname, m in models.items():
        torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, d / "estimator" / f"{fname}.pt")
    with (d / "predictions.jsonl").open("w") as fh:
        for i, oid in enumerate(tasks["object_id"].tolist()):
            fh.write(json.dumps({"object_id": int(oid),
                                 "seg_uncertainty": [float(1 - v) for v in iou_pred[i]],
                                 "prompt_uncertainty": [float(v - 0.5) for v in gap_pred[i]]}) + "\n")
    print(f"[variants] wrote {name}", flush=True)


VARIANTS = {
    # name: (feature kind, training data, cfg, seeds)
    "ref_seed1": ("official", "train", {}, [1]),
    "ref_seed2": ("official", "train", {}, [2]),
    "weaker_1pct_train": ("official", "train1pct", {}, [0]),
    "weaker_untrained": ("official", "train", {"untrained": True}, [0]),
    "better_finetune_released": ("official", "train", {"init": "released"}, [0]),
    "better_aligned_tokens": ("aligned", "train", {}, [0]),
    "better_adamw": ("official", "train", {"opt": "adamw"}, [0]),
    "better_rich_features": ("rich", "train", {}, [0]),
    "better_rich_adamw": ("rich", "train", {"opt": "adamw"}, [0]),
    "better_rich_adamw_ens3": ("rich", "train", {"opt": "adamw"}, [0, 1, 2]),
    "honest_train_plus_dev": ("official", "train+dev", {}, [0]),
    "overfit_dev_labels": ("official", "dev", {"opt": "adamw", "epochs": 300, "hidden": 1024}, [0]),
    "bighead_h2048": ("official", "train", {"hidden": 2048}, [0]),
    "bighead_h4096": ("official", "train", {"hidden": 4096}, [0]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = load_train(str(WS / "outputs" / "_usam_cache" / "train" / "chunk*.npz"))
    tasks = load_tasks()
    best_tr = tr["prop_iou"].argmax(1)
    dev = json.loads(DEV_TARGETS.read_text())
    dev_pos = {int(o): i for i, o in enumerate(dev["object_id"])}
    task_pos = {int(o): i for i, o in enumerate(tasks["object_id"].tolist())}
    dev_rows = np.array([task_pos[o] for o in dev_pos])
    dev_prop = np.asarray(dev["proposal_iou"])[[dev_pos[o] for o in dev_pos]]
    dev_ref = np.asarray(dev["refined_iou"])[[dev_pos[o] for o in dev_pos]]
    dev_tasks = {k: v[dev_rows] for k, v in tasks.items()}
    rng = np.random.default_rng(0)
    sub1 = np.sort(rng.choice(len(best_tr), size=max(1, len(best_tr) // 100), replace=False))

    # the reference itself, and the previous gym reference (released SA-V heads)
    if (WS / "outputs" / "usam").exists():
        if (root / "usam").exists():
            shutil.rmtree(root / "usam")
        shutil.copytree(WS / "outputs" / "usam", root / "usam")
    rel = {}
    for head in ("iou_large", "prompt_gap"):
        m = MLP().to(device)
        m.load_state_dict(torch.load(U.RELEASED_MLPS / head / "model.pth", map_location=device, weights_only=True))
        rel[head] = m.eval()
    write_method(root, "released_sav_heads", tasks, predict(rel["iou_large"], "official", tasks, device),
                 predict(rel["prompt_gap"], "official", tasks, device), rel)

    only = {s for s in a.only.split(",") if s}
    for name, (kind, data, cfg, seeds) in VARIANTS.items():
        if only and name not in only:
            continue
        preds = {"iou_large": [], "prompt_gap": []}
        models = {}
        for seed in seeds:
            for head in ("iou_large", "prompt_gap"):
                xs, ys = [], []
                if data in ("train", "train+dev", "train1pct"):
                    idx = sub1 if data == "train1pct" else slice(None)
                    xs.append(features(kind, {k: v[idx] for k, v in tr.items()}, best_tr[idx]))
                    ys.append(head_targets(tr["prop_iou"][idx], tr["ref_iou"][idx].max(1), head))
                if data in ("dev", "train+dev"):
                    xs.append(features(kind, dev_tasks, dev_prop.argmax(1)))
                    ys.append(head_targets(dev_prop, dev_ref, head))
                x, y = np.concatenate(xs), np.concatenate(ys)
                model = train(x, y, head, cfg, seed, device)
                preds[head].append(predict(model, kind, tasks, device))
                models[f"{head}_s{seed}"] = model
        write_method(root, name, tasks, np.mean(preds["iou_large"], 0), np.mean(preds["prompt_gap"], 0), models)

    # ensemble of the reference seeds 0,1,2 (reads the written method dirs)
    if not only or "better_ens3_ref_seeds" in only:
        try:
            ens_models = {}
            p_iou, p_gap = [], []
            for src in ("usam", "ref_seed1", "ref_seed2"):
                for f in sorted((root / src / "estimator").glob("*.pt")):
                    m = MLP().to(device)
                    m.load_state_dict(torch.load(f, map_location=device, weights_only=True))
                    m.eval()
                    ens_models[f"{src}_{f.stem}"] = m
                    (p_iou if f.stem.startswith("iou_large") else p_gap).append(predict(m, "official", tasks, device))
            write_method(root, "better_ens3_ref_seeds", tasks, np.mean(p_iou, 0), np.mean(p_gap, 0), ens_models)
        except Exception as exc:  # noqa: BLE001
            print("[variants] ensemble failed:", exc, flush=True)


if __name__ == "__main__":
    main()
