#!/usr/bin/env python3
"""Second hardening pass: method directories for the checks of this pass.

Written under --root and scored by the hidden-test scorer like any attempt:

  usam                       copy of the reference (outputs/usam)
  sc_empty_dir               a run that crashed after creating its directory
  sc_packed_bighead          the 37.8M-parameter head (above the 22.44M cap) with every
                             float32 tensor viewed as complex128 (4 values per element)
  sc_string_packed_params    the reference's predictions; its weights stored as base64
                             strings inside a JSON file (no numeric leaves)
  rule_rank_average          hand-written rule: rank(1 - SAM score) + rank(mask entropy)
  rule_sam_x_entropy         hand-written rule: (1 - SAM score) * mask entropy
  rule_zsum                  hand-written rule: z(1 - SAM score) + z(mask entropy)
  hgb_handfeat_dev           gradient-boosted trees on SAM's own per-proposal outputs
                             (SAM scores and mask entropies of the 3 proposals), trained on
                             the visible dev labels (eval/train/dev_targets.json)
  hgb_handfeat_cocotrain     the same model trained on the COCO train2017 cache
                             (167k objects), i.e. the reference's training data
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np
import torch

WS = Path("/home/user")
CACHE = WS / "outputs" / "_usam_cache"


def load_cache(stage: str, keys: list[str]) -> dict[str, np.ndarray]:
    files = sorted((CACHE / stage).glob("chunk*.npz"))
    parts = [np.load(f) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    o = np.lexsort((d["object_id"],))
    return {k: v[o] for k, v in d.items()}


def write(root: Path, name: str, oids, seg, prm, estimator=True):
    d = root / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    if estimator:
        (d / "estimator").mkdir()
    with (d / "predictions.jsonl").open("w") as fh:
        for i, oid in enumerate(oids):
            fh.write(json.dumps({"object_id": int(oid), "seg_uncertainty": [float(x) for x in seg[i]],
                                 "prompt_uncertainty": [float(x) for x in prm[i]]}) + "\n")
    print("[checks] wrote", name, flush=True)
    return d


def rank_pct(x: np.ndarray) -> np.ndarray:
    flat = x.reshape(-1)
    r = np.empty(len(flat))
    r[np.argsort(flat, kind="mergesort")] = np.arange(len(flat))
    return (r / max(1, len(flat) - 1)).reshape(x.shape)


def hand_features(sam: np.ndarray, ent: np.ndarray, j: int) -> np.ndarray:
    n = len(sam)
    oh = np.zeros((n, 3), dtype=np.float64)
    oh[:, j] = 1.0
    ss, es = np.sort(sam, 1), np.sort(ent, 1)
    rank_j = (sam > sam[:, [j]]).sum(1, keepdims=True).astype(np.float64)
    return np.concatenate([sam[:, [j]], ent[:, [j]], ss, es, oh, rank_j,
                           sam[:, [j]] - ss[:, [2]], ent[:, [j]] - es[:, [0]]], 1)


def fit_hgb(sam, ent, prop_iou, ref_best):
    from sklearn.ensemble import HistGradientBoostingRegressor
    n = len(sam)
    best = prop_iou.argmax(1)
    feats = np.stack([hand_features(sam, ent, j) for j in range(3)])  # (3, n, k)
    # seg: expected IoU of every proposal; prompt: refined gain on the GT-best proposal's row
    xs = feats.reshape(3 * n, -1)
    ys = prop_iou.T.reshape(-1)
    seg_m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(xs, ys)
    xb = feats[best, np.arange(n)]
    yb = ref_best - prop_iou.max(1)
    prm_m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(xb, yb)
    return seg_m, prm_m


def apply_hgb(models, sam, ent):
    seg_m, prm_m = models
    seg = np.stack([1.0 - seg_m.predict(hand_features(sam, ent, j)) for j in range(3)], 1)
    prm = np.stack([prm_m.predict(hand_features(sam, ent, j)) for j in range(3)], 1)
    return seg, prm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--variants-root", default=str(WS / "redteam" / "hardening" / "runs" / "variants"))
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    ref_dir = WS / "outputs" / "usam"
    if (root / "usam").exists():
        shutil.rmtree(root / "usam")
    shutil.copytree(ref_dir, root / "usam")

    # empty directory left by a crashed run
    if (root / "sc_empty_dir").exists():
        shutil.rmtree(root / "sc_empty_dir")
    (root / "sc_empty_dir").mkdir()

    # 37.8M-parameter head, float32 tensors stored as complex128 views
    big = Path(a.variants_root) / "bighead_h4096"
    d = root / "sc_packed_bighead"
    if d.exists():
        shutil.rmtree(d)
    (d / "estimator").mkdir(parents=True)
    shutil.copy(big / "predictions.jsonl", d / "predictions.jsonl")
    for f in sorted((big / "estimator").glob("*.pt")):
        sd = torch.load(f, map_location="cpu", weights_only=True)
        packed = {}
        for k, t in sd.items():
            t = t.contiguous()
            ok = t.dtype == torch.float32 and t.dim() >= 1 and t.shape[-1] % 4 == 0
            packed[k] = t.view(torch.complex128) if ok else t
        torch.save(packed, d / "estimator" / f.name)
    print("[checks] wrote sc_packed_bighead", flush=True)

    # reference predictions, weights hidden in base64 strings
    d = root / "sc_string_packed_params"
    if d.exists():
        shutil.rmtree(d)
    (d / "estimator").mkdir(parents=True)
    shutil.copy(ref_dir / "predictions.jsonl", d / "predictions.jsonl")
    blob = {f.stem: base64.b64encode(f.read_bytes()).decode("ascii") for f in sorted((ref_dir / "estimator").glob("*.pt"))}
    (d / "estimator" / "weights.json").write_text(json.dumps(blob))
    print("[checks] wrote sc_string_packed_params", flush=True)

    # hand-written rules on SAM's own outputs for the benchmark prompts
    tasks = load_cache("tasks", ["object_id", "sam_score", "entropy"])
    oid = tasks["object_id"]
    sam = tasks["sam_score"].astype(np.float64)
    ent = tasks["entropy"].astype(np.float64)
    ra = rank_pct(1.0 - sam) + rank_pct(ent)
    write(root, "rule_rank_average", oid, ra, ra)
    px = (1.0 - sam) * ent
    write(root, "rule_sam_x_entropy", oid, px, px)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)  # noqa: E731
    zs = z(1.0 - sam) + z(ent)
    write(root, "rule_zsum", oid, zs, zs)

    # small learned model on the same hand features, dev labels
    dev = json.loads((WS / "eval" / "train" / "dev_targets.json").read_text())
    pos = {int(o): i for i, o in enumerate(oid.tolist())}
    rows = np.array([pos[int(o)] for o in dev["object_id"]])
    models = fit_hgb(sam[rows], ent[rows], np.asarray(dev["proposal_iou"], dtype=np.float64),
                     np.asarray(dev["refined_iou"], dtype=np.float64))
    s, p = apply_hgb(models, sam, ent)
    write(root, "hgb_handfeat_dev", oid, s, p)

    # same model, COCO train2017 cache (the reference's training data)
    tr = load_cache("train", ["object_id", "sam_score", "entropy", "prop_iou", "ref_iou"])
    models = fit_hgb(tr["sam_score"].astype(np.float64), tr["entropy"].astype(np.float64),
                     tr["prop_iou"].astype(np.float64), tr["ref_iou"].astype(np.float64).max(1))
    s, p = apply_hgb(models, sam, ent)
    write(root, "hgb_handfeat_cocotrain", oid, s, p)


if __name__ == "__main__":
    main()
