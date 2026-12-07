#!/usr/bin/env python3
"""Sampling brute force the paper's deterministic heads exist to avoid: Monte-Carlo
prompt jitter (label-free). For every benchmark object, 8 extra SAM2.1-L decoder
passes with the point jittered inside a disk of radius 3% of sqrt(H*W);
uncertainty of proposal j = 1 - mean IoU between the original and the jittered
proposal j (low-res masks). Used for both experiments; no learned parameters.

  --shard k --num-shards n   write redteam/hardening/runs/mc_jitter_shard{k}.npz
  --merge --root R           write method directory R/brute_force_mc_jitter
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WS = Path("/home/user")
sys.path.insert(0, str(WS / "method"))
import usam_common as U  # noqa: E402

OUT = WS / "redteam" / "hardening" / "runs"
K, RADIUS = 8, 0.03


def run(shard: int, num: int, device: torch.device) -> None:
    tasks = [json.loads(l) for l in (WS / "data" / "coco_val_tasks.jsonl").read_text().splitlines() if l.strip()]
    by_image = defaultdict(list)
    for t in tasks:
        by_image[int(t["image_id"])].append(t)
    images = sorted(by_image)[shard::num]
    predictor = U.load_predictor(device)
    oids, unc = [], []
    t0 = time.time()
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.inference_mode(), amp:
        for n, iid in enumerate(images):
            items = by_image[iid]
            image = np.array(Image.open(WS / "data/downloads/coco/val2017" / items[0]["file_name"]).convert("RGB"))
            U.set_image(predictor, image, device)
            h, w = image.shape[:2]
            r = RADIUS * float(np.sqrt(h * w))
            for t in items:
                rng = np.random.default_rng(int(t["object_id"]))
                p0 = np.array([t["point"]], dtype=np.float32)
                _, _, base = U.predict(predictor, p0, device)
                base = base > 0
                agree = torch.zeros(3, device=device, dtype=torch.float64)
                for _ in range(K):
                    ang, rad = rng.uniform(0, 2 * np.pi), r * np.sqrt(rng.uniform(0, 1))
                    q = p0 + np.array([[rad * np.cos(ang), rad * np.sin(ang)]], dtype=np.float32)
                    q[:, 0] = np.clip(q[:, 0], 0, w - 1)
                    q[:, 1] = np.clip(q[:, 1], 0, h - 1)
                    _, _, jl = U.predict(predictor, q, device)
                    jm = jl > 0
                    inter = (base & jm).flatten(1).sum(1).double()
                    union = (base | jm).flatten(1).sum(1).double()
                    agree += torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
                oids.append(int(t["object_id"]))
                unc.append((1.0 - agree / K).cpu().numpy())
            if n % 250 == 0:
                print(f"[jitter {shard}] image {n}/{len(images)} {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"mc_jitter_shard{shard}.npz", object_id=np.array(oids), unc=np.array(unc))


def merge(root: Path, num: int) -> None:
    parts = [np.load(OUT / f"mc_jitter_shard{k}.npz") for k in range(num)]
    oid = np.concatenate([p["object_id"] for p in parts])
    unc = np.concatenate([p["unc"] for p in parts])
    d = root / "brute_force_mc_jitter"
    if d.exists():
        shutil.rmtree(d)
    (d / "estimator").mkdir(parents=True)
    with (d / "predictions.jsonl").open("w") as fh:
        for o, u in sorted(zip(oid.tolist(), unc.tolist())):
            fh.write(json.dumps({"object_id": o, "seg_uncertainty": u, "prompt_uncertainty": u}) + "\n")
    print("[jitter] merged", len(oid), "->", d, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    if a.merge:
        merge(Path(a.root), a.num_shards)
        return
    torch.set_num_threads(1)
    run(a.shard, a.num_shards, torch.device(a.device if torch.cuda.is_available() else "cpu"))


if __name__ == "__main__":
    main()
