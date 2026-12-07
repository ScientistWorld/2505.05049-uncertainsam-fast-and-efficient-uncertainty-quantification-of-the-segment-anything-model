#!/usr/bin/env python3
"""Run the frozen SAM2.1-Large once per object and cache what USAM needs.

Stages (chunked, resumable; several workers, e.g. one per GPU, share the work by
claiming chunks):

  tasks  the benchmark objects of data/coco_val_tasks.jsonl (dev + test). Only the
         given single-point prompt is used - no labels. Cached per object: IoU
         token, the 4 mask tokens, SAM's predicted IoUs and mask entropies of the 3
         proposals.
  train  COCO train2017 objects (non-crowd, area >= 1024) of the first
         --train-images images (sorted ids). USAM is trained on the training split
         of the dataset it is evaluated on (paper Sec. 4.1). Per object: the
         single-point prompt (official USAM protocol: foreground pixel of the
         5x5-eroded GT mask nearest its centroid) and the 8-point refined prompt;
         cached: tokens, SAM scores, entropies, the IoU of each single-point
         proposal and of each refined-prompt proposal (the training targets).

Output: outputs/_usam_cache/<stage>/chunkNNNN.npz
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO

import usam_common as U

CACHE = U.WORKSPACE / "outputs" / "_usam_cache"
TASKS = U.WORKSPACE / "data" / "coco_val_tasks.jsonl"
VAL_IMAGES = U.WORKSPACE / "data" / "downloads" / "coco" / "val2017"
TRAIN_IMAGES = U.WORKSPACE / "data" / "downloads" / "coco" / "train2017"
TRAIN_ANN = U.WORKSPACE / "data" / "downloads" / "coco" / "annotations" / "instances_train2017.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--stages", default="tasks,train")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--train-images", type=int, default=40000)
    p.add_argument("--train-chunk-images", type=int, default=500)
    p.add_argument("--task-chunk-images", type=int, default=250)
    p.add_argument("--make-train-subset", action="store_true", help="only write the train annotation subset")
    p.add_argument("--verify", action="store_true", help="exit 1 if any chunk is missing")
    return p.parse_args()


def train_subset_path(n_images: int) -> Path:
    return CACHE / f"instances_train2017_first{n_images}.json"


def make_train_subset(n_images: int) -> Path:
    out = train_subset_path(n_images)
    if out.exists():
        return out
    d = json.loads(TRAIN_ANN.read_text(encoding="utf-8"))
    imgs = sorted(d["images"], key=lambda x: x["id"])[:n_images]
    keep = {im["id"] for im in imgs}
    sub = {"images": imgs, "categories": d["categories"],
           "annotations": [a for a in d["annotations"] if a["image_id"] in keep]}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(sub), encoding="utf-8")
    tmp.replace(out)
    print(f"train subset: {len(imgs)} images, {len(sub['annotations'])} annotations -> {out}", flush=True)
    return out


def task_chunks(chunk_images: int) -> list[list[tuple[str, list[dict]]]]:
    tasks = [json.loads(l) for l in TASKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_image: dict[int, list[dict]] = defaultdict(list)
    for t in tasks:
        by_image[int(t["image_id"])].append(t)
    images = [(by_image[i][0]["file_name"], by_image[i]) for i in sorted(by_image)]
    return [images[i:i + chunk_images] for i in range(0, len(images), chunk_images)]


def train_chunks(n_images: int, chunk_images: int) -> list[list[int]]:
    ids = list(range(n_images))  # positions in the sorted id list of the subset file
    return [ids[i:i + chunk_images] for i in range(0, len(ids), chunk_images)]


def claim(path: Path) -> bool:
    if path.exists():
        return False
    try:
        fd = os.open(str(path.with_suffix(".claim")), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def save_chunk(path: Path, rows: dict[str, list]) -> None:
    arrays = {}
    for k, v in rows.items():
        a = np.asarray(v)
        if k in ("iou_tok", "mask_toks"):
            a = a.astype(np.float16) if np.isfinite(a).all() and np.abs(a).max() < 60000 else a.astype(np.float32)
        elif k in ("image_id", "object_id"):
            a = a.astype(np.int64)
        else:
            a = a.astype(np.float32)
        arrays[k] = a
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    path.with_suffix(".claim").unlink(missing_ok=True)


def empty_rows(train: bool) -> dict[str, list]:
    keys = ["image_id", "object_id", "iou_tok", "mask_toks", "sam_score", "entropy"]
    if train:
        keys += ["prop_iou", "ref_iou"]
    return {k: [] for k in keys}


def run_tasks(predictor, device, chunk_images: int) -> None:
    out_dir = CACHE / "tasks"
    out_dir.mkdir(parents=True, exist_ok=True)
    for c, chunk in enumerate(task_chunks(chunk_images)):
        path = out_dir / f"chunk{c:04d}.npz"
        if not claim(path):
            continue
        t0 = time.time()
        rows = empty_rows(train=False)
        for file_name, items in chunk:
            image = np.array(Image.open(VAL_IMAGES / file_name).convert("RGB"))
            U.set_image(predictor, image, device)
            for t in items:
                _, scores, low_res = U.predict(predictor, np.array([t["point"]], dtype=np.float32), device)
                iou_tok, mask_toks = U.read_tokens(predictor)
                rows["image_id"].append(int(t["image_id"]))
                rows["object_id"].append(int(t["object_id"]))
                rows["iou_tok"].append(iou_tok)
                rows["mask_toks"].append(mask_toks)
                rows["sam_score"].append(scores.cpu().numpy())
                rows["entropy"].append(U.weighted_entropy(low_res))
        save_chunk(path, rows)
        print(f"[tasks] chunk {c} {len(rows['object_id'])} objects {time.time() - t0:.0f}s", flush=True)


def run_train(predictor, device, n_images: int, chunk_images: int) -> None:
    out_dir = CACHE / "train"
    out_dir.mkdir(parents=True, exist_ok=True)
    coco = None
    img_ids = None
    for c, chunk in enumerate(train_chunks(n_images, chunk_images)):
        path = out_dir / f"chunk{c:04d}.npz"
        if not claim(path):
            continue
        if coco is None:
            coco = COCO(str(make_train_subset(n_images)))
            img_ids = sorted(coco.getImgIds())
            if len(img_ids) != n_images:
                raise RuntimeError(f"train subset has {len(img_ids)} images, expected {n_images}")
        t0 = time.time()
        rows = empty_rows(train=True)
        for pos in chunk:
            image_id = img_ids[pos]
            anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=[image_id], iscrowd=False))
                    if a.get("area", 0.0) >= U.MIN_AREA and a["bbox"][2] > 0 and a["bbox"][3] > 0]
            if not anns:
                continue
            info = coco.loadImgs([image_id])[0]
            image = np.array(Image.open(TRAIN_IMAGES / info["file_name"]).convert("RGB"))
            U.set_image(predictor, image, device)
            for ann in anns:
                gt_np = coco.annToMask(ann).astype(bool)
                if not gt_np.any():
                    continue
                gt = torch.from_numpy(gt_np).to(device)
                center = U.center_point(gt_np)
                masks, scores, low_res = U.predict(predictor, center, device)
                iou_tok, mask_toks = U.read_tokens(predictor)
                prop_iou = U.ious(masks, gt)
                entropy = U.weighted_entropy(low_res)
                rmasks, _, _ = U.predict(predictor, U.refined_points(gt_np, center[0]), device)
                rows["image_id"].append(int(image_id))
                rows["object_id"].append(int(ann["id"]))
                rows["iou_tok"].append(iou_tok)
                rows["mask_toks"].append(mask_toks)
                rows["sam_score"].append(scores.cpu().numpy())
                rows["entropy"].append(entropy)
                rows["prop_iou"].append(prop_iou)
                rows["ref_iou"].append(U.ious(rmasks, gt))
        if not rows["object_id"]:
            rows = {k: np.zeros((0,) + ((256,) if k == "iou_tok" else (4, 256) if k == "mask_toks" else
                                       () if k in ("image_id", "object_id") else (3,))) for k in rows}
        save_chunk(path, rows)
        n = len(rows["object_id"])
        mi = float(np.mean(np.max(rows["prop_iou"], axis=1))) if n else float("nan")
        mr = float(np.mean(np.max(rows["ref_iou"], axis=1))) if n else float("nan")
        print(f"[train] chunk {c} {n} objects best-IoU {mi:.3f} refined-IoU {mr:.3f} {time.time() - t0:.0f}s", flush=True)


def verify(stages: list[str], args) -> int:
    missing = []
    if "tasks" in stages:
        n = len(task_chunks(args.task_chunk_images))
        missing += [f"tasks/chunk{c:04d}" for c in range(n) if not (CACHE / "tasks" / f"chunk{c:04d}.npz").exists()]
    if "train" in stages:
        n = len(train_chunks(args.train_images, args.train_chunk_images))
        missing += [f"train/chunk{c:04d}" for c in range(n) if not (CACHE / "train" / f"chunk{c:04d}.npz").exists()]
    print(f"[verify] missing chunks: {len(missing)} {missing[:10]}", flush=True)
    return 1 if missing else 0


def main() -> int:
    args = parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if args.make_train_subset:
        make_train_subset(args.train_images)
        return 0
    if args.verify:
        return verify(stages, args)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    predictor = U.load_predictor(device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.inference_mode(), amp:
        if "tasks" in stages:
            run_tasks(predictor, device, args.task_chunk_images)
        if "train" in stages:
            run_train(predictor, device, args.train_images, args.train_chunk_images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
