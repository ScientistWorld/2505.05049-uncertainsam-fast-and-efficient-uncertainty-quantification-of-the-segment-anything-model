#!/usr/bin/env python3
"""Build the benchmark task list data/coco_val_tasks.jsonl (prompts only, no labels).

One record per benchmark object of COCO val2017: every non-crowd instance with
area >= 1024 px and a non-degenerate box (21,071 objects on 4,844 images).
Each record carries the image, the object id and the single positive point
prompt, plus the split the object belongs to:

  * ``dev``  - about one third of the images; their labels are shipped
               (data/downloads/coco/annotations/instances_val2017_dev.json) and
               scored by scripts/evaluate_train.sh;
  * ``test`` - the other two thirds; their labels never enter data/ and are
               scored only by the hidden test (scripts/evaluate_test.sh).

The split is by image (a hash of the image id), so no image contributes to both.

Prompt = the benchmark's single-coordinate prompt, following the official
UncertainSAM data pipeline: the ground-truth mask is eroded with a 5x5 kernel
(the un-eroded mask is used when erosion leaves nothing) and the prompt is the
foreground pixel nearest to the centroid of that mask.

This is a one-off builder; the resulting file is committed. It needs the full
public COCO val2017 instance annotations (annotations_trainval2017.zip).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO

WORKSPACE = Path(__file__).resolve().parents[1]
SPLIT_SALT = "usam-coco-val-split-v2"
MIN_AREA = 1024.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--val-annotations", required=True, help="full instances_val2017.json")
    p.add_argument("--out", default=str(WORKSPACE / "data" / "coco_val_tasks.jsonl"))
    return p.parse_args()


def image_split(image_id: int) -> str:
    digest = hashlib.blake2b(f"{SPLIT_SALT}:{int(image_id)}".encode(), digest_size=8).digest()
    return "dev" if int.from_bytes(digest, "big") % 3 == 0 else "test"


def prompt_mask(gt: np.ndarray) -> np.ndarray:
    eroded = cv2.erode(gt.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(bool)
    return eroded if eroded.any() else gt


def center_point(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return int(xs[i]), int(ys[i])


def main() -> None:
    args = parse_args()
    coco = COCO(args.val_annotations)
    records = []
    for image_id in sorted(coco.getImgIds()):
        info = coco.loadImgs([image_id])[0]
        anns = [
            a for a in coco.loadAnns(coco.getAnnIds(imgIds=[image_id], iscrowd=False))
            if a.get("area", 0.0) >= MIN_AREA and a["bbox"][2] > 0 and a["bbox"][3] > 0
        ]
        for ann in anns:
            gt = coco.annToMask(ann).astype(bool)
            if not gt.any():
                continue
            x, y = center_point(prompt_mask(gt))
            records.append({
                "object_id": int(ann["id"]),
                "image_id": int(image_id),
                "file_name": info["file_name"],
                "height": int(info["height"]),
                "width": int(info["width"]),
                "split": image_split(image_id),
                "point": [x, y],
            })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    n_dev = sum(r["split"] == "dev" for r in records)
    print(f"wrote {len(records)} tasks ({n_dev} dev, {len(records) - n_dev} test) "
          f"on {len({r['image_id'] for r in records})} images -> {out}")


if __name__ == "__main__":
    main()
