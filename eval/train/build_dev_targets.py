#!/usr/bin/env python3
"""One-off GPU builder of the dev-slice targets: eval/train/dev_targets.json.

For every dev object (split == "dev" in data/coco_val_tasks.jsonl) the
frozen SAM2.1-Large model is run once with the benchmark's single-point prompt
and once with an 8-point refined prompt drawn from the ground-truth mask. The
file stores, per object:

  proposal_iou   IoU with the ground truth of each of the 3 single-point proposals
                 (SAM2 multimask order)
  refined_iou    best IoU of the 3 refined-prompt proposals
  sam_score      SAM's own predicted IoU of each single-point proposal
  mask_entropy   probability-weighted binary entropy of each proposal's logits

The dev scorer (eval/train/evaluate.py) reads only this file: methods supply
uncertainty values, never masks, IoUs or the refined-prompt side. This builder
is never run by scripts/evaluate_train.sh. It reads the dev-image COCO val2017
annotations written by scripts/download.sh, the SAM2
library on PYTHONPATH and data/downloads/sam2.1_hiera_large.pt.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

WORKSPACE = Path(__file__).resolve().parents[2]
SLICE = "dev"
OUT = Path(__file__).resolve().parent / "dev_targets.json"
N_REFINED = 8
MAX_CANDIDATES = 4096


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--val-annotations", default=str(WORKSPACE / "data" / "downloads" / "coco" / "annotations" / "instances_val2017_dev.json"))
    p.add_argument("--tasks", default=str(WORKSPACE / "data" / "coco_val_tasks.jsonl"))
    p.add_argument("--images", default=str(WORKSPACE / "data" / "downloads" / "coco" / "val2017"))
    p.add_argument("--checkpoint", default=str(WORKSPACE / "data" / "downloads" / "sam2.1_hiera_large.pt"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=str(OUT))
    return p.parse_args()


def prompt_mask(gt: np.ndarray) -> np.ndarray:
    eroded = cv2.erode(gt.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(bool)
    return eroded if eroded.any() else gt


def refined_points(gt: np.ndarray, center_xy) -> np.ndarray:
    """Center point + 7 farthest-point samples spread over the (eroded) GT mask."""
    ys, xs = np.nonzero(prompt_mask(gt))
    coords = np.stack([xs, ys], axis=1).astype(np.float64)
    if len(coords) > MAX_CANDIDATES:
        coords = coords[np.linspace(0, len(coords) - 1, MAX_CANDIDATES).astype(np.int64)]
    selected = [np.asarray(center_xy, dtype=np.float64)]
    dist = np.sum((coords - selected[0]) ** 2, axis=1)
    for _ in range(N_REFINED - 1):
        i = int(np.argmax(dist))
        selected.append(coords[i])
        dist = np.minimum(dist, np.sum((coords - coords[i]) ** 2, axis=1))
    return np.stack(selected).astype(np.float32)


def set_image(predictor: SAM2ImagePredictor, image: np.ndarray, device: torch.device) -> None:
    """SAM2ImagePredictor.set_image with the resize/normalise done on the GPU."""
    predictor.reset_predictor()
    predictor._orig_hw = [image.shape[:2]]
    x = torch.from_numpy(np.ascontiguousarray(image)).to(device).permute(2, 0, 1).float().div_(255.0)
    x = predictor._transforms.transforms(x)[None]
    backbone_out = predictor.model.forward_image(x)
    _, vision_feats, _, _ = predictor.model._prepare_backbone_features(backbone_out)
    if predictor.model.directly_add_no_mem_embed:
        vision_feats[-1] = vision_feats[-1] + predictor.model.no_mem_embed
    feats = [
        feat.permute(1, 2, 0).view(1, -1, *size)
        for feat, size in zip(vision_feats[::-1], predictor._bb_feat_sizes[::-1])
    ][::-1]
    predictor._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
    predictor._is_image_set = True


def predict(predictor: SAM2ImagePredictor, points_xy: np.ndarray, device: torch.device):
    coords = torch.as_tensor(points_xy, dtype=torch.float, device=device)[None]
    coords = predictor._transforms.transform_coords(coords, normalize=True, orig_hw=predictor._orig_hw[0])
    labels = torch.ones((1, len(points_xy)), dtype=torch.int, device=device)
    masks, scores, low_res = predictor._predict(coords, labels, None, None, multimask_output=True, return_logits=True)
    return masks[0].float(), scores[0].float(), low_res[0].float()


def ious(mask_logits: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    m = mask_logits > 0.0
    inter = (m & gt).flatten(1).sum(1).double()
    union = (m | gt).flatten(1).sum(1).double()
    return (inter / union.clamp(min=1.0)).cpu().numpy()


def weighted_entropy(low_res_logits: torch.Tensor) -> np.ndarray:
    p = torch.sigmoid(low_res_logits.double()).clamp(1e-6, 1 - 1e-6)
    e = -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))
    num = (p * e).flatten(1).sum(1)
    den = p.flatten(1).sum(1)
    out = torch.where(den > 1e-8, num / den.clamp(min=1e-12), e.flatten(1).mean(1))
    return out.cpu().numpy()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tasks = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks = [t for t in tasks if t["split"] == SLICE]
    by_image: dict[int, list[dict]] = defaultdict(list)
    for t in tasks:
        by_image[int(t["image_id"])].append(t)
    coco = COCO(args.val_annotations)
    model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", args.checkpoint, device=device)
    predictor = SAM2ImagePredictor(model)

    rows = {}
    t0 = time.time()
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.inference_mode(), amp:
        for n, image_id in enumerate(sorted(by_image)):
            items = by_image[image_id]
            image = np.array(Image.open(Path(args.images) / items[0]["file_name"]).convert("RGB"))
            set_image(predictor, image, device)
            for t in items:
                ann = coco.loadAnns([int(t["object_id"])])[0]
                assert int(ann["image_id"]) == image_id
                gt_np = coco.annToMask(ann).astype(bool)
                gt = torch.from_numpy(gt_np).to(device)
                masks, scores, low_res = predict(predictor, np.array([t["point"]], dtype=np.float32), device)
                prop_iou = ious(masks, gt)
                ent = weighted_entropy(low_res)
                rmasks, _, _ = predict(predictor, refined_points(gt_np, t["point"]), device)
                ref_iou = ious(rmasks, gt)
                rows[int(t["object_id"])] = (
                    image_id, prop_iou, float(ref_iou.max()), scores.cpu().numpy(), ent,
                )
            if n % 250 == 0:
                print(f"[{SLICE} targets] image {n}/{len(by_image)} objects {len(rows)} {time.time() - t0:.0f}s", flush=True)

    ids = sorted(rows)
    r6 = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    out = {
        "format": "usam-coco-targets-v1",
        "slice": SLICE,
        "num_objects": len(ids),
        "object_id": ids,
        "image_id": [rows[i][0] for i in ids],
        "proposal_iou": [r6(rows[i][1]) for i in ids],
        "refined_iou": [round(rows[i][2], 6) for i in ids],
        "sam_score": [r6(rows[i][3]) for i in ids],
        "mask_entropy": [r6(rows[i][4]) for i in ids],
        "build": {
            "model": "sam2.1_hiera_large (bf16 autocast)",
            "single_prompt": "data/coco_val_tasks.jsonl point",
            "refined_prompt": f"center point + {N_REFINED - 1} farthest-point samples of the 5x5-eroded GT mask",
            "proposals": "SAM2 multimask_output=True order",
        },
    }
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    best = np.array([max(rows[i][1]) for i in ids])
    ref = np.array([rows[i][2] for i in ids])
    print(f"[{SLICE} targets] {len(ids)} objects; mean best IoU {best.mean():.4f}; "
          f"mean refined IoU {ref.mean():.4f}; {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
