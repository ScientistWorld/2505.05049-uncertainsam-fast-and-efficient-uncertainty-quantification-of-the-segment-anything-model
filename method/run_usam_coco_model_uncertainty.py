#!/usr/bin/env python3
"""Run the paper's Tiny-to-Large UncertainSAM model-uncertainty setting."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils
from tqdm import tqdm


WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "method" / "sam2"))
sys.path.insert(0, str(WORKSPACE / "method" / "UncertainSAM"))

from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402
from usam.patch_sam2 import patch_sam2  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", default="data/downloads/coco")
    parser.add_argument("--tiny-checkpoint", default="data/downloads/sam2.1_hiera_tiny.pt")
    parser.add_argument("--large-checkpoint", default="data/downloads/sam2.1_hiera_large.pt")
    parser.add_argument("--mlp-dir", default="method/UncertainSAM/models/mlps/sam2.1")
    parser.add_argument("--output-dir", default="outputs/usam_coco_model_uncertainty")
    parser.add_argument("--max-images", type=int, default=1200)
    parser.add_argument("--max-instances", type=int, default=4096)
    parser.add_argument("--min-area", type=float, default=1024.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def encode_mask(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def prompt_from_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Cannot create a point prompt from an empty mask.")
    coords = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    center = coords.mean(axis=0)
    nearest = coords[int(np.argmin(np.sum((coords - center) ** 2, axis=1)))]
    return nearest[None, :].astype(np.float32)


def mean_binary_entropy(logits: np.ndarray) -> float:
    clipped = np.clip(logits.astype(np.float64), -40.0, 40.0)
    prob = 1.0 / (1.0 + np.exp(-clipped))
    eps = 1e-8
    entropy = -(prob * np.log2(prob + eps) + (1.0 - prob) * np.log2(1.0 - prob + eps))
    denom = float(prob.sum())
    if denom <= eps:
        return float(entropy.mean())
    return float(np.sum((prob / denom) * entropy))


def select_annotations(coco: COCO, max_images: int, max_instances: int, min_area: float) -> list[tuple[dict, list[dict]]]:
    selected: list[tuple[dict, list[dict]]] = []
    total = 0
    for image_id in sorted(coco.getImgIds()):
        ann_ids = coco.getAnnIds(imgIds=[image_id], iscrowd=False)
        anns = [
            ann
            for ann in coco.loadAnns(ann_ids)
            if ann.get("area", 0.0) >= min_area
            and ann.get("bbox", [0, 0, 0, 0])[2] > 0
            and ann.get("bbox", [0, 0, 0, 0])[3] > 0
        ]
        if not anns:
            continue
        remaining = max_instances - total
        if remaining <= 0:
            break
        selected.append((coco.loadImgs([image_id])[0], anns[:remaining]))
        total += min(len(anns), remaining)
        if len(selected) >= max_images or total >= max_instances:
            break
    return selected


def load_predictor(cfg_name: str, checkpoint: Path, mlp_dir: Path, device: torch.device) -> SAM2ImagePredictor:
    sam_model = build_sam2(cfg_name, str(checkpoint.resolve()), device=device)
    predictor = SAM2ImagePredictor(sam_model)
    patch_sam2(predictor, str(mlp_dir.resolve()))
    return predictor


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    coco_root = (WORKSPACE / args.coco_root).resolve()
    ann_path = coco_root / "annotations" / "instances_val2017.json"
    image_root = coco_root / "val2017"
    out_dir = (WORKSPACE / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    if not ann_path.exists():
        raise FileNotFoundError(f"Missing COCO annotations: {ann_path}")
    if not image_root.exists():
        raise FileNotFoundError(f"Missing COCO val images: {image_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp_dir = (WORKSPACE / args.mlp_dir).resolve()
    tiny_predictor = load_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        WORKSPACE / args.tiny_checkpoint,
        mlp_dir,
        device,
    )
    large_predictor = load_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        WORKSPACE / args.large_checkpoint,
        mlp_dir,
        device,
    )
    available_heads = set(getattr(tiny_predictor.model.sam_mask_decoder, "regression_models", {}).keys())
    if "model_gap" not in available_heads:
        raise FileNotFoundError(f"Missing official UncertainSAM model_gap head in {mlp_dir}")

    coco = COCO(str(ann_path))
    work_items = select_annotations(coco, args.max_images, args.max_instances, args.min_area)

    records = []
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with torch.inference_mode(), amp_ctx:
        for image_info, anns in tqdm(work_items, desc="USAM COCO model gap"):
            image = np.array(Image.open(image_root / image_info["file_name"]).convert("RGB"))
            tiny_predictor.set_image(image)
            large_predictor.set_image(image)
            for ann in anns:
                gt = coco.annToMask(ann).astype(bool)
                if not gt.any():
                    continue
                point_coords = prompt_from_mask(gt)
                point_labels = np.array([1], dtype=np.int32)

                tiny_masks, tiny_scores, tiny_logits, tiny_mlp = tiny_predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                    return_logits=True,
                )
                large_masks, _, _, _ = large_predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                    return_logits=False,
                )

                tiny_bool = np.asarray(tiny_masks) > tiny_predictor.mask_threshold
                large_bool = np.asarray(large_masks) > large_predictor.mask_threshold
                model_gap = np.asarray(tiny_mlp["model_gap"], dtype=np.float64).reshape(-1)
                record = {
                    "image_id": int(image_info["id"]),
                    "ann_id": int(ann["id"]),
                    "category_id": int(ann["category_id"]),
                    "area": float(ann["area"]),
                    "tiny_proposal_rles": [encode_mask(mask) for mask in tiny_bool],
                    "tiny_proposal_sam_scores": [float(v) for v in np.asarray(tiny_scores, dtype=np.float64).reshape(-1)],
                    "tiny_proposal_mask_entropies": [mean_binary_entropy(logit) for logit in np.asarray(tiny_logits)],
                    "tiny_proposal_usam_model_gap": [float(v) for v in model_gap],
                    "large_proposal_rles": [encode_mask(mask) for mask in large_bool],
                    "num_proposals": int(len(tiny_bool)),
                }
                records.append(record)

    with pred_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    metadata = {
        "backbones": ["sam2.1_hiera_tiny", "sam2.1_hiera_large"],
        "uncertainty_heads": ["model_gap"],
        "num_instances": len(records),
        "prediction_file": str(pred_path.relative_to(WORKSPACE)),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {len(records)} model-uncertainty predictions to {pred_path}")


if __name__ == "__main__":
    main()
