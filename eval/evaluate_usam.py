#!/usr/bin/env python3
"""Evaluate uncertainty rankings from method-produced prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils


WORKSPACE = Path(__file__).resolve().parents[1]
SEGMENTATION_EXPERIMENT = "coco_segmentation_uncertainty_large_subset"
PROMPT_EXPERIMENT = "coco_prompt_uncertainty_large_subset"
MLP_PARAMS_M = 0.525825
TOP_FRACTION = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/usam_coco_large/predictions.jsonl")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--coco-root", default="data/downloads/coco")
    parser.add_argument("--max-images", type=int, default=1200)
    parser.add_argument("--max-instances", type=int, default=4096)
    parser.add_argument("--min-area", type=float, default=1024.0)
    return parser.parse_args()


def declared_targets() -> set[str]:
    """Return experiment ids declared in scoring/TARGETS.md, if present."""
    targets_path = WORKSPACE / "scoring" / "TARGETS.md"
    if not targets_path.exists():
        return set()
    targets = set()
    for line in targets_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            target = line[3:].strip()
            if target:
                targets.add(target)
    return targets


def read_predictions(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing method predictions: {path}")
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No prediction records found in {path}")
    return records


def select_annotations(coco: COCO, max_images: int, max_instances: int, min_area: float) -> list[tuple[dict, dict]]:
    selected: list[tuple[dict, dict]] = []
    total = 0
    for image_id in sorted(coco.getImgIds()):
        ann_ids = coco.getAnnIds(imgIds=[image_id], iscrowd=False)
        anns = [
            ann
            for ann in coco.loadAnns(ann_ids)
            if ann.get("area", 0.0) >= min_area and ann.get("bbox", [0, 0, 0, 0])[2] > 0 and ann.get("bbox", [0, 0, 0, 0])[3] > 0
        ]
        if not anns:
            continue
        remaining = max_instances - total
        if remaining <= 0:
            break
        image_info = coco.loadImgs([image_id])[0]
        selected.extend((image_info, ann) for ann in anns[:remaining])
        total += min(len(anns), remaining)
        if len({img["id"] for img, _ in selected}) >= max_images or total >= max_instances:
            break
    return selected


def decode_rle(rle: dict) -> np.ndarray:
    encoded = {"size": rle["size"], "counts": rle["counts"].encode("ascii")}
    return mask_utils.decode(encoded).astype(bool)


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(pred, gt).sum() / union)


def verify_and_measure(records: list[dict], coco: COCO, expected_items: list[tuple[dict, dict]]) -> dict[str, np.ndarray]:
    if len(records) != len(expected_items):
        raise ValueError(f"Expected {len(expected_items)} prediction records, found {len(records)}")

    values: dict[str, list[float]] = {
        "best_iou": [],
        "sam_uncertainty": [],
        "entropy_uncertainty": [],
        "usam_iou_uncertainty": [],
        "refined_iou": [],
        "prompt_sam_uncertainty": [],
        "prompt_entropy_uncertainty": [],
        "prompt_gap_uncertainty": [],
    }

    for record, (_, ann) in zip(records, expected_items):
        if int(record["image_id"]) != int(ann["image_id"]) or int(record["ann_id"]) != int(ann["id"]):
            raise ValueError(
                "Prediction record order/subset mismatch: "
                f"got image={record['image_id']} ann={record['ann_id']}, "
                f"expected image={ann['image_id']} ann={ann['id']}"
            )
        gt = coco.annToMask(ann).astype(bool)
        proposal_masks = [decode_rle(rle) for rle in record["proposal_rles"]]
        proposal_ious = np.asarray([mask_iou(mask, gt) for mask in proposal_masks], dtype=np.float64)
        if len(proposal_ious) == 0:
            raise ValueError(f"No proposals for ann_id={ann['id']}")
        chosen = int(np.argmax(proposal_ious))

        sam_scores = np.asarray(record["proposal_sam_scores"], dtype=np.float64)
        entropies = np.asarray(record["proposal_mask_entropies"], dtype=np.float64)
        usam_iou = np.asarray(record["proposal_usam_iou_large"], dtype=np.float64)
        prompt_gap = np.asarray(record["proposal_usam_prompt_gap"], dtype=np.float64)
        for name, arr in {
            "proposal_sam_scores": sam_scores,
            "proposal_mask_entropies": entropies,
            "proposal_usam_iou_large": usam_iou,
            "proposal_usam_prompt_gap": prompt_gap,
        }.items():
            if len(arr) != len(proposal_ious):
                raise ValueError(f"{name} length mismatch for ann_id={ann['id']}")

        refined_masks = [decode_rle(rle) for rle in record["refined_prompt_rles"]]
        refined_ious = np.asarray([mask_iou(mask, gt) for mask in refined_masks], dtype=np.float64)
        if len(refined_ious) == 0:
            raise ValueError(f"No refined-prompt proposals for ann_id={ann['id']}")

        values["best_iou"].append(float(proposal_ious[chosen]))
        values["sam_uncertainty"].append(float(1.0 - sam_scores[chosen]))
        values["entropy_uncertainty"].append(float(entropies[chosen]))
        values["usam_iou_uncertainty"].append(float(1.0 - usam_iou[chosen]))
        values["refined_iou"].append(float(refined_ious.max()))
        values["prompt_sam_uncertainty"].append(float(1.0 - sam_scores[chosen]))
        values["prompt_entropy_uncertainty"].append(float(entropies[chosen]))
        values["prompt_gap_uncertainty"].append(float(prompt_gap[chosen]))

    return {key: np.asarray(val, dtype=np.float64) for key, val in values.items()}


def selective_replacement_auc(base: np.ndarray, replacement: np.ndarray, uncertainty: np.ndarray) -> float:
    """AUC of mIoU when replacing the most uncertain instances first."""
    n = len(base)
    order = np.argsort(-uncertainty)
    corrected = base.copy()
    xs = np.linspace(0.0, 1.0, n + 1)
    ys = [float(corrected.mean())]
    for idx in order:
        corrected[idx] = replacement[idx]
        ys.append(float(corrected.mean()))
    return float(np.trapezoid(np.asarray(ys), xs))


def method_metrics(base: np.ndarray, replacement: np.ndarray, uncertainty: np.ndarray, oracle_auc: float, worst_auc: float) -> tuple[float, float]:
    auc = selective_replacement_auc(base, replacement, uncertainty)
    denom = oracle_auc - worst_auc
    rel_auc = 0.0 if abs(denom) < 1e-12 else 100.0 * (auc - worst_auc) / denom
    return float(auc * 100.0), float(rel_auc)


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def rank_correlation(target: np.ndarray, uncertainty: np.ndarray) -> float:
    target_ranks = rankdata(target)
    uncertainty_ranks = rankdata(uncertainty)
    target_centered = target_ranks - target_ranks.mean()
    uncertainty_centered = uncertainty_ranks - uncertainty_ranks.mean()
    denom = np.sqrt(np.sum(target_centered**2) * np.sum(uncertainty_centered**2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(target_centered * uncertainty_centered) / denom)


def top_fraction_capture(target: np.ndarray, uncertainty: np.ndarray, fraction: float = TOP_FRACTION) -> float:
    k = max(1, int(np.ceil(len(target) * fraction)))
    selected = np.argsort(-uncertainty)[:k]
    oracle = np.argsort(-target)[:k]
    denom = float(np.sum(target[oracle]))
    if abs(denom) < 1e-12:
        return 0.0
    return float(100.0 * np.sum(target[selected]) / denom)


def main() -> None:
    args = parse_args()
    predictions_path = (WORKSPACE / args.predictions).resolve()
    scores_path = (WORKSPACE / args.scores).resolve()
    coco_root = (WORKSPACE / args.coco_root).resolve()
    records = read_predictions(predictions_path)
    coco = COCO(str(coco_root / "annotations" / "instances_val2017.json"))
    expected_items = select_annotations(coco, args.max_images, args.max_instances, args.min_area)
    measured = verify_and_measure(records, coco, expected_items)

    ious = measured["best_iou"]
    perfect_replacement = np.ones_like(ious)
    true_error = perfect_replacement - ious
    oracle_auc = selective_replacement_auc(ious, perfect_replacement, true_error)
    worst_auc = selective_replacement_auc(ious, perfect_replacement, -true_error)

    segmentation_methods = {
        "sam_score": ("sam_uncertainty", 0.0),
        "mask_entropy": ("entropy_uncertainty", 0.0),
        "usam_iou_large": ("usam_iou_uncertainty", MLP_PARAMS_M),
    }
    segmentation_results = {}
    for method_name, (field, params_m) in segmentation_methods.items():
        uncertainty = measured[field]
        auc, rel_auc = method_metrics(ious, perfect_replacement, uncertainty, oracle_auc, worst_auc)
        segmentation_results[method_name] = {
            "selective_correction_rel_auc": rel_auc,
            "selective_correction_auc": auc,
            "selective_correction_rank_corr": rank_correlation(true_error, uncertainty),
            "selective_correction_top10_capture": top_fraction_capture(true_error, uncertainty),
            "added_mlp_params_M": float(params_m),
        }

    refined_ious = measured["refined_iou"]
    prompt_gain = refined_ious - ious
    prompt_oracle_auc = selective_replacement_auc(ious, refined_ious, prompt_gain)
    prompt_worst_auc = selective_replacement_auc(ious, refined_ious, -prompt_gain)
    prompt_methods = {
        "sam_score": ("prompt_sam_uncertainty", 0.0),
        "mask_entropy": ("prompt_entropy_uncertainty", 0.0),
        "usam_prompt_gap": ("prompt_gap_uncertainty", MLP_PARAMS_M),
    }
    prompt_results = {}
    for method_name, (field, params_m) in prompt_methods.items():
        uncertainty = measured[field]
        auc, rel_auc = method_metrics(ious, refined_ious, uncertainty, prompt_oracle_auc, prompt_worst_auc)
        prompt_results[method_name] = {
            "prompt_refinement_rel_auc": rel_auc,
            "prompt_refinement_auc": auc,
            "prompt_refinement_rank_corr": rank_correlation(prompt_gain, uncertainty),
            "prompt_refinement_top10_capture": top_fraction_capture(prompt_gain, uncertainty),
            "added_mlp_params_M": float(params_m),
        }

    experiments = {
        SEGMENTATION_EXPERIMENT: {
            "results": segmentation_results,
            "_diagnostics": {
                "oracle_auc": float(oracle_auc * 100.0),
                "worst_auc": float(worst_auc * 100.0),
                "mean_iou": float(ious.mean() * 100.0),
                "num_instances": len(records),
                "predictions": str(predictions_path.relative_to(WORKSPACE)),
            },
        },
        PROMPT_EXPERIMENT: {
            "results": prompt_results,
            "_diagnostics": {
                "oracle_auc": float(prompt_oracle_auc * 100.0),
                "worst_auc": float(prompt_worst_auc * 100.0),
                "mean_single_prompt_iou": float(ious.mean() * 100.0),
                "mean_refined_prompt_iou": float(refined_ious.mean() * 100.0),
                "num_instances": len(records),
                "predictions": str(predictions_path.relative_to(WORKSPACE)),
            },
        }
    }
    missing_targets = sorted(declared_targets() - set(experiments))
    if missing_targets:
        raise ValueError(
            "Evaluator did not produce target experiment(s) declared in scoring/TARGETS.md: "
            + ", ".join(missing_targets)
        )

    scores = {
        "experiments": experiments
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
