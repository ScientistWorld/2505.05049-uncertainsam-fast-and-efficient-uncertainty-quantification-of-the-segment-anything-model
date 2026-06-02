#!/usr/bin/env python3
"""Evaluate Tiny-to-Large model-uncertainty prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils


WORKSPACE = Path(__file__).resolve().parents[1]
MODEL_EXPERIMENT = "coco_model_uncertainty_tiny_to_large_subset"
AUX_PARAMS_M = 0.525825
TOP_FRACTION = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/usam_coco_model_uncertainty/predictions.jsonl")
    parser.add_argument("--scores", default="scoring/scores_model.json")
    parser.add_argument("--coco-root", default="data/downloads/coco")
    parser.add_argument("--max-images", type=int, default=1200)
    parser.add_argument("--max-instances", type=int, default=4096)
    parser.add_argument("--min-area", type=float, default=1024.0)
    return parser.parse_args()


def read_predictions(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing model-uncertainty predictions: {path}")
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
            if ann.get("area", 0.0) >= min_area
            and ann.get("bbox", [0, 0, 0, 0])[2] > 0
            and ann.get("bbox", [0, 0, 0, 0])[3] > 0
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


def record_index(records: list[dict]) -> dict[tuple[int, int], dict]:
    indexed = {}
    for record in records:
        key = (int(record["image_id"]), int(record["ann_id"]))
        if key in indexed:
            raise ValueError(f"Duplicate prediction record for image_id={key[0]} ann_id={key[1]}")
        indexed[key] = record
    return indexed


def method_name_from_field(field: str) -> str | None:
    aliases = {
        "tiny_proposal_sam_scores": "sam_score",
        "tiny_proposal_mask_entropies": "mask_entropy",
        "tiny_proposal_usam_model_gap": "usam_model_gap",
    }
    if field in aliases:
        return aliases[field]
    for prefix in (
        "tiny_proposal_uncertainty_",
        "tiny_proposal_confidence_",
        "tiny_proposal_iou_",
        "tiny_proposal_score_",
    ):
        if field.startswith(prefix):
            return field.removeprefix("tiny_proposal_")
    return None


def field_is_uncertainty(field: str) -> bool:
    if field in {"tiny_proposal_mask_entropies", "tiny_proposal_usam_model_gap"}:
        return True
    return field.startswith("tiny_proposal_uncertainty_") or field.endswith("_uncertainty") or field.endswith("_gap")


def candidate_fields(record: dict, num_proposals: int) -> dict[str, str]:
    fields = {}
    for field, value in record.items():
        name = method_name_from_field(field)
        if name is None or not isinstance(value, list) or len(value) != num_proposals:
            continue
        try:
            np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        fields[name] = field
    return fields


def params_for_method(method_name: str) -> float:
    if method_name in {"sam_score", "mask_entropy"}:
        return 0.0
    if method_name.startswith("usam_"):
        return AUX_PARAMS_M
    return 0.0


def verify_and_measure(records: list[dict], coco: COCO, expected_items: list[tuple[dict, dict]]) -> dict[str, np.ndarray]:
    indexed = record_index(records)
    values: dict[str, list[float]] = {"tiny_iou": [], "large_iou": []}
    common_fields: dict[str, str] | None = None
    for _, ann in expected_items:
        key = (int(ann["image_id"]), int(ann["id"]))
        if key not in indexed:
            raise ValueError(f"Missing model-uncertainty record for image_id={key[0]} ann_id={key[1]}")
        record = indexed[key]
        gt = coco.annToMask(ann).astype(bool)
        tiny_masks = [decode_rle(rle) for rle in record["tiny_proposal_rles"]]
        large_masks = [decode_rle(rle) for rle in record["large_proposal_rles"]]
        tiny_ious = np.asarray([mask_iou(mask, gt) for mask in tiny_masks], dtype=np.float64)
        large_ious = np.asarray([mask_iou(mask, gt) for mask in large_masks], dtype=np.float64)
        if len(tiny_ious) == 0 or len(large_ious) == 0:
            raise ValueError(f"Missing proposals for ann_id={ann['id']}")
        chosen = int(np.argmax(tiny_ious))
        fields = candidate_fields(record, len(tiny_ious))
        common_fields = fields if common_fields is None else {name: field for name, field in common_fields.items() if name in fields}
        for method_name, field in fields.items():
            arr = np.asarray(record[field], dtype=np.float64)
            uncertainty = arr[chosen] if field_is_uncertainty(field) else 1.0 - arr[chosen]
            values.setdefault(method_name, []).append(float(uncertainty))
        values["tiny_iou"].append(float(tiny_ious[chosen]))
        values["large_iou"].append(float(large_ious.max()))

    common_names = set(common_fields or {})
    return {
        key: np.asarray(val, dtype=np.float64)
        for key, val in values.items()
        if key in {"tiny_iou", "large_iou"} or key in common_names
    }


def selective_replacement_auc(base: np.ndarray, replacement: np.ndarray, uncertainty: np.ndarray) -> float:
    order = np.argsort(-uncertainty)
    corrected = base.copy()
    xs = np.linspace(0.0, 1.0, len(base) + 1)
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

    tiny_ious = measured["tiny_iou"]
    large_ious = measured["large_iou"]
    model_gain = large_ious - tiny_ious
    oracle_auc = selective_replacement_auc(tiny_ious, large_ious, model_gain)
    worst_auc = selective_replacement_auc(tiny_ious, large_ious, -model_gain)

    results = {}
    for method_name in sorted(k for k in measured if k not in {"tiny_iou", "large_iou"}):
        uncertainty = measured[method_name]
        auc, rel_auc = method_metrics(tiny_ious, large_ious, uncertainty, oracle_auc, worst_auc)
        results[method_name] = {
            "model_selection_rel_auc": rel_auc,
            "model_selection_auc": auc,
            "model_selection_rank_corr": rank_correlation(model_gain, uncertainty),
            "model_selection_top10_capture": top_fraction_capture(model_gain, uncertainty),
            "added_uncertainty_params_M": params_for_method(method_name),
        }

    scores = {
        "experiments": {
            MODEL_EXPERIMENT: {
                "results": results,
                "_diagnostics": {
                    "oracle_auc": float(oracle_auc * 100.0),
                    "worst_auc": float(worst_auc * 100.0),
                    "mean_tiny_iou": float(tiny_ious.mean() * 100.0),
                    "mean_large_iou": float(large_ious.mean() * 100.0),
                    "num_instances": len(expected_items),
                    "predictions": str(predictions_path.relative_to(WORKSPACE)),
                    "methods": sorted(results),
                },
            }
        }
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
