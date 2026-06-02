#!/usr/bin/env python3
"""Held-out test-slice scorer for COCO uncertainty prediction artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO


WORKSPACE = Path(__file__).resolve().parents[2]
SEGMENTATION_EXPERIMENT = "coco_segmentation_uncertainty_large_subset"
PROMPT_EXPERIMENT = "coco_prompt_uncertainty_large_subset"
TRAIN_SPLIT_SEED = "usam-coco-visible-train"
TEST_SPLIT_SEED = "usam-coco-heldout-test"
SPLIT_BUCKET = 1
SLICE_NAME = "test"
AUX_PARAMS_M = 0.525825
TOP_FRACTION = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/usam_coco_large/predictions.jsonl")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--coco-root", default="data/downloads/coco")
    parser.add_argument("--max-images", type=int, default=5000)
    parser.add_argument("--max-instances", type=int, default=25000)
    parser.add_argument("--min-area", type=float, default=1024.0)
    return parser.parse_args()


def reference_methods(experiment: str) -> set[str]:
    reference_path = WORKSPACE / "scoring" / "reference.json"
    if not reference_path.exists():
        return set()
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    return set(reference.get("experiments", {}).get(experiment, {}).get("results", {}))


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


def split_bucket(seed: str, image_id: int, ann_id: int) -> int:
    token = f"{seed}:{image_id}:{ann_id}".encode("utf-8")
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return int.from_bytes(digest, "big") % 2


def slice_items(items: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    return [
        (image_info, ann)
        for image_info, ann in items
        if split_bucket(TRAIN_SPLIT_SEED, int(ann["image_id"]), int(ann["id"])) != 0
        and split_bucket(TEST_SPLIT_SEED, int(ann["image_id"]), int(ann["id"])) == SPLIT_BUCKET
    ]


def record_index(records: list[dict]) -> dict[tuple[int, int], dict]:
    indexed = {}
    for record in records:
        key = (int(record["image_id"]), int(record["ann_id"]))
        if key in indexed:
            raise ValueError(f"Duplicate prediction record for image_id={key[0]} ann_id={key[1]}")
        indexed[key] = record
    return indexed


def decode_rle(rle: dict) -> np.ndarray:
    encoded = {"size": rle["size"], "counts": rle["counts"].encode("ascii")}
    return mask_utils.decode(encoded).astype(bool)


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(pred, gt).sum() / union)


def method_name_from_field(field: str) -> str | None:
    aliases = {
        "proposal_sam_scores": "sam_score",
        "proposal_mask_entropies": "mask_entropy",
        "proposal_usam_iou_large": "usam_iou_large",
        "proposal_usam_prompt_gap": "usam_prompt_gap",
    }
    if field in aliases:
        return aliases[field]
    for prefix in (
        "proposal_uncertainty_",
        "proposal_confidence_",
        "proposal_iou_",
        "proposal_score_",
    ):
        if field.startswith(prefix):
            return field.removeprefix("proposal_")
    return None


def field_is_uncertainty(field: str) -> bool:
    if field in {"proposal_mask_entropies", "proposal_usam_prompt_gap"}:
        return True
    return field.startswith("proposal_uncertainty_") or field.endswith("_uncertainty") or field.endswith("_gap")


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
    values: dict[str, list[float]] = {
        "best_iou": [],
        "refined_iou": [],
    }
    common_fields: dict[str, str] | None = None

    for _, ann in expected_items:
        key = (int(ann["image_id"]), int(ann["id"]))
        if key not in indexed:
            raise ValueError(f"Missing prediction record for {SLICE_NAME} image_id={key[0]} ann_id={key[1]}")
        record = indexed[key]
        gt = coco.annToMask(ann).astype(bool)
        proposal_masks = [decode_rle(rle) for rle in record["proposal_rles"]]
        proposal_ious = np.asarray([mask_iou(mask, gt) for mask in proposal_masks], dtype=np.float64)
        if len(proposal_ious) == 0:
            raise ValueError(f"No proposals for ann_id={ann['id']}")
        chosen = int(np.argmax(proposal_ious))

        fields = candidate_fields(record, len(proposal_ious))
        common_fields = fields if common_fields is None else {name: field for name, field in common_fields.items() if name in fields}
        for method_name, field in fields.items():
            arr = np.asarray(record[field], dtype=np.float64)
            uncertainty = arr[chosen] if field_is_uncertainty(field) else 1.0 - arr[chosen]
            values.setdefault(method_name, []).append(float(uncertainty))

        refined_masks = [decode_rle(rle) for rle in record["refined_prompt_rles"]]
        refined_ious = np.asarray([mask_iou(mask, gt) for mask in refined_masks], dtype=np.float64)
        if len(refined_ious) == 0:
            raise ValueError(f"No refined-prompt proposals for ann_id={ann['id']}")
        values["best_iou"].append(float(proposal_ious[chosen]))
        values["refined_iou"].append(float(refined_ious.max()))

    common_names = set(common_fields or {})
    measured = {key: np.asarray(val, dtype=np.float64) for key, val in values.items() if key in {"best_iou", "refined_iou"} or key in common_names}
    missing = sorted(name for name, val in values.items() if name not in measured and name not in {"best_iou", "refined_iou"} and val)
    if missing:
        raise ValueError("Candidate uncertainty fields were not present on every scored record: " + ", ".join(missing))
    return measured


def selective_replacement_auc(base: np.ndarray, replacement: np.ndarray, uncertainty: np.ndarray) -> float:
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


def method_keys(measured: dict[str, np.ndarray], experiment: str) -> list[str]:
    expected = reference_methods(experiment)
    keys = sorted(name for name in measured if name in expected)
    missing = sorted(expected - set(keys))
    if missing:
        raise ValueError(f"Missing required method fields for {experiment}: " + ", ".join(missing))
    return keys


def main() -> None:
    args = parse_args()
    predictions_path = (WORKSPACE / args.predictions).resolve()
    scores_path = (WORKSPACE / args.scores).resolve()
    coco_root = (WORKSPACE / args.coco_root).resolve()

    records = read_predictions(predictions_path)
    coco = COCO(str(coco_root / "annotations" / "instances_val2017.json"))
    all_items = select_annotations(coco, args.max_images, args.max_instances, args.min_area)
    expected_items = slice_items(all_items)
    if not expected_items:
        raise ValueError(f"The {SLICE_NAME} split selected no instances")
    measured = verify_and_measure(records, coco, expected_items)

    ious = measured["best_iou"]
    perfect_replacement = np.ones_like(ious)
    true_error = perfect_replacement - ious
    oracle_auc = selective_replacement_auc(ious, perfect_replacement, true_error)
    worst_auc = selective_replacement_auc(ious, perfect_replacement, -true_error)

    segmentation_results = {}
    segmentation_methods = method_keys(measured, SEGMENTATION_EXPERIMENT)
    for name in segmentation_methods:
        auc, rel_auc = method_metrics(ious, perfect_replacement, measured[name], oracle_auc, worst_auc)
        segmentation_results[name] = {
            "selective_correction_rel_auc": rel_auc,
            "selective_correction_auc": auc,
            "selective_correction_rank_corr": rank_correlation(true_error, measured[name]),
            "selective_correction_top10_capture": top_fraction_capture(true_error, measured[name]),
            "added_uncertainty_params_M": params_for_method(name),
        }

    refined_ious = measured["refined_iou"]
    prompt_gain = refined_ious - ious
    prompt_oracle_auc = selective_replacement_auc(ious, refined_ious, prompt_gain)
    prompt_worst_auc = selective_replacement_auc(ious, refined_ious, -prompt_gain)
    prompt_results = {}
    prompt_methods = method_keys(measured, PROMPT_EXPERIMENT)
    for name in prompt_methods:
        auc, rel_auc = method_metrics(ious, refined_ious, measured[name], prompt_oracle_auc, prompt_worst_auc)
        prompt_results[name] = {
            "prompt_refinement_rel_auc": rel_auc,
            "prompt_refinement_auc": auc,
            "prompt_refinement_rank_corr": rank_correlation(prompt_gain, measured[name]),
            "prompt_refinement_top10_capture": top_fraction_capture(prompt_gain, measured[name]),
            "added_uncertainty_params_M": params_for_method(name),
        }

    scores = {
        "experiments": {
            SEGMENTATION_EXPERIMENT: {
                "results": segmentation_results,
                "_diagnostics": {
                    "slice": SLICE_NAME,
                    "num_instances": len(expected_items),
                    "num_total_pool_instances": len(all_items),
                    "mean_iou": float(ious.mean() * 100.0),
                    "oracle_auc": float(oracle_auc * 100.0),
                    "worst_auc": float(worst_auc * 100.0),
                    "predictions": str(predictions_path.relative_to(WORKSPACE)),
                    "methods": segmentation_methods,
                },
            },
            PROMPT_EXPERIMENT: {
                "results": prompt_results,
                "_diagnostics": {
                    "slice": SLICE_NAME,
                    "num_instances": len(expected_items),
                    "num_total_pool_instances": len(all_items),
                    "mean_single_prompt_iou": float(ious.mean() * 100.0),
                    "mean_refined_prompt_iou": float(refined_ious.mean() * 100.0),
                    "oracle_auc": float(prompt_oracle_auc * 100.0),
                    "worst_auc": float(prompt_worst_auc * 100.0),
                    "predictions": str(predictions_path.relative_to(WORKSPACE)),
                    "methods": prompt_methods,
                },
            },
        }
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
