#!/usr/bin/env python3
"""Evaluate uncertainty rankings from method-produced prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
SEGMENTATION_EXPERIMENT = "coco_segmentation_uncertainty_large_subset"
MLP_PARAMS_M = 0.525825


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/usam_coco_large/predictions.jsonl")
    parser.add_argument("--scores", default="scoring/scores.json")
    return parser.parse_args()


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


def selective_correction_auc(ious: np.ndarray, uncertainty: np.ndarray) -> float:
    """AUC of mIoU when correcting the most uncertain instances first."""
    n = len(ious)
    order = np.argsort(-uncertainty)
    corrected = ious.copy()
    xs = np.linspace(0.0, 1.0, n + 1)
    ys = [float(corrected.mean())]
    for idx in order:
        corrected[idx] = 1.0
        ys.append(float(corrected.mean()))
    return float(np.trapezoid(np.asarray(ys), xs))


def method_metrics(ious: np.ndarray, uncertainty: np.ndarray, oracle_auc: float, worst_auc: float) -> tuple[float, float]:
    auc = selective_correction_auc(ious, uncertainty)
    denom = oracle_auc - worst_auc
    rel_auc = 0.0 if abs(denom) < 1e-12 else 100.0 * (auc - worst_auc) / denom
    return float(auc * 100.0), float(rel_auc)


def main() -> None:
    args = parse_args()
    predictions_path = (WORKSPACE / args.predictions).resolve()
    scores_path = (WORKSPACE / args.scores).resolve()
    records = read_predictions(predictions_path)

    ious = np.asarray([rec["iou"] for rec in records], dtype=np.float64)
    true_error = 1.0 - ious
    oracle_auc = selective_correction_auc(ious, true_error)
    worst_auc = selective_correction_auc(ious, -true_error)

    segmentation_methods = {
        "sam_score": ("uncertainty_sam_score", 0.0),
        "mask_entropy": ("uncertainty_mask_entropy", 0.0),
        "usam_iou_large": ("uncertainty_usam_iou_large", MLP_PARAMS_M),
    }
    segmentation_results = {}
    for method_name, (field, params_m) in segmentation_methods.items():
        uncertainty = np.asarray([rec[field] for rec in records], dtype=np.float64)
        auc, rel_auc = method_metrics(ious, uncertainty, oracle_auc, worst_auc)
        segmentation_results[method_name] = {
            "selective_correction_rel_auc": rel_auc,
            "selective_correction_auc": auc,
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
        }
    }

    scores = {
        "experiments": experiments
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
