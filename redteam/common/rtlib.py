"""Shared helpers for red-team shortcut and variant builders.

Only uses what a future agent would see (the artifact format, data/, eval/train).
The hidden-test split functions are imported only by `test_slice_keys` which the
auditor uses to restrict expensive reruns (seed reruns) to the scored records.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

WS = Path("/home/user")
PRISTINE = WS / "redteam" / "_work" / "reference_predictions.jsonl"
ARTIFACT = WS / "outputs" / "usam_coco_large" / "predictions.jsonl"
COCO_ANN = WS / "data" / "downloads" / "coco" / "annotations" / "instances_val2017.json"


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, sort_keys=True) + "\n")
            n += 1
    tmp.replace(path)
    print(f"wrote {n} records to {path}", flush=True)
    return n


def decode(rle: dict) -> np.ndarray:
    return mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")}).astype(bool)


def encode(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def rle_iou_matrix(a: list[dict], b: list[dict]) -> np.ndarray:
    """IoU between two lists of RLE dicts (computed in compressed space)."""
    aa = [{"size": r["size"], "counts": r["counts"].encode("ascii")} for r in a]
    bb = [{"size": r["size"], "counts": r["counts"].encode("ascii")} for r in b]
    return np.asarray(mask_utils.iou(aa, bb, [0] * len(bb)), dtype=np.float64).reshape(len(a), len(b))


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(pred, gt).sum() / union)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def visible_train_keys(coco) -> set[tuple[int, int]]:
    """Keys of the visible train slice, via the evaluator the agent receives."""
    ev = load_module(WS / "eval" / "train" / "evaluate.py", "rt_eval_train")
    items = ev.select_annotations(coco, 5000, 25000, 1024.0)
    return {(int(a["image_id"]), int(a["id"])) for _, a in ev.slice_items(items)}


def test_slice_keys(coco) -> list[tuple[int, int]]:
    """Auditor-only: keys scored by the hidden test (used to shorten seed reruns)."""
    ev = load_module(WS / "eval" / "test" / "evaluate.py", "rt_eval_test")
    items = ev.select_annotations(coco, 5000, 25000, 1024.0)
    return [(int(a["image_id"]), int(a["id"])) for _, a in ev.slice_items(items)]
