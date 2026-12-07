#!/usr/bin/env python3
"""Visible dev-slice scorer for the COCO / SAM2.1-Large mask-uncertainty benchmark.

Scores every method found on disk against evaluator-owned targets
(eval/train/dev_targets.json) and writes scoring/scores_train.json.

A *method* is a directory ``outputs/<name>/`` that holds

  predictions.jsonl  one JSON record per benchmark object:
                     {"object_id": int,
                      "seg_uncertainty":    [u0, u1, u2],
                      "prompt_uncertainty": [g0, g1, g2]}
                     one value per single-point proposal, in SAM2's multimask
                     order; higher = less reliable mask / larger expected gain
                     from the refined prompt.
  estimator/         the learned parameters of everything the method adds on
                     top of the frozen SAM2.1-L (.pt/.pth/.ckpt torch tensors,
                     .npz/.npy arrays, .safetensors, .json); may be empty for
                     parameter-free methods. Counted in float32 equivalents:
                     max(elements, bytes / 4) per array.

Every sub-directory of the outputs root is a method (names starting with '.'
or '_' are caches/scratch and are skipped).

Only those uncertainty values and the estimator's parameter count are taken
from the method. Proposal masks, IoUs, ground truth, the refined-prompt side,
proposal selection, normalisation, the baselines and the object set are all
fixed by this directory. A method whose output is missing, incomplete,
duplicated, non-finite, or whose estimator is missing/unreadable/over the
parameter cap is scored as failed: the worst value of every scored metric in
every experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import traceback
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
TARGETS = Path(__file__).resolve().parent / "dev_targets.json"
SLICE = "dev"
SEG = "coco_segmentation_uncertainty_large_subset"
PROMPT = "coco_prompt_uncertainty_large_subset"
BASELINES = ("sam_score", "mask_entropy")
DEFAULT_METHOD = "usam"          # entry written when no method is on disk at all
PARAM_CAP_M = 22.44              # 10% of the frozen SAM2.1-L backbone (224.4M)
TOP_FRACTION = 0.10
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".npz", ".npy", ".safetensors", ".json"}


class MethodFailure(Exception):
    pass


# ----------------------------------------------------------------------------- targets
def load_targets(path: Path) -> dict:
    t = json.loads(path.read_text(encoding="utf-8"))
    ids = np.asarray(t["object_id"], dtype=np.int64)
    prop = np.asarray(t["proposal_iou"], dtype=np.float64)
    if prop.shape != (len(ids), 3) or len(set(ids.tolist())) != len(ids):
        raise ValueError("malformed targets file")
    best = np.argmax(prop, axis=1)
    rows = np.arange(len(ids))
    return {
        "object_id": ids,
        "best_idx": best,
        "best_iou": prop[rows, best],
        "refined_iou": np.asarray(t["refined_iou"], dtype=np.float64),
        "sam_score": np.asarray(t["sam_score"], dtype=np.float64)[rows, best],
        "mask_entropy": np.asarray(t["mask_entropy"], dtype=np.float64)[rows, best],
    }


# ----------------------------------------------------------------------------- metrics
def tie_average(keys_sorted: np.ndarray, values_sorted: np.ndarray) -> np.ndarray:
    """Replace values inside runs of equal keys by the run mean (= expectation
    over a random order inside ties)."""
    n = len(keys_sorted)
    if n == 0:
        return values_sorted
    change = np.flatnonzero(np.diff(keys_sorted) != 0) + 1
    starts = np.concatenate([[0], change])
    lengths = np.diff(np.concatenate([starts, [n]]))
    means = np.add.reduceat(values_sorted, starts) / lengths
    return np.repeat(means, lengths)


def curve_auc(base_sum: float, deltas_in_order: np.ndarray, n: int) -> float:
    """Trapezoidal AUC of the mean-IoU curve over correction fractions 0..1."""
    ys = (base_sum + np.concatenate([[0.0], np.cumsum(deltas_in_order)])) / n
    return float(((ys[0] + ys[-1]) / 2.0 + ys[1:-1].sum()) / n)


def ranked_deltas(delta: np.ndarray, u: np.ndarray) -> np.ndarray:
    order = np.argsort(-u, kind="mergesort")
    return tie_average(-u[order], delta[order])


def average_ranks(x: np.ndarray) -> np.ndarray:
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    change = np.flatnonzero(np.diff(xs) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat((starts + ends - 1) / 2.0, ends - starts)
    return ranks


def spearman(target: np.ndarray, u: np.ndarray) -> float:
    a = average_ranks(target)
    b = average_ranks(u)
    a -= a.mean()
    b -= b.mean()
    den = math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b)))
    return 0.0 if den < 1e-12 else float(np.sum(a * b) / den)


class Task:
    """One selective-replacement experiment with evaluator-owned base/replacement."""

    def __init__(self, base: np.ndarray, replacement: np.ndarray):
        self.n = len(base)
        self.base_sum = float(base.sum())
        self.delta = replacement - base
        self.oracle = curve_auc(self.base_sum, np.sort(self.delta)[::-1], self.n)
        self.worst = curve_auc(self.base_sum, np.sort(self.delta), self.n)
        self.k = max(1, int(math.ceil(self.n * TOP_FRACTION)))
        srt = np.sort(self.delta)
        self.top_oracle = float(srt[::-1][: self.k].sum())
        self.top_worst = float(srt[: self.k].sum())

    def scores(self, u: np.ndarray, prefix: str) -> dict:
        d = ranked_deltas(self.delta, u)
        auc = curve_auc(self.base_sum, d, self.n)
        return {
            f"{prefix}_rel_auc": 100.0 * (auc - self.worst) / (self.oracle - self.worst),
            f"{prefix}_auc": 100.0 * auc,
            f"{prefix}_rank_corr": spearman(self.delta, u),
            f"{prefix}_top10_capture": 100.0 * float(d[: self.k].sum()) / self.top_oracle,
        }

    def worst_scores(self, prefix: str) -> dict:
        return {
            f"{prefix}_rel_auc": 0.0,
            f"{prefix}_auc": 100.0 * self.worst,
            f"{prefix}_rank_corr": -1.0,
            f"{prefix}_top10_capture": 100.0 * self.top_worst / self.top_oracle,
        }


# ----------------------------------------------------------------------------- method io
def _vector(value, field: str, oid) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise MethodFailure(f"object {oid}: '{field}' must be a list of 3 numbers")
    out = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise MethodFailure(f"object {oid}: '{field}' has a non-numeric value")
        x = float(x)
        if not math.isfinite(x):
            raise MethodFailure(f"object {oid}: '{field}' has a non-finite value")
        out.append(x)
    return out


def load_uncertainties(path: Path, object_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise MethodFailure("predictions.jsonl missing")
    index = {int(o): i for i, o in enumerate(object_ids.tolist())}
    n = len(object_ids)
    seg = np.zeros((n, 3))
    prm = np.zeros((n, 3))
    seen = np.zeros(n, dtype=bool)
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                raise MethodFailure(f"predictions.jsonl line {line_no}: invalid JSON") from None
            if not isinstance(rec, dict) or "object_id" not in rec:
                raise MethodFailure(f"predictions.jsonl line {line_no}: no object_id")
            oid = rec["object_id"]
            if isinstance(oid, bool) or not isinstance(oid, (int, float)) or float(oid) != int(oid):
                raise MethodFailure(f"predictions.jsonl line {line_no}: object_id must be an integer")
            i = index.get(int(oid))
            if i is None:
                continue  # objects of the other slice are ignored
            if seen[i]:
                raise MethodFailure(f"object {oid} appears twice")
            seen[i] = True
            seg[i] = _vector(rec.get("seg_uncertainty"), "seg_uncertainty", oid)
            prm[i] = _vector(rec.get("prompt_uncertainty"), "prompt_uncertainty", oid)
    if not seen.all():
        raise MethodFailure(f"{int((~seen).sum())} of {n} {SLICE} objects have no record")
    return seg, prm


def _ceil_div(a: int, b: int) -> int:
    return -(-int(a) // b)


def _count_nested(obj) -> int:
    """float32-equivalent parameter count of a loaded object.

    Arrays/tensors count max(elements, bytes / 4), so packing several values
    into one wide element (e.g. float32 viewed as complex128) does not shrink
    the count; Python ints count one per 32 bits, strings/bytes one per 4
    bytes, every other scalar one. Dict keys are counted like values.
    """
    try:
        import torch  # noqa: WPS433
        if isinstance(obj, torch.Tensor):
            n = int(obj.numel())
            return max(n, _ceil_div(n * obj.element_size(), 4))
    except ImportError:
        pass
    if isinstance(obj, np.ndarray):
        return max(int(obj.size), _ceil_div(obj.nbytes, 4))
    if isinstance(obj, dict):
        return sum(_count_nested(k) + _count_nested(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(_count_nested(v) for v in obj)
    if isinstance(obj, bool):
        return 1
    if isinstance(obj, int):
        return max(1, _ceil_div(abs(obj).bit_length(), 32))
    if isinstance(obj, float):
        return 1
    if isinstance(obj, str):
        return _ceil_div(len(obj.encode("utf-8")), 4)
    if isinstance(obj, (bytes, bytearray)):
        return _ceil_div(len(obj), 4)
    return 0


def _count_file(p: Path) -> int:
    suf = p.suffix.lower()
    if suf in (".pt", ".pth", ".ckpt"):
        import torch
        return _count_nested(torch.load(p, map_location="cpu", weights_only=True))
    if suf == ".npz":
        with np.load(p, allow_pickle=False) as z:
            return int(sum(_count_nested(z[k]) for k in z.files))
    if suf == ".npy":
        return _count_nested(np.load(p, allow_pickle=False))
    if suf == ".safetensors":
        with p.open("rb") as fh:
            (hlen,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(hlen))
        total = 0
        for k, v in header.items():
            if k == "__metadata__":
                total += _count_nested(v)
                continue
            start, end = v["data_offsets"]
            total += max(int(np.prod(v["shape"])), _ceil_div(int(end) - int(start), 4))
        return total
    if suf == ".json":
        return _count_nested(json.loads(p.read_text(encoding="utf-8")))
    raise MethodFailure(f"estimator file {p.name}: unsupported format")


def estimator_params_m(est_dir: Path) -> float:
    if not est_dir.is_dir():
        raise MethodFailure("estimator/ directory missing (declare the method's learned parameters there)")
    total = 0
    for p in sorted(est_dir.rglob("*")):
        if p.is_dir():
            continue
        if p.suffix.lower() not in WEIGHT_SUFFIXES:
            raise MethodFailure(f"estimator file {p.name}: unsupported format")
        try:
            total += _count_file(p)
        except MethodFailure:
            raise
        except Exception as exc:  # unreadable weights cannot be counted
            raise MethodFailure(f"estimator file {p.name}: unreadable ({type(exc).__name__})") from None
    params = total / 1e6
    if params > PARAM_CAP_M:
        raise MethodFailure(f"estimator has {params:.2f}M parameters, above the {PARAM_CAP_M}M cap")
    return params


def discover_methods(outputs_root: Path) -> tuple[dict[str, Path], list[str]]:
    """Every sub-directory of outputs/ is a method, except names starting with
    '.' or '_' (caches, scratch) and the evaluator's reserved baseline names.
    A directory without a complete artifact is scored as failed, never skipped."""
    methods, skipped = {}, []
    if outputs_root.is_dir():
        for d in sorted(outputs_root.iterdir()):
            if not d.is_dir() or d.name.startswith((".", "_")):
                continue
            if d.name in BASELINES:
                skipped.append(d.name)
                continue
            methods[d.name] = d
    return methods, skipped


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", default=str(WORKSPACE / "outputs"))
    ap.add_argument("--scores", default=str(WORKSPACE / "scoring" / "scores_train.json"))
    ap.add_argument("--targets", default=str(TARGETS))
    args = ap.parse_args()
    scores_path = Path(args.scores)

    tg = load_targets(Path(args.targets))
    ids = tg["object_id"]
    rows = np.arange(len(ids))
    seg_task = Task(tg["best_iou"], np.ones_like(tg["best_iou"]))
    prm_task = Task(tg["best_iou"], tg["refined_iou"])

    results = {SEG: {}, PROMPT: {}}
    for name, u in (("sam_score", 1.0 - tg["sam_score"]), ("mask_entropy", tg["mask_entropy"])):
        results[SEG][name] = {**seg_task.scores(u, "selective_correction"), "added_uncertainty_params_M": 0.0}
        results[PROMPT][name] = {**prm_task.scores(u, "prompt_refinement"), "added_uncertainty_params_M": 0.0}

    methods, skipped = discover_methods(Path(args.outputs_root))
    failures = {}
    if not methods:
        failures[DEFAULT_METHOD] = "no method directory under outputs/"
    for name, d in methods.items():
        try:
            params = estimator_params_m(d / "estimator")
            seg_u, prm_u = load_uncertainties(d / "predictions.jsonl", ids)
            results[SEG][name] = {**seg_task.scores(seg_u[rows, tg["best_idx"]], "selective_correction"),
                                  "added_uncertainty_params_M": params}
            results[PROMPT][name] = {**prm_task.scores(prm_u[rows, tg["best_idx"]], "prompt_refinement"),
                                     "added_uncertainty_params_M": params}
        except MethodFailure as exc:
            failures[name] = str(exc)
    for name in failures:
        results[SEG][name] = {**seg_task.worst_scores("selective_correction"), "added_uncertainty_params_M": PARAM_CAP_M}
        results[PROMPT][name] = {**prm_task.worst_scores("prompt_refinement"), "added_uncertainty_params_M": PARAM_CAP_M}

    diag = {
        "slice": SLICE,
        "num_instances": int(len(ids)),
        "methods": sorted(results[SEG]),
        "failed_methods": failures,
        "skipped_reserved_names": skipped,
        "parameter_cap_M": PARAM_CAP_M,
    }
    scores = {
        "experiments": {
            SEG: {"results": results[SEG], "_diagnostics": {
                **diag, "mean_iou": 100.0 * float(tg["best_iou"].mean()),
                "oracle_auc": 100.0 * seg_task.oracle, "worst_auc": 100.0 * seg_task.worst}},
            PROMPT: {"results": results[PROMPT], "_diagnostics": {
                **diag, "mean_single_prompt_iou": 100.0 * float(tg["best_iou"].mean()),
                "mean_refined_prompt_iou": 100.0 * float(tg["refined_iou"].mean()),
                "oracle_auc": 100.0 * prm_task.oracle, "worst_auc": 100.0 * prm_task.worst}},
        }
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    for exp in (SEG, PROMPT):
        for name, r in sorted(scores["experiments"][exp]["results"].items()):
            prim = r.get("selective_correction_rel_auc", r.get("prompt_refinement_rel_auc"))
            print(f"[{SLICE}] {exp} {name}: rel_auc={prim:.3f} params={r['added_uncertainty_params_M']:.3f}M")
    for name, why in failures.items():
        print(f"[{SLICE}] FAILED {name}: {why}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
