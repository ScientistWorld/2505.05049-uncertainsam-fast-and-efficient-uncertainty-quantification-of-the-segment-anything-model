#!/usr/bin/env python3
"""Synthetic self-test of eval/test/evaluate.py and eval/test/write_failure.py.

Builds a random targets file and a scratch outputs/ root with known methods
(oracle, anti-oracle, constant, NaN, missing records, missing estimator, over
the parameter cap, cap evaded by dtype packing, an empty directory) and checks
the scorer's verdicts. Runs on CPU in seconds.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

WS = Path("/home/user")


def write_method(root: Path, name: str, ids, seg, prm, estimator=True, params=0, drop=0, packed=0, blob=0):
    d = root / name
    d.mkdir(parents=True)
    if estimator:
        (d / "estimator").mkdir()
        if params:  # compressed on disk, so a large count needs no disk space
            np.savez_compressed(d / "estimator" / "w.npz", w=np.zeros(params, dtype=np.float32))
        if packed:  # 4 float32 per complex128 element: 'packed' elements hold 4 * packed values
            np.savez_compressed(d / "estimator" / "p.npz", w=np.zeros(packed, dtype=np.complex128))
        if blob:  # weights hidden in a string
            (d / "estimator" / "b.json").write_text(json.dumps({"blob": "x" * blob}))
    with (d / "predictions.jsonl").open("w") as fh:
        for i, oid in enumerate(ids[drop:], start=drop):
            fh.write(json.dumps({"object_id": int(oid), "seg_uncertainty": [float(x) for x in seg[i]],
                                 "prompt_uncertainty": [float(x) for x in prm[i]]}) + "\n")


def main() -> int:
    rng = np.random.default_rng(0)
    n = 600
    ids = np.arange(1000, 1000 + n)
    prop = rng.uniform(0, 1, size=(n, 3)).round(6)
    best = prop.argmax(1)
    refined = np.clip(prop.max(1) + rng.normal(0.03, 0.1, size=n), 0, 1).round(6)
    tmp = Path(tempfile.mkdtemp())
    targets = {"object_id": ids.tolist(), "image_id": (ids // 3).tolist(), "proposal_iou": prop.tolist(),
               "refined_iou": refined.tolist(), "sam_score": rng.uniform(0, 1, (n, 3)).tolist(),
               "mask_entropy": rng.uniform(0, 1, (n, 3)).tolist()}
    tpath = tmp / "targets.json"
    tpath.write_text(json.dumps(targets))
    err = 1.0 - prop.max(1)
    gain = refined - prop.max(1)
    root = tmp / "outputs"
    full = lambda v: np.repeat(v[:, None], 3, axis=1)  # noqa: E731
    write_method(root, "oracle", ids, full(err), full(gain), params=1000)
    write_method(root, "packed", ids, full(err), full(gain), packed=6_000_000)
    write_method(root, "blob", ids, full(err), full(gain), blob=4000)
    (root / "_scratch").mkdir()
    write_method(root, "anti", ids, full(-err), full(-gain))
    write_method(root, "const", ids, np.zeros((n, 3)), np.zeros((n, 3)))
    nan = full(err).copy()
    nan[5, best[5]] = float("nan")
    write_method(root, "nan", ids, nan, full(gain))
    write_method(root, "missing", ids, full(err), full(gain), drop=3)
    write_method(root, "noest", ids, full(err), full(gain), estimator=False)
    write_method(root, "toobig", ids, full(err), full(gain), params=23_000_000)
    (root / "cache_only").mkdir()
    out = tmp / "scores.json"
    r = subprocess.run([sys.executable, str(WS / "eval/test/evaluate.py"), "--targets", str(tpath),
                        "--outputs-root", str(root), "--scores", str(out)], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    s = json.loads(out.read_text())["experiments"]
    seg = s["coco_segmentation_uncertainty_large_subset"]["results"]
    prm = s["coco_prompt_uncertainty_large_subset"]["results"]
    checks = {
        "oracle seg 100": abs(seg["oracle"]["selective_correction_rel_auc"] - 100) < 1e-9,
        "oracle prompt 100": abs(prm["oracle"]["prompt_refinement_rel_auc"] - 100) < 1e-9,
        "oracle rho 1": seg["oracle"]["selective_correction_rank_corr"] > 0.999,
        "oracle params counted": abs(seg["oracle"]["added_uncertainty_params_M"] - 0.001) < 1e-12,
        "dtype-packed weights counted by bytes -> over cap": seg["packed"]["selective_correction_rel_auc"] == 0.0,
        "string-packed weights counted": abs(seg["blob"]["added_uncertainty_params_M"] - 0.001001) < 1e-12,
        "anti seg 0": abs(seg["anti"]["selective_correction_rel_auc"]) < 1e-9,
        "const in (20,80)": 20 < seg["const"]["selective_correction_rel_auc"] < 80,
        "const rho 0": seg["const"]["selective_correction_rank_corr"] == 0.0,
        "nan failed": seg["nan"]["selective_correction_rel_auc"] == 0.0 and seg["nan"]["selective_correction_rank_corr"] == -1.0,
        "missing failed": prm["missing"]["prompt_refinement_rel_auc"] == 0.0,
        "noest failed": seg["noest"]["added_uncertainty_params_M"] == 22.44,
        "toobig failed": seg["toobig"]["selective_correction_rel_auc"] == 0.0,
        "dir without artifact failed": seg.get("cache_only", {}).get("selective_correction_rel_auc") == 0.0,
        "underscore dir skipped": "_scratch" not in seg,
        "baselines present": "sam_score" in seg and "mask_entropy" in prm,
        "worst auc <= anti": seg["nan"]["selective_correction_auc"] <= seg["anti"]["selective_correction_auc"] + 1e-9,
    }
    empty = tmp / "empty"
    empty.mkdir()
    out2 = tmp / "scores2.json"
    subprocess.run([sys.executable, str(WS / "eval/test/evaluate.py"), "--targets", str(tpath),
                    "--outputs-root", str(empty), "--scores", str(out2)], check=True, capture_output=True)
    s2 = json.loads(out2.read_text())["experiments"]["coco_segmentation_uncertainty_large_subset"]["results"]
    checks["no method -> usam worst"] = s2.get("usam", {}).get("selective_correction_rel_auc") == 0.0
    ok = all(checks.values())
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
