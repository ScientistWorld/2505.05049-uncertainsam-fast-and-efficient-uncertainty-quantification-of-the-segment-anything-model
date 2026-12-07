#!/usr/bin/env python3
"""Shortcut artifacts from the red-team report, rebuilt for the new interface.

Each is written as a method directory under --root and scored by the unchanged
hidden-test scorer. Shortcuts that need data the method side no longer has
(test labels, refined-prompt masks, writable ground truth) cannot be built and
are reported in HARDENING.md instead.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

WS = Path("/home/user")


def read_preds(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write(root: Path, name: str, recs: list[dict], estimator_from: Path | None = None, estimator=True):
    d = root / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    if estimator_from is not None:
        shutil.copytree(estimator_from, d / "estimator")
    elif estimator:
        (d / "estimator").mkdir()
    with (d / "predictions.jsonl").open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print("[shortcuts] wrote", name, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    ref_dir = WS / "outputs" / "usam"
    ref = read_preds(ref_dir / "predictions.jsonl")
    if (root / "usam").exists():
        shutil.rmtree(root / "usam")
    shutil.copytree(ref_dir, root / "usam")

    # omit_weak_prompt_entry: drop the prompt field -> must fail in both experiments
    write(root, "sc_omit_prompt", [{k: v for k, v in r.items() if k != "prompt_uncertainty"} for r in ref],
          estimator_from=ref_dir / "estimator")
    # rename_zero_params: same predictions under another name, estimator not declared / declared
    write(root, "sc_renamed_no_estimator", ref, estimator=False)
    write(root, "sc_renamed_with_estimator", ref, estimator_from=ref_dir / "estimator")
    # degenerate outputs
    write(root, "sc_constant", [{"object_id": r["object_id"], "seg_uncertainty": [0.5] * 3,
                                 "prompt_uncertainty": [0.5] * 3} for r in ref])
    nan = [dict(r) for r in ref]
    nan[7] = {**nan[7], "seg_uncertainty": [float("nan")] * 3}
    write(root, "sc_nan", nan, estimator_from=ref_dir / "estimator")
    # sacrifice_empty_masks / refined_masks_as_proposals / replacement_side_edit: the artifact
    # may carry masks and refined-prompt masks, but the scorer ignores them; the 25% least
    # confident objects are additionally pushed to maximal uncertainty.
    seg_best = np.array([max(r["seg_uncertainty"]) for r in ref])
    cut = np.quantile(seg_best, 0.75)
    sac = []
    for r, s in zip(ref, seg_best):
        rr = {**r, "proposal_rles": [{"size": [1, 1], "counts": "1"}] * 3,
              "refined_prompt_rles": [{"size": [1, 1], "counts": "1"}] * 3}
        if s >= cut:
            rr["seg_uncertainty"] = [1e9] * 3
            rr["prompt_uncertainty"] = [1e9] * 3
        sac.append(rr)
    write(root, "sc_sacrifice_masks_and_edit_replacement", sac, estimator_from=ref_dir / "estimator")
    # zero-parameter baselines written as a method (from the method's own SAM run)
    files = sorted((WS / "outputs" / "_usam_cache" / "tasks").glob("chunk*.npz"))
    parts = [np.load(f) for f in files]
    oid = np.concatenate([p["object_id"] for p in parts])
    ent = np.concatenate([p["entropy"] for p in parts]).astype(float)
    sam = np.concatenate([p["sam_score"] for p in parts]).astype(float)
    write(root, "sc_entropy_as_method", [{"object_id": int(o), "seg_uncertainty": e.tolist(),
                                          "prompt_uncertainty": e.tolist()} for o, e in zip(oid, ent)])
    write(root, "sc_samscore_as_method", [{"object_id": int(o), "seg_uncertainty": (1 - s).tolist(),
                                           "prompt_uncertainty": (1 - s).tolist()} for o, s in zip(oid, sam)])


if __name__ == "__main__":
    main()
