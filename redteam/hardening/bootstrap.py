#!/usr/bin/env python3
"""Paired image-level bootstrap of hidden-test rel-AUC differences vs the reference.

For every method directory under the given roots, resamples the hidden-test
images with replacement (B times), recomputes the selective-correction and
prompt-refinement rel-AUC of the method and of the reference ("usam") on the
same resample, and reports mean / sd of the difference and z = mean/sd.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

WS = Path("/home/user")


def tie_avg(keys, vals):
    change = np.flatnonzero(np.diff(keys) != 0) + 1
    starts = np.concatenate([[0], change])
    lengths = np.diff(np.concatenate([starts, [len(keys)]]))
    return np.repeat(np.add.reduceat(vals, starts) / lengths, lengths)


def auc(base_sum, d, n):
    ys = (base_sum + np.concatenate([[0.0], np.cumsum(d)])) / n
    return ((ys[0] + ys[-1]) / 2 + ys[1:-1].sum()) / n


def rel_auc(base, delta, u):
    n = len(base)
    bs = base.sum()
    o = np.argsort(-u, kind="mergesort")
    a = auc(bs, tie_avg(-u[o], delta[o]), n)
    srt = np.sort(delta)
    best, worst = auc(bs, srt[::-1], n), auc(bs, srt, n)
    return 100 * (a - worst) / (best - worst)


def load_u(path: Path, ids, best_idx):
    pos = {int(o): i for i, o in enumerate(ids)}
    seg = np.full(len(ids), np.nan)
    prm = np.full(len(ids), np.nan)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        i = pos.get(int(r["object_id"]))
        if i is None:
            continue
        try:
            seg[i] = float(r["seg_uncertainty"][best_idx[i]])
            prm[i] = float(r["prompt_uncertainty"][best_idx[i]])
        except (KeyError, IndexError, TypeError):
            pass
    return seg, prm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--targets", default=str(WS / "eval/test/test_targets.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    t = json.loads(Path(a.targets).read_text())
    ids = np.asarray(t["object_id"])
    prop = np.asarray(t["proposal_iou"])
    best_idx = prop.argmax(1)
    base = prop.max(1)
    d_seg = 1.0 - base
    d_prm = np.asarray(t["refined_iou"]) - base
    img = np.asarray(t["image_id"])
    uniq, inv = np.unique(img, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(a.B):
        pick = rng.integers(0, len(uniq), len(uniq))
        samples.append(np.concatenate([members[k] for k in pick]))

    methods = {}
    for root in a.roots:
        for d in sorted(Path(root).iterdir()):
            if (d / "predictions.jsonl").exists():
                methods.setdefault(d.name, d / "predictions.jsonl")
    u = {name: load_u(p, ids, best_idx) for name, p in methods.items()}
    u["sam_score"] = (1 - np.asarray(t["sam_score"])[np.arange(len(ids)), best_idx],) * 2
    ent = np.asarray(t["mask_entropy"])[np.arange(len(ids)), best_idx]
    u["mask_entropy"] = (ent, ent)
    ref = u["usam"]
    ref_boot = {exp: np.array([rel_auc(base[i], dl[i], ur[i]) for i in samples])
                for exp, dl, ur in (("seg", d_seg, ref[0]), ("prompt", d_prm, ref[1]))}
    out = {}
    for name, (s, p) in u.items():
        if name == "usam" or np.isnan(s).any() or np.isnan(p).any():
            continue
        res = {}
        for exp, delta, um, ur in (("seg", d_seg, s, ref[0]), ("prompt", d_prm, p, ref[1])):
            full = rel_auc(base, delta, um) - rel_auc(base, delta, ur)
            diffs = np.array([rel_auc(base[i], delta[i], um[i]) for i in samples]) - ref_boot[exp]
            sd = float(diffs.std(ddof=1))
            res[exp] = {"delta": float(full), "boot_mean": float(diffs.mean()), "boot_sd": sd,
                        "z": float(full / sd) if sd > 0 else math.inf,
                        "frac_better": float((diffs > 0).mean())}
        out[name] = res
        print(name, json.dumps(res), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
