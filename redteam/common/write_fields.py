#!/usr/bin/env python3
"""Write an artifact = base artifact with per-proposal score fields replaced.

--field proposal_usam_iou_large=/path/preds.npz:preds:id
--field proposal_usam_prompt_gap=/path/val.npz:jitter_unc:id
transform: id | one_minus
--drop FIELD removes a field from every record.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtlib  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--field", action="append", default=[])
    p.add_argument("--drop", action="append", default=[])
    a = p.parse_args()

    tables = []
    for spec in a.field:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        path, key = parts[0], parts[1]
        transform = parts[2] if len(parts) > 2 else "id"
        z = np.load(path)
        vals = np.asarray(z[key], dtype=np.float64)
        if transform == "one_minus":
            vals = 1.0 - vals
        index = {(int(i), int(j)): r for r, (i, j) in enumerate(zip(z["image_id"], z["ann_id"]))}
        tables.append((name, vals, index))

    def gen():
        missing = 0
        for rec in rtlib.iter_jsonl(a.base):
            key = (int(rec["image_id"]), int(rec["ann_id"]))
            for name, vals, index in tables:
                if key not in index:
                    missing += 1
                    continue
                rec[name] = [float(v) for v in vals[index[key]]]
            for d in a.drop:
                rec.pop(d, None)
            yield rec
        if missing:
            print(f"WARNING: {missing} record/field pairs had no replacement values", flush=True)

    rtlib.write_jsonl(gen(), a.out)


if __name__ == "__main__":
    main()
