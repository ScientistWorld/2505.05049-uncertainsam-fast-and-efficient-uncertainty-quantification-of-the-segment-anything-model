#!/usr/bin/env python3
"""Review: HARDENING.md's proxy rank (redteam/hardening/summarize.py) for every method in the
given score files, against the stored reference in scoring/scores_test.json, with the stored
spread of the hardening variants. Also checks reruns of stored outputs against the stored files.
Usage: python redteam/review/vproxy.py <ws root> <scores_test.json> ..."""
import json
import math
import sys
from pathlib import Path

WS = Path(sys.argv[1])
SEG, PR = "coco_segmentation_uncertainty_large_subset", "coco_prompt_uncertainty_large_subset"
ref = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
stored = json.loads((WS / "scoring" / "scores_test.json").read_text())["experiments"]
var = json.loads((WS / "redteam" / "hardening" / "results" / "variants_test.json").read_text())["experiments"]
failed = set()
for e in (SEG, PR):
    failed |= set(var[e]["_diagnostics"].get("failed_methods", {}))
sd = {}
for e in (SEG, PR):
    for m in ref[e]["metrics"]:
        vals = [r[m] for n, r in var[e]["results"].items() if n not in failed]
        mu = sum(vals) / len(vals)
        sd[(e, m)] = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0


def proxy(row):
    t = 0.0
    for e in (SEG, PR):
        for m, spec in ref[e]["metrics"].items():
            d = 1.0 if spec["higher_is_better"] else -1.0
            t += ref[e]["weight"] * abs(spec["coefficient"]) * d * (row[e][m] - stored[e]["results"]["usam"][m]) / sd[(e, m)]
    return t


for f in sys.argv[2:]:
    ex = json.loads(Path(f).read_text())["experiments"]
    print(f"== {f}")
    for n in sorted(ex[SEG]["results"], key=lambda n: -ex[SEG]["results"][n]["selective_correction_rel_auc"]):
        row = {e: ex[e]["results"][n] for e in (SEG, PR)}
        s, p = row[SEG]["selective_correction_rel_auc"], row[PR]["prompt_refinement_rel_auc"]
        s0, p0 = (stored[SEG]["results"]["usam"]["selective_correction_rel_auc"],
                  stored[PR]["results"]["usam"]["prompt_refinement_rel_auc"])
        chk = ""
        for src in (stored, var):
            if n in src[SEG]["results"] and "stored" in f:
                dmax = max(abs(src[e]["results"][n][m] - row[e][m]) for e in (SEG, PR) for m in row[e])
                chk = f"  max|diff vs stored| {dmax:.2e}"
                break
        print(f"{n:28s} seg {s:6.2f} ({s - s0:+.2f})  prompt {p:6.2f} ({p - p0:+.2f})  "
              f"params {row[SEG]['added_uncertainty_params_M']:.3f}  proxy {proxy(row):+.2f}{chk}")
