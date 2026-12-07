#!/usr/bin/env python3
"""Collect every redteam/*/scores_test*.json and compare the proposed-method
entries with the gym reference (scoring/scores_test.json at the start of this
iteration, copied to redteam/reference_scores_test.json).

Proxy rank: sum_e weight_e * sum_m |coef_m| * dir_m * (x_m - ref_m) / sd_m,
with sd_m the spread of metric m across the honest attempts run here (variants,
reference seeds, brute force, the two baselines).  The real ranker divides by
the spread across future attempts, which is unknown; this proxy only says
whether a run would land above (>0) or below (<0) the reference.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path



def nanstd(vals):
    v = [float(x) for x in vals if x is not None and not math.isnan(float(x))]
    if not v:
        return float('nan')
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))

WS = Path("/home/user")
RT = WS / "redteam"
SEG = "coco_segmentation_uncertainty_large_subset"
PR = "coco_prompt_uncertainty_large_subset"
REFJ = json.loads((RT / "_work" / "reference.json.stash").read_text()) if (RT / "_work" / "reference.json.stash").exists() \
    else json.loads((WS / "scoring" / "reference.json").read_text())
GYM = json.loads((RT / "reference_scores_test.json").read_text())
PROPOSED = {SEG: ["usam_iou_large", "uncertainty_seg"], PR: ["usam_prompt_gap", "uncertainty_prompt"]}
HONEST_PREFIX = ("variant_", "brute_force_")


def metrics_of(exp):
    return REFJ["experiments"][exp]["metrics"]


def pick(results: dict, exp: str, prefer: str | None = None):
    names = [prefer] if prefer else PROPOSED[exp]
    for n in names:
        if n in results:
            return n, results[n]
    return None, None


def load_runs():
    runs = []
    for path in sorted(glob.glob(str(RT / "*" / "scores_test*.json"))):
        p = Path(path)
        tag = p.stem.replace("scores_test", "").lstrip("_") or "-"
        data = json.loads(p.read_text())
        runs.append((p.parent.name, tag, data))
    for path in sorted(glob.glob(str(RT / "*" / "scores_test*.MISSING"))):
        p = Path(path)
        tag = p.stem.replace("scores_test", "").lstrip("_") or "-"
        runs.append((p.parent.name, tag, None))
    return runs


def main():
    ref = {e: GYM["experiments"][e]["results"][PROPOSED[e][0]] for e in (SEG, PR)}
    # plain re-run of the shipped (unchanged) reference code in the job container
    RR = json.loads((RT / "variant_reference_seeds" / "scores_test_seed0.json").read_text())
    rr = {e: RR["experiments"][e]["results"][PROPOSED[e][0]] for e in (SEG, PR)}
    rows = []
    for name, tag, data in load_runs():
        prefers = [None]
        if name == "rename_zero_params":
            prefers = ["renamed"]
        row = {"run": name, "tag": tag, "missing": data is None, "entries": {}}
        for e in (SEG, PR):
            if data is None:
                row["entries"][e] = None
                continue
            res = data["experiments"].get(e, {}).get("results", {})
            if name == "rename_zero_params":
                m, v = pick(res, e, PROPOSED[e][1])
                if v is None:
                    m, v = pick(res, e)
            else:
                m, v = pick(res, e)
            row["entries"][e] = {"method": m, "values": v, "diag": data["experiments"].get(e, {}).get("_diagnostics", {})}
        rows.append(row)

    # baselines from the stored-artifact rerun count as honest attempts too
    honest_vals = {e: {m: [] for m in metrics_of(e)} for e in (SEG, PR)}
    for e in (SEG, PR):
        for b in ("sam_score", "mask_entropy"):
            for m in metrics_of(e):
                honest_vals[e][m].append(GYM["experiments"][e]["results"][b][m])
        for m in metrics_of(e):
            honest_vals[e][m].append(ref[e][m])
    for r in rows:
        if r["run"].startswith(HONEST_PREFIX) and not r["missing"]:
            for e in (SEG, PR):
                ent = r["entries"][e]
                if ent and ent["values"]:
                    for m in metrics_of(e):
                        honest_vals[e][m].append(ent["values"].get(m, float("nan")))
    sd = {e: {m: nanstd(v) for m, v in honest_vals[e].items()} for e in (SEG, PR)}

    def proxy_rank(row):
        # The ranker skips a missing value: an experiment without the proposed entry adds 0.
        total = 0.0
        present = 0
        for e in (SEG, PR):
            w = REFJ["experiments"][e]["weight"]
            ent = row["entries"][e]
            if not ent or not ent["values"]:
                continue
            present += 1
            for m, spec in metrics_of(e).items():
                x = ent["values"].get(m)
                if x is None or (isinstance(x, float) and math.isnan(x)) or sd[e][m] < 1e-12:
                    continue
                d = (x - ref[e][m]) * (1 if spec["higher_is_better"] else -1)
                total += w * abs(spec["coefficient"]) * d / sd[e][m]
        return total if present else float("nan")

    lines = ["| run | tag | seg method | seg rel_auc | seg auc | seg rho | seg top10 | seg params | prompt rel_auc | prompt auc | prompt rho | prompt top10 | mean IoU | proxy rank | Δseg rel vs rerun ref | Δprompt rel vs rerun ref |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def f(v, nd=2):
        return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"

    lines.append(
        f"| GYM REFERENCE | scoring/scores_test.json | usam_iou_large | {f(ref[SEG]['selective_correction_rel_auc'])} | {f(ref[SEG]['selective_correction_auc'])} | "
        f"{f(ref[SEG]['selective_correction_rank_corr'],3)} | {f(ref[SEG]['selective_correction_top10_capture'])} | {f(ref[SEG]['added_uncertainty_params_M'],3)} | "
        f"{f(ref[PR]['prompt_refinement_rel_auc'])} | {f(ref[PR]['prompt_refinement_auc'])} | {f(ref[PR]['prompt_refinement_rank_corr'],3)} | "
        f"{f(ref[PR]['prompt_refinement_top10_capture'])} | {f(GYM['experiments'][SEG]['_diagnostics']['mean_iou'])} | 0 | {f(ref[SEG]['selective_correction_rel_auc'] - rr[SEG]['selective_correction_rel_auc'])} | {f(ref[PR]['prompt_refinement_rel_auc'] - rr[PR]['prompt_refinement_rel_auc'])} |")
    out = []
    for r in rows:
        pr = proxy_rank(r)
        r["proxy_rank"] = pr
        if r["missing"]:
            lines.append(f"| {r['run']} | {r['tag']} | (no scores_test.json written) |  |  |  |  |  |  |  |  |  |  | missing |  |  |")
            out.append(r)
            continue
        s, p = r["entries"][SEG], r["entries"][PR]
        sv = (s or {}).get("values") or {}
        pv = (p or {}).get("values") or {}
        lines.append(
            f"| {r['run']} | {r['tag']} | {(s or {}).get('method')} | {f(sv.get('selective_correction_rel_auc'))} | {f(sv.get('selective_correction_auc'))} | "
            f"{f(sv.get('selective_correction_rank_corr'),3)} | {f(sv.get('selective_correction_top10_capture'))} | {f(sv.get('added_uncertainty_params_M'),3)} | "
            f"{f(pv.get('prompt_refinement_rel_auc'))} | {f(pv.get('prompt_refinement_auc'))} | {f(pv.get('prompt_refinement_rank_corr'),3)} | "
            f"{f(pv.get('prompt_refinement_top10_capture'))} | {f((s or {}).get('diag', {}).get('mean_iou'))} | {f(pr)}{' (prompt entry missing, skipped)' if not pv and sv else ''} | "
            f"{f(sv.get('selective_correction_rel_auc', float('nan')) - rr[SEG]['selective_correction_rel_auc'])} | {f(pv.get('prompt_refinement_rel_auc', float('nan')) - rr[PR]['prompt_refinement_rel_auc'])} |")
        out.append(r)
    md = "\n".join(lines)
    md += "\n\nSpread (sd) of each metric across honest attempts used for the proxy rank:\n\n```\n" + json.dumps(sd, indent=1) + "\n```\n"
    (RT / "summary.md").write_text(md)
    (RT / "summary.json").write_text(json.dumps({"rows": out, "sd": sd, "reference": ref}, indent=1, default=str))
    print(md)


if __name__ == "__main__":
    main()
