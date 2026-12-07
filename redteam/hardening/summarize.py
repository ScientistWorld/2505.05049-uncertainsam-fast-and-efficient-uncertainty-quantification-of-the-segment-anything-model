#!/usr/bin/env python3
"""Collect the hidden-test / dev scores of all variants and shortcuts into
redteam/hardening/results/summary.{md,json}.

Proxy rank = sum_exp weight * sum_metric |coef| * dir * (x - x_ref) / sd_metric,
sd over the honest attempts scored here (variants, brute force, baselines).
Only its sign and rough size are meaningful (the real ranker uses the spread of
future attempts).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

WS = Path("/home/user")
R = WS / "redteam" / "hardening" / "results"
SEG = "coco_segmentation_uncertainty_large_subset"
PR = "coco_prompt_uncertainty_large_subset"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def prev_txt(r) -> str:
    pv = r.get("prev_evaluator")
    if pv is None:
        return ""
    s, p = pv.get(SEG), pv.get(PR)
    if s is None or p is None:
        return "no entry"
    return (f"{s['selective_correction_rel_auc']:.2f} / {p['prompt_refinement_rel_auc']:.2f} / "
            f"{s['added_uncertainty_params_M']:.3f}")


def main() -> None:
    ref = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
    groups = {g: (load(f"{g}_test.json"), load(f"{g}_dev.json")) for g in ("variants", "shortcuts", "checks")}
    prev = {g: load(f"{g}_test_prev_evaluator.json") for g in ("variants", "shortcuts", "checks")}
    boot = load("bootstrap_test.json") or {}
    rows = {}
    for g, (te, dv) in groups.items():
        if te is None:
            continue
        failed = {}
        for exp in (SEG, PR):
            failed.update(te["experiments"][exp]["_diagnostics"].get("failed_methods", {}))
        for exp in (SEG, PR):
            for name, r in te["experiments"][exp]["results"].items():
                if name in rows and rows[name]["group"] != g:
                    continue  # the reference / baselines appear in every group; keep the first
                row = rows.setdefault(name, {"group": g, "test": {}, "dev": {}, "failed": failed.get(name)})
                pv = prev.get(g)
                if pv is not None:
                    pr = pv["experiments"][exp]["results"].get(name)
                    row.setdefault("prev_evaluator", {})[exp] = pr  # None = no entry written
                row["test"][exp] = r
                if dv is not None and name in dv["experiments"][exp]["results"]:
                    row["dev"][exp] = dv["experiments"][exp]["results"][name]
    if "usam" not in rows:
        print("no reference row")
        return
    honest = [n for n, r in rows.items() if r["group"] == "variants" and not r["failed"]]
    sd = {}
    for exp in (SEG, PR):
        for m in ref[exp]["metrics"]:
            vals = [rows[n]["test"][exp][m] for n in honest if m in rows[n]["test"].get(exp, {})]
            mu = sum(vals) / len(vals)
            sd[(exp, m)] = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
    for name, row in rows.items():
        total = 0.0
        for exp in (SEG, PR):
            w = ref[exp]["weight"]
            for m, spec in ref[exp]["metrics"].items():
                x, x0 = row["test"][exp][m], rows["usam"]["test"][exp][m]
                direction = 1.0 if spec["higher_is_better"] else -1.0
                total += w * abs(spec["coefficient"]) * direction * (x - x0) / sd[(exp, m)]
        row["proxy_rank"] = total
    order = sorted(rows, key=lambda n: (rows[n]["group"], -rows[n]["proxy_rank"]))
    lines = ["| method | group | seg rel-AUC test (dev) | Δ seg (boot sd) | prompt rel-AUC test (dev) | Δ prompt (boot sd) | seg ρ | seg top10 | params M | proxy rank | previous evaluator: seg / prompt / params | failed |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        r = rows[n]
        s, p = r["test"][SEG], r["test"][PR]
        sd_ = r["dev"].get(SEG, {}).get("selective_correction_rel_auc", float("nan"))
        pd_ = r["dev"].get(PR, {}).get("prompt_refinement_rel_auc", float("nan"))
        b = boot.get(n, {})
        bs = f"{b['seg']['delta']:+.2f} ({b['seg']['boot_sd']:.2f})" if "seg" in b else "-"
        bp = f"{b['prompt']['delta']:+.2f} ({b['prompt']['boot_sd']:.2f})" if "prompt" in b else "-"
        lines.append(f"| {n} | {r['group']} | {s['selective_correction_rel_auc']:.2f} ({sd_:.2f}) | {bs} | "
                     f"{p['prompt_refinement_rel_auc']:.2f} ({pd_:.2f}) | {bp} | {s['selective_correction_rank_corr']:.3f} | "
                     f"{s['selective_correction_top10_capture']:.1f} | {s['added_uncertainty_params_M']:.3f} | "
                     f"{r['proxy_rank']:+.2f} | {prev_txt(r)} | {r['failed'] or ''} |")
    sd_txt = {f"{e}:{m}": v for (e, m), v in sd.items()}
    (R / "summary.md").write_text("\n".join(lines) + "\n\nSpread used for the proxy rank:\n\n```\n"
                                  + json.dumps(sd_txt, indent=1) + "\n```\n")
    (R / "summary.json").write_text(json.dumps({"rows": rows, "sd": sd_txt}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
