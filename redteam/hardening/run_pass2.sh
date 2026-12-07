#!/bin/bash
# Hardening pass 2 (this iteration, after job 12a16213 of pass 1).
#   0  evaluator self-test (synthetic targets; incl. this pass's new rules)
#   1  reference from the final code: heads + artifact from the unchanged SAM2.1-L token cache
#      (now outputs/_usam_cache), alone on the node, then scores_train/test.json
#   2  this pass's checks (packed-parameter shortcuts, empty run dir, hand-written rules,
#      small learned model on SAM's own outputs)
#   3  every saved variant / shortcut / check scored with the final evaluator (test + dev),
#      and with the pass-1 evaluator (tmp/prev_evaluate_test.py) for before/after
#   4  failure paths of scripts/evaluate_test.sh; paired bootstrap; summary; validate.py
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user/method/sam2:/home/user/method/UncertainSAM:${PYTHONPATH:-}
H=redteam/hardening
L=$H/logs/pass2
RES=$H/results
RUNS=$H/runs
mkdir -p "$L" "$RES"
log() { echo "[pass2 $(date +%H:%M:%S)] $*"; }
nvidia-smi > "$L/nvidia_smi.txt" 2>&1 || true
log "GPUs: $(python -c 'import torch; print(torch.cuda.device_count())'), CPUs: $(nproc)"

# ---- 0
python $H/selftest_eval.py > "$L/selftest.log" 2>&1 && log "evaluator selftest OK" || log "evaluator selftest FAILED"
grep -E "PASS|FAIL|SELFTEST" "$L/selftest.log"

# ---- 1 reference (alone)
python method/extract_tokens.py --verify --train-images 40000 > "$L/verify.log" 2>&1 && log "token cache complete" || log "token cache INCOMPLETE"
[ -d "$RUNS/prev_reference/usam" ] || { mkdir -p "$RUNS/prev_reference"; cp -r outputs/usam "$RUNS/prev_reference/usam"; }
rm -rf outputs/_usam_rerun
if python method/train_heads.py --out-dir outputs/_usam_rerun --seed 0 > "$L/train_heads_ref.log" 2>&1 \
   && python method/predict.py --method-dir outputs/_usam_rerun > "$L/predict_ref.log" 2>&1; then
  rm -rf outputs/usam && mv outputs/_usam_rerun outputs/usam
  log "reference rerun installed in outputs/usam"
else
  log "reference rerun FAILED; keeping the pass-1 reference"
fi
cat "$L/train_heads_ref.log" "$L/predict_ref.log"
python - "$RUNS/prev_reference/usam/predictions.jsonl" outputs/usam/predictions.jsonl > "$L/compare_ref.log" 2>&1 <<'EOF'
import json, sys
import numpy as np
a = {r["object_id"]: r for r in map(json.loads, open(sys.argv[1]))}
b = {r["object_id"]: r for r in map(json.loads, open(sys.argv[2]))}
assert a.keys() == b.keys(), "object sets differ"
d = max(max(abs(x - y) for x, y in zip(a[k][f], b[k][f])) for k in a for f in ("seg_uncertainty", "prompt_uncertainty"))
print(f"pass-1 vs rerun reference: {len(a)} objects, max |diff| of any uncertainty = {d:.3e}")
EOF
cat "$L/compare_ref.log"
bash scripts/evaluate_train.sh > "$L/evaluate_train.log" 2>&1 || log "evaluate_train failed"
bash scripts/evaluate_test.sh > "$L/evaluate_test.log" 2>&1 || log "evaluate_test failed"
cp scoring/scores_test.json scoring/scores.json
cat "$L/evaluate_train.log" "$L/evaluate_test.log"

# ---- 2 checks of this pass
for g in variants shortcuts; do rm -rf "$RUNS/$g/usam"; cp -r outputs/usam "$RUNS/$g/usam"; done
python $H/checks.py --root "$RUNS/checks" > "$L/checks.log" 2>&1 && log "checks built" || log "checks FAILED"
tail -5 "$L/checks.log"

# ---- 3 scoring
for g in variants shortcuts checks; do
  python eval/test/evaluate.py --outputs-root "$RUNS/$g" --scores "$RES/${g}_test.json" > "$L/score_${g}_test.log" 2>&1 || log "score $g test failed"
  python eval/train/evaluate.py --outputs-root "$RUNS/$g" --scores "$RES/${g}_dev.json" > "$L/score_${g}_dev.log" 2>&1 || log "score $g dev failed"
  python tmp/prev_evaluate_test.py --targets eval/test/test_targets.json --outputs-root "$RUNS/$g" \
    --scores "$RES/${g}_test_prev_evaluator.json" > "$L/score_${g}_test_prev.log" 2>&1 || log "previous-evaluator score $g failed"
done

# ---- 4 failure paths, bootstrap, summary, validate
mkdir -p "$RUNS/empty_outputs"
echo '{"experiments": {"fake": {"results": {"usam": {"selective_correction_rel_auc": 99}}}}}' > "$RES/stale_scores_test.json"
SCORES_PATH="$RES/stale_scores_test.json" OUTPUTS_ROOT="$RUNS/empty_outputs" bash scripts/evaluate_test.sh > "$L/stale.log" 2>&1
cat "$L/stale.log"
python eval/test/write_failure.py "$RES/crash_fallback_test.json" "$RUNS/checks" > "$L/crash_fallback.log" 2>&1
cat "$L/crash_fallback.log"
python $H/bootstrap.py --roots "$RUNS/variants" "$RUNS/shortcuts" "$RUNS/checks" --out "$RES/bootstrap_test.json" > "$L/bootstrap.log" 2>&1 || log "bootstrap failed"
python $H/summarize.py > "$L/summarize.log" 2>&1 || log "summarize failed"
cat "$RES/summary.md" 2>/dev/null
python validate.py --post-design > "$L/validate.log" 2>&1; tail -30 "$L/validate.log"
log "done"
