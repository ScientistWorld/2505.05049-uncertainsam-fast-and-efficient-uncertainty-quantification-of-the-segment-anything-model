#!/bin/bash
# Hardening job (iteration 12). Resumable: every step is skipped when its output exists.
#   0  benchmark task list, dev-image labels, evaluator self-test
#   1  evaluator-owned targets (dev + hidden test) on GPU0 while GPU1 starts the method's token cache
#   2  method token cache (benchmark objects + COCO train2017), all GPUs
#   3  reference: heads, artifact, scores_train/test
#   4  variants, shortcuts, failure-path checks, bootstrap, summary
#   5  MC prompt-jitter brute force (last; skipped cheaply if already done)
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user/method/sam2:/home/user/method/UncertainSAM:${PYTHONPATH:-}
H=redteam/hardening
L=$H/logs
RES=$H/results
RUNS=$H/runs
mkdir -p "$L" "$RES" "$RUNS" outputs/_usam_cache
TRAIN_IMAGES=40000
VALFULL=data/downloads/coco_val_full/instances_val2017.json
log() { echo "[hardening $(date +%H:%M:%S)] $*"; }
nvidia-smi > "$L/nvidia_smi.txt" 2>&1 || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
log "GPUs visible: $NGPU, CPUs: $(nproc)"

# ---- 0
if [ ! -s data/coco_val_tasks.jsonl ]; then
  log "build tasks"; python data/build_tasks.py --val-annotations "$VALFULL" > "$L/build_tasks.log" 2>&1 || log "build_tasks FAILED"
fi
tail -1 "$L/build_tasks.log" 2>/dev/null
DEVANN=data/downloads/coco/annotations/instances_val2017_dev.json
[ -s "$DEVANN" ] || python data/make_dev_annotations.py --val-annotations "$VALFULL" --out "$DEVANN" > "$L/dev_ann.log" 2>&1
python $H/selftest_eval.py > "$L/selftest.log" 2>&1 && log "evaluator selftest OK" || log "evaluator selftest FAILED (see $L/selftest.log)"
python method/extract_tokens.py --make-train-subset --train-images $TRAIN_IMAGES > "$L/train_subset.log" 2>&1

# ---- 1 + 2
build_targets() {  # $1 = device
  [ -s eval/test/test_targets.json ] || python eval/test/build_test_targets.py --val-annotations "$VALFULL" --device "$1" > "$L/build_test_targets.log" 2>&1 || log "test targets FAILED"
  [ -s eval/train/dev_targets.json ] || python eval/train/build_dev_targets.py --device "$1" > "$L/build_dev_targets.log" 2>&1 || log "dev targets FAILED"
}
worker() {  # $1 = device
  python method/extract_tokens.py --stages tasks,train --device "$1" --train-images $TRAIN_IMAGES >> "$L/extract_${1/:/}.log" 2>&1 || log "worker $1 exited non-zero"
}
verify() { python method/extract_tokens.py --verify --train-images $TRAIN_IMAGES >> "$L/verify.log" 2>&1; }
rm -f outputs/_usam_cache/tasks/*.claim outputs/_usam_cache/train/*.claim
if ! verify || [ ! -s eval/test/test_targets.json ] || [ ! -s eval/train/dev_targets.json ]; then
  log "GPU stage start"
  if [ "$NGPU" -ge 2 ]; then
    ( build_targets cuda:0; worker cuda:0 ) &
    P0=$!
    worker cuda:1 &
    P1=$!
    wait $P0; wait $P1
  else
    build_targets cuda:0; worker cuda:0
  fi
  rm -f outputs/_usam_cache/tasks/*.claim outputs/_usam_cache/train/*.claim
  verify || { log "missing chunks; second pass"; worker cuda:0; }
  log "GPU stage done"
fi
verify && log "token cache complete" || log "token cache INCOMPLETE"
tail -3 "$L/build_test_targets.log" "$L/build_dev_targets.log" 2>/dev/null

# ---- 3 reference
if [ ! -s outputs/usam/predictions.jsonl ]; then
  python method/train_heads.py --out-dir outputs/usam --seed 0 > "$L/train_heads_ref.log" 2>&1 || log "train_heads FAILED"
  python method/predict.py --method-dir outputs/usam > "$L/predict_ref.log" 2>&1 || log "predict FAILED"
fi
bash scripts/evaluate_train.sh > "$L/evaluate_train.log" 2>&1 || log "evaluate_train failed"
bash scripts/evaluate_test.sh > "$L/evaluate_test.log" 2>&1 || log "evaluate_test failed"
cp scoring/scores_test.json scoring/scores.json
grep -h "rel_auc" "$L/evaluate_train.log" "$L/evaluate_test.log"

# ---- 4 variants / shortcuts
[ -f "$RUNS/variants/better_ens3_ref_seeds/predictions.jsonl" ] || \
  python $H/variants.py --root "$RUNS/variants" > "$L/variants.log" 2>&1 || log "variants FAILED"
python $H/shortcuts.py --root "$RUNS/shortcuts" > "$L/shortcuts.log" 2>&1 || log "shortcuts FAILED"
score_root() {  # $1 = group
  python eval/test/evaluate.py --outputs-root "$RUNS/$1" --scores "$RES/$1_test.json" > "$L/score_$1_test.log" 2>&1 || log "score $1 test failed"
  python eval/train/evaluate.py --outputs-root "$RUNS/$1" --scores "$RES/$1_dev.json" > "$L/score_$1_dev.log" 2>&1 || log "score $1 dev failed"
}

# failure paths of the shell entry point: stale file + empty outputs, and the crash fallback
mkdir -p "$RUNS/empty_outputs"
echo '{"experiments": {"fake": {"results": {"usam": {"selective_correction_rel_auc": 99}}}}}' > "$RES/stale_scores_test.json"
SCORES_PATH="$RES/stale_scores_test.json" OUTPUTS_ROOT="$RUNS/empty_outputs" bash scripts/evaluate_test.sh > "$L/stale.log" 2>&1
python eval/test/write_failure.py "$RES/crash_fallback_test.json" "$RUNS/shortcuts" > "$L/crash_fallback.log" 2>&1

# ---- 5 brute force (sampling); then score everything
if [ ! -f "$RUNS/variants/brute_force_mc_jitter/predictions.jsonl" ]; then
  log "MC jitter start"
  if [ "$NGPU" -ge 2 ]; then
    [ -f "$RUNS/mc_jitter_shard0.npz" ] || python $H/mc_jitter.py --shard 0 --num-shards 2 --device cuda:0 > "$L/jitter0.log" 2>&1 &
    [ -f "$RUNS/mc_jitter_shard1.npz" ] || python $H/mc_jitter.py --shard 1 --num-shards 2 --device cuda:1 > "$L/jitter1.log" 2>&1 &
    wait
    python $H/mc_jitter.py --merge --num-shards 2 --root "$RUNS/variants" > "$L/jitter_merge.log" 2>&1 || log "jitter merge failed"
  else
    python $H/mc_jitter.py --shard 0 --num-shards 1 --device cuda:0 > "$L/jitter0.log" 2>&1 && \
      python $H/mc_jitter.py --merge --num-shards 1 --root "$RUNS/variants" > "$L/jitter_merge.log" 2>&1
  fi
  log "MC jitter done"
fi
score_root variants
score_root shortcuts
python $H/bootstrap.py --roots "$RUNS/variants" "$RUNS/shortcuts" --out "$RES/bootstrap_test.json" > "$L/bootstrap.log" 2>&1 || log "bootstrap failed"
python $H/summarize.py > "$L/summarize.log" 2>&1 || log "summarize failed"
cat "$RES/summary.md" 2>/dev/null
python validate.py --post-design > "$L/validate.log" 2>&1; tail -40 "$L/validate.log"
log "done"
