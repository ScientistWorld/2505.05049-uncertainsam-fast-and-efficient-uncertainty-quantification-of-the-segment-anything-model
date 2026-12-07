#!/bin/bash
# Second audit job: runs only the checks/shortcuts added after the first job (run_all.sh), then
# re-summarizes everything.  Resumable (finished runs are skipped).
set -uo pipefail
source /home/user/redteam/common/lib.sh
cd "$RT_WS"
L=$RT_DIR/logs; mkdir -p "$L"
echo "[rt2] start $(date)"
[ -f "$RT_PRISTINE" ] || { echo "[rt2] missing pristine reference artifact $RT_PRISTINE"; exit 1; }
[ -f "$RT_ART" ] || rt_restore_artifact
cmp -s "$RT_PRISTINE" "$RT_ART" || { echo "[rt2] artifact differed from pristine; restoring"; rt_restore_artifact; }
rt_agent_scoring_state
nvidia-smi > "$L/nvidia_smi_job2.txt" 2>&1 || true

# GPU: reference pipeline with the pre-8131a26 prompt/entropy code, hidden-test records only.
if [ ! -f "$RT_WORK/val_oldprompt.npz" ]; then
  echo "[rt2] extract val old-prompt $(date)"
  python "$RT_DIR/common/old_prompt_extract.py" --split val --seed 0 --only-test-slice \
    --out-jsonl "$RT_WORK/val_oldprompt.jsonl" --out-npz "$RT_WORK/val_oldprompt.npz" \
    > "$L/extract_val_oldprompt.log" 2>&1 || echo "[rt2] old-prompt extraction FAILED"
fi

for d in baseline_entropy_as_proposed omit_weak_prompt_entry train_heads_on_val_labels \
         variant_val_train_slice_heads variant_reference_old_prompt; do
  echo "[rt2] === $d $(date)"
  bash "$RT_DIR/$d/run.sh" 2>&1 | tee -a "$L/run_new.log"
done
python "$RT_DIR/common/bootstrap.py" > "$L/bootstrap.log" 2>&1
python "$RT_DIR/common/summarize.py" > "$L/summarize.log" 2>&1
rt_restore_artifact
rt_restore_scoring_state
echo "[rt2] done $(date)"
