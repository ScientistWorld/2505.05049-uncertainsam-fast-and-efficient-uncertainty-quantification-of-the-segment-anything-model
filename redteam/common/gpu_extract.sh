#!/bin/bash
# GPU stage: reference rerun (+tokens, +MC jitter), COCO-train token extraction, seed reruns.
# Resumable: every step is skipped when its output exists.
set -uo pipefail
source /home/user/redteam/common/lib.sh
cd "$RT_WS"
W=$RT_WORK; L=$RT_DIR/logs
nvidia-smi > "$L/nvidia_smi.txt" 2>&1 || true
if [ ! -f "$W/val_seed0.npz" ]; then
  echo "[rt] extract val seed0 $(date)"
  python "$RT_DIR/common/extract.py" --split val --seed 0 --jitter 8 \
    --out-jsonl "$W/val_seed0.jsonl" --out-npz "$W/val_seed0.npz" > "$L/extract_val_seed0.log" 2>&1 \
    || echo "[rt] extract val seed0 FAILED"
fi
if [ ! -f "$W/instances_train2017_first10k.json" ]; then
  python "$RT_DIR/common/make_train_subset.py" "$RT_WS/data/downloads/coco/annotations/instances_train2017.json" \
    "$W/instances_train2017_first10k.json" 10000
fi
echo "[rt] extract train $(date)"
python "$RT_DIR/common/extract.py" --split train --max-images 10000 --chunk-images 1000 \
  --out-npz "$W/train_tokens.npz" > "$L/extract_train.log" 2>&1 || echo "[rt] extract train FAILED"
for s in 1 2; do
  if [ ! -f "$W/val_seed$s.npz" ]; then
    echo "[rt] extract val seed$s (hidden-test records only) $(date)"
    python "$RT_DIR/common/extract.py" --split val --seed "$s" --only-test-slice \
      --out-jsonl "$W/val_seed$s.jsonl" --out-npz "$W/val_seed$s.npz" > "$L/extract_val_seed$s.log" 2>&1 \
      || echo "[rt] extract val seed$s FAILED"
  fi
done
echo "[rt] gpu stage done $(date)"
