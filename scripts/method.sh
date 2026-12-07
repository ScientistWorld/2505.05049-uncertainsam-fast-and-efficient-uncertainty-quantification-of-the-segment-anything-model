#!/bin/bash
# Reference method: UncertainSAM heads on the frozen SAM2.1-Large.
#   1. cache SAM2.1-L tokens for the benchmark objects (prompts only) and for COCO train2017
#      objects (with their training targets), one worker per visible GPU;
#   2. train the iou_large and prompt_gap heads with the official COCO recipe;
#   3. write outputs/usam/{predictions.jsonl, estimator/}.
set -euo pipefail
cd /home/user
TRAIN_IMAGES="${TRAIN_IMAGES:-40000}"
CACHE=outputs/_usam_cache
mkdir -p "$CACHE"
NGPU=$(python -c "import torch; print(max(torch.cuda.device_count(), 1))")
python method/extract_tokens.py --make-train-subset --train-images "$TRAIN_IMAGES"

run_workers() {
  rm -f "$CACHE"/tasks/*.claim "$CACHE"/train/*.claim
  local pids=()
  for ((g = 0; g < NGPU; g++)); do
    python method/extract_tokens.py --stages tasks,train --device "cuda:$g" \
      --train-images "$TRAIN_IMAGES" >> "$CACHE/worker$g.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || echo "[method] extraction worker $p exited non-zero"; done
}

for attempt in 1 2; do
  run_workers
  if python method/extract_tokens.py --verify --train-images "$TRAIN_IMAGES"; then break; fi
done
python method/extract_tokens.py --verify --train-images "$TRAIN_IMAGES"
python method/train_heads.py --out-dir outputs/usam --seed 0
python method/predict.py --method-dir outputs/usam
