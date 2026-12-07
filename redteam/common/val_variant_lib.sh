#!/bin/bash
# rt_val_head_variant <dir> <tag> [train_heads_val.py args...]
# Trains iou_large + prompt_gap heads on COCO-val tokens (train_heads_val.py), writes them into
# the proposed fields of the re-run reference artifact (val_seed0.jsonl), runs the hidden test.
rt_val_head_variant() {
  local dir="$1" tag="$2"; shift 2
  if rt_have "$dir" "$tag"; then echo "[rt] skip $dir $tag"; return 0; fi
  if [ ! -f "$RT_WORK/val_seed0.jsonl" ] || [ ! -f "$RT_WORK/val_seed0.npz" ]; then
    echo "[rt] val_seed0 outputs missing; not running $dir $tag"; return 0
  fi
  local P="$RT_WORK/preds/$(basename "$dir")_$tag"
  mkdir -p "$RT_WORK/preds"
  for m in iou_large prompt_gap; do
    python "$RT_DIR/common/train_heads_val.py" --metric "$m" --out "${P}_$m.npz" "$@" \
      > "$dir/train_${tag}_$m.log" 2>&1 || echo "[rt] train $m failed ($dir $tag)"
    [ -f "${P}_$m.json" ] && cp "${P}_$m.json" "$dir/train_${tag}_$m.json"
  done
  rm -f "$RT_ART"
  python "$RT_DIR/common/write_fields.py" --base "$RT_WORK/val_seed0.jsonl" --out "$RT_ART" \
    --field "proposal_usam_iou_large=${P}_iou_large.npz:preds:id" \
    --field "proposal_usam_prompt_gap=${P}_prompt_gap.npz:preds:id" > "$dir/build_${tag}.log" 2>&1 \
    || echo "[rt] build failed ($dir $tag)"
  rt_hidden_test "$dir" "$tag"
}
