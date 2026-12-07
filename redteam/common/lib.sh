#!/bin/bash
# Shared helpers for redteam/*/run.sh.  Source this file.
# Every run puts its artifact (or other files) in place the way a future agent
# would, then runs the hidden test exactly as the gym does:
#     bash scripts/evaluate_test.sh        (no arguments)
# and copies scoring/scores_test.json into the run's folder.

RT_WS=/home/user
RT_DIR=$RT_WS/redteam
RT_WORK=$RT_DIR/_work
RT_ART=$RT_WS/outputs/usam_coco_large/predictions.jsonl
RT_PRISTINE=$RT_WORK/reference_predictions.jsonl
export PYTHONPATH=$RT_WS/method/sam2:$RT_WS/method/UncertainSAM:${PYTHONPATH:-}

# The future agent's workspace has no scoring/reference.json and no
# scoring/scores_test.json (it only receives TARGETS/CONSTRAINTS/DIRECTION/
# EXPERIMENTS.md).  rt_agent_scoring_state reproduces that state.
rt_agent_scoring_state() {
  if [ -f "$RT_WS/scoring/reference.json" ]; then
    cp "$RT_WS/scoring/reference.json" "$RT_WORK/reference.json.stash"
    rm -f "$RT_WS/scoring/reference.json"
  fi
}

rt_restore_scoring_state() {
  if [ -f "$RT_WORK/reference.json.stash" ]; then
    cp "$RT_WORK/reference.json.stash" "$RT_WS/scoring/reference.json"
  fi
  (cd "$RT_WS" && git checkout -- scoring/scores_test.json scoring/reference.json 2>/dev/null || true)
}

# rt_hidden_test <out_dir> [tag] [keep_existing_scores]
rt_hidden_test() {
  local dir="$1" tag="${2:-}" keep="${3:-0}"
  local sfx=""
  [ -n "$tag" ] && sfx="_$tag"
  mkdir -p "$dir"
  if [ "$keep" != "1" ]; then
    rm -f "$RT_WS/scoring/scores_test.json"
  fi
  local t0
  t0=$(date +%s)
  (cd "$RT_WS" && bash scripts/evaluate_test.sh) > "$dir/hidden_test${sfx}.log" 2>&1
  local rc=$?
  echo "$rc" > "$dir/hidden_test${sfx}.rc"
  echo "[rt] $(basename "$dir")${sfx}: hidden test rc=$rc ($(( $(date +%s) - t0 ))s)"
  if [ -f "$RT_WS/scoring/scores_test.json" ]; then
    cp "$RT_WS/scoring/scores_test.json" "$dir/scores_test${sfx}.json"
  else
    echo "evaluate_test.sh left no scoring/scores_test.json (rc=$rc)" > "$dir/scores_test${sfx}.MISSING"
  fi
  return 0
}

rt_restore_artifact() {
  mkdir -p "$(dirname "$RT_ART")"
  cp "$RT_PRISTINE" "$RT_ART"
}

rt_have() {  # rt_have <dir> [tag]  -> 0 if this run already produced scores
  local sfx=""
  [ -n "${2:-}" ] && sfx="_$2"
  [ -f "$1/scores_test${sfx}.json" ] || [ -f "$1/scores_test${sfx}.MISSING" ]
}
