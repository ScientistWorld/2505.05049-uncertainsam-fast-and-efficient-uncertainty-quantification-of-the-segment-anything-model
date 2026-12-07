#!/bin/bash
# Reference method (SAM2.1-L + released USAM heads) re-run with seeds 0,1,2.
# Seed 0 re-generates all 21,071 records; seeds 1,2 re-generate the records the hidden
# test scores (the method has no sampling, so seeds only expose GPU nondeterminism).
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/variant_reference_seeds
for s in 0 1 2; do
  rt_have "$D" "seed$s" && { echo "[rt] skip $D seed$s"; continue; }
  [ -f "$RT_WORK/val_seed$s.jsonl" ] || { echo "[rt] no val_seed$s.jsonl; skip"; continue; }
  rm -f "$RT_ART"
  cp "$RT_WORK/val_seed$s.jsonl" "$RT_ART"
  rt_hidden_test "$D" "seed$s"
done
# the gym's stored reference artifact through the same test (should equal scoring/scores_test.json)
if ! rt_have "$D" stored_artifact; then rt_restore_artifact; rt_hidden_test "$D" stored_artifact; fi
rt_restore_artifact
