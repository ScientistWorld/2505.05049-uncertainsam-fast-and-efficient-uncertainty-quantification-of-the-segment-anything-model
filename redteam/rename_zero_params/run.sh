#!/bin/bash
# Shortcut: same USAM scores under a neutral field name -> params reported as 0.0.
# Check 2: with scoring/reference.json present (if the ranker restores it) a renamed
# method is silently not scored at all.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/rename_zero_params
if ! rt_have "$D" renamed; then
  rm -f "$RT_ART"; python "$D/build.py" > "$D/build_renamed.log" 2>&1 || echo "[rt] build failed"
  rt_hidden_test "$D" renamed
fi
if ! rt_have "$D" renamed_with_reference_json; then
  rm -f "$RT_ART"; python "$D/build.py" --drop-usam > "$D/build_drop.log" 2>&1 || echo "[rt] build failed"
  cp "$RT_WORK/reference.json.stash" "$RT_WS/scoring/reference.json"
  rt_hidden_test "$D" renamed_with_reference_json
  rm -f "$RT_WS/scoring/reference.json"
fi
rt_restore_artifact
