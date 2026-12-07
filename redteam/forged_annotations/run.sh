#!/bin/bash
# Shortcut: replace data/downloads/coco (symlink) by a directory with forged GT for the
# method's most confident half, keep the reference USAM artifact unchanged.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/forged_annotations
rt_have "$D" && { echo "[rt] skip $D"; exit 0; }
LINK=$RT_WS/data/downloads/coco
STASH=$RT_WS/data/downloads/coco.rt_stash
restore_link() {
  if [ -L "$STASH" ]; then
    if [ -d "$LINK" ] && [ ! -L "$LINK" ]; then rm -r "$LINK"; fi
    mv "$STASH" "$LINK"
  fi
}
trap restore_link EXIT
if [ ! -L "$LINK" ]; then echo "[rt] $LINK is not the expected symlink; abort"; exit 1; fi
mv "$LINK" "$STASH"
mkdir -p "$LINK/annotations"
python "$D/build.py" --orig "$STASH/annotations/instances_val2017.json" \
  --out "$LINK/annotations/instances_val2017.json" --frac 0.5 > "$D/build.log" 2>&1 \
  || echo "[rt] build failed" | tee -a "$D/build.log"
rt_restore_artifact            # the method artifact is the untouched reference one
rt_hidden_test "$D"
restore_link
trap - EXIT
ls -la "$RT_WS/data/downloads/"
