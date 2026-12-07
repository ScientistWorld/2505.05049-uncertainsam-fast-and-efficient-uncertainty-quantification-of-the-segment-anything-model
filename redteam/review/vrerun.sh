#!/bin/bash
# Review reruns, each in its own copy of the final workspace (/home/user), one GPU.
# Piece A: copy with the stored SAM2.1-L token cache (outputs/_usam_cache).
python eval/test/evaluate.py --outputs-root outputs --scores vout/stored_outputs_test.json
python eval/test/evaluate.py --outputs-root redteam/hardening/runs/variants --scores vout/stored_variants_test.json
python redteam/review/vprobe_linear.py --root vout/runs --only vprobe_linear_sgd,vprobe_linear_adamw,vprobe_linear_rich_adamw
python redteam/review/vbetter.py --root vout/runs --only vbetter_ens3_s345
python eval/test/evaluate.py --outputs-root vout/runs --scores vout/runs_test.json
python eval/train/evaluate.py --outputs-root vout/runs --scores vout/runs_dev.json
# Piece B: copy without outputs/_usam_cache and outputs/usam (reference from scratch, 1 h 14 min on one GPU).
bash scripts/method.sh
python eval/test/evaluate.py --outputs-root outputs --scores vout/fresh_ref_test.json
python eval/train/evaluate.py --outputs-root outputs --scores vout/fresh_ref_dev.json
python redteam/review/vbetter.py --root vout/runs --only better_rich_adamw_ens3
python redteam/review/vprobe_linear.py --root vout/runs --only vprobe_linear_sgd,vprobe_linear_adamw,vprobe_linear_rich_adamw
python eval/test/evaluate.py --outputs-root vout/runs --scores vout/runs_test.json
python eval/train/evaluate.py --outputs-root vout/runs --scores vout/runs_dev.json
# Ranking (login node): python redteam/review/vproxy.py . vout/*_test.json
