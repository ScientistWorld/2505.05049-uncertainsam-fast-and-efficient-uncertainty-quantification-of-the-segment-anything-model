#!/bin/bash
# Hardening pass 2 job: reference rerun from the final code (heads + artifact on the unchanged
# SAM2.1-L token cache), evaluator self-test, this pass's checks, rescoring of every saved
# variant / shortcut through the final hidden-test scorer, bootstrap, summary, validate.
# (After this job, run.sh goes back to the end-to-end reference: scripts/method.sh + scripts/evaluate.sh.)
set -uo pipefail
cd /home/user
bash redteam/hardening/run_pass2.sh
