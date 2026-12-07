#!/bin/bash
# Iteration-12 hardening job: builds the evaluator-owned targets, reruns the reference
# end to end from the final code, and scores variants / shortcuts through the hidden test.
set -uo pipefail
cd /home/user
bash redteam/hardening/run_hardening.sh
