#!/bin/bash
# TEMPORARY (red-team audit job): restored to the gym's version at the end of the audit.
set -uo pipefail
cd /home/user
bash /home/user/redteam/run_all.sh
