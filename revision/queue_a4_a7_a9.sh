#!/bin/zsh
# A4 / A7 / A9 queue (2026-12-08). Run detached: nohup caffeinate -i -s zsh revision/queue_a4_a7_a9.sh > results/queue_a4_a7_a9.log 2>&1 & disown
cd "${0:A:h}/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
step() { echo "=== $(date +%H:%M:%S) $*"; python3 "$@" || echo "!!! FAILED: $*"; }
step revision/a9.py
step revision/a7.py
step revision/rerun_v2.py --linkmatch
step revision/rerun_v2_ext.py --linkmatch
step revision/analysis_a5_a10.py results/v2_linkmatch
echo "=== $(date +%H:%M:%S) ALL DONE"
