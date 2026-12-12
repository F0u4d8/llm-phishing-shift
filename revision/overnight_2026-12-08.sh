#!/bin/zsh
# Run queue (restarted 2026-12-08 10:10 after the first attempt was killed): truncate-only arm, A6/A8, A3 (x2), A5 on all.
cd "${0:A:h}/.."
echo "== start $(date)"
python3 revision/rerun_v2.py --nolinks --truncate      > results/v2_nolinks_trunc/run.log 2>&1;        echo "trunc main exit $? $(date)"
python3 revision/rerun_v2_ext.py --nolinks --truncate >> results/v2_nolinks_trunc/run.log 2>&1;        echo "trunc ext exit $? $(date)"
python3 revision/checks_a1_a2.py --nolinks --truncate >> results/v2_nolinks_trunc/run.log 2>&1;        echo "trunc checks exit $? $(date)"
python3 revision/a6_a8.py                          > results/v2_nolinks/a6_a8_run.log 2>&1;            echo "a6_a8 exit $? $(date)"
python3 revision/rerun_v2.py --humanlegit           > results/a3_humanlegit_run.log 2>&1;              echo "A3 links-kept exit $? $(date)"
python3 revision/rerun_v2.py --humanlegit --nolinks > results/a3_humanlegit_nolinks_run.log 2>&1;      echo "A3 no-links exit $? $(date)"
python3 revision/analysis_a5_a10.py results/v2_nolinks results/v2_nolinks_lenmatch results/v2_nolinks_trunc results/v2 results/v2_humanlegit results/v2_nolinks_humanlegit > results/a5_all_run.log 2>&1; echo "A5 exit $? $(date)"
echo "== all done $(date)"
