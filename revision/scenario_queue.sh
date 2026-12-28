#!/bin/bash
# Scenario-disjoint runs for every cell. Order: main protocol, 2x2 cells, then length and link-rate controls.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python3}
for f in "--nolinks --full" "" "--humanlegit" "--nolinks --humanlegit" "--nolinks --truncate --full" "--nolinks --lenmatch --full" "--linkmatch"; do
  echo "=== [$f] $(date '+%F %T')"; $PY -W ignore revision/scenario_main.py $f 2>&1 | grep -vE "rows$|Loading|^\s*$"
done; echo "QUEUE FINISHED $(date '+%F %T')"
