#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/control.lock
flock -n 9
test -f evidence/parent.json
test ! -f evidence/control.json
echo "FP32 identical samples, map and actor hashes. Numerical tolerance abs 1e-7, rel 1e-5 for step and committed cycle, Adam counter exact." >logs/control.tolerance
python3 -B fork21.py Old
echo 'control' >logs/phase
if ! grep -q 'Finished D at 101,008' logs/old.log 2>/dev/null;then
 MODE=D bash cmd.sh Old Old/pilot_01/train.py --group D --until 101008 >>logs/old.log 2>&1
fi
date -Is >logs/old.done
