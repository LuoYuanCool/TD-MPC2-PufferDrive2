#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
g=$1
exec >"logs/stage_$g.log" 2>&1
ready() {
    until test -f "$g/checkpoints/inference-ema-00$1.pt"; do
        if grep -q ' exit=' "logs/$g.log"; then exit 1; fi
        sleep 15
    done
}
if test "$g" = E; then
    ready 354000
    ./run.sh dev08.py 354000 E
fi
ready 360000
./run.sh eval08.py "$g" --variant ema --step 360000
ready 370000
./run.sh dev08.py 370000 "$g"
echo "complete $g"
