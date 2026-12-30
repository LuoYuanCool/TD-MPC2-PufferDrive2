#!/usr/bin/env bash
# Run after both grad checks, one independent launch per model.
set -eu
m=$1
./run.sh update.py "$m" update & pid=$!
for i in 0 1 2 3; do
    until [ -s "out/$m/${i}_M_32.pt" ]; do
        if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; break; fi
        sleep 3
    done
    sleep 1
    ./run.sh evaluate.py "$m" --reps "$i" --groups B C1 C2 D E M > "logs/${m}_rep$i.log" 2>&1 &
done
wait "$pid"
wait
echo "main done"
