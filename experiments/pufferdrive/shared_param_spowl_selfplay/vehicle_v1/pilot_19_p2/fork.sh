#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/fork.lock
flock -n 9
trap 'echo "FORK_EXIT $? $(date -Is)"' EXIT
while ! grep -q 'B1_READY' logs/early.log;do ! grep -q 'EARLY_EXIT' logs/early.log || exit 1;sleep 5;done
if ! test -s logs/fork.done; then
    test B1/pilot_01/common/checkpoints/resume.pt -ef B1/pilot_01/common/checkpoints/resume-00010000.pt
    for a in C0 C1;do
        bash run.sh prepare.py "$a" B1
        test "$a/pilot_01/common/checkpoints/resume.pt" -ef B1/pilot_01/common/checkpoints/resume.pt
    done
    date -Is >logs/fork.done
fi
common(){
    local a=$1 k=$2
    if ! grep -qs "Finished common at $((k/1000)),000 formal" "logs/$a.log";then
        echo "$(date -Is) $a target $k"
        bash cmd.sh "$a" "$a/pilot_01/train.py" --group common --until "$k" >>"logs/$a.log" 2>&1
    fi
    grep -q "Finished common at $((k/1000)),000 formal" "logs/$a.log"
}
c_run(){
    local a=$1
    for k in 20000 30000 40000 50000;do
        common "$a" "$k" || return 1
        if (( k<50000 ));then bash run.sh branch.py "$a" "$k" || return 1;fi
    done
}
common B1 50000 & b=$!
if ! test -s logs/probe.json;then
    bash run.sh branch.py B1 10000 & t=$!
    bash run.sh branch.py B1 10000 diag
    wait "$t"
    bash cmd.sh B1 probe.py
fi
c_run C0 & c=$!
c_run C1 & d=$!
wait "$b";wait "$c";wait "$d"
date -Is >logs/C.done
