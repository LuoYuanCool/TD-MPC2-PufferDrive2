#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 8>logs/supervise.lock
flock -n 8
trap 'echo "SUPERVISOR_EXIT $? $(date -Is)"' EXIT
while [[ ! -f logs/zero.ok ]];do
    if grep -qs 'ZERO_EXIT [1-9]' logs/zero.log;then echo ZERO_ERROR;exit 1;fi
    if flock -n logs/run.lock true;then
      echo "Recovery check $(date -Is)"
      if [[ -s zero/pilot_01/common/checkpoints/resume.pt ]];then
        bash gate.sh >>logs/zero.log 2>&1
      else
        echo "ZERO_WAIT_LOST $(date -Is)";exit 2
      fi
    fi
    sleep 15
done
run_phase(){
 local name=$1 flag=$2 rc
 if [[ -s logs/$flag ]];then return;fi
 while :;do
    echo "RUN $name $(date -Is)"
    bash "$name.sh" >>logs/$name.log 2>&1 && break || rc=$?
    echo "STOP $name exit=$rc $(date -Is)"
    if [[ $rc != 75 && $rc != 137 && $rc != 143 ]];then exit "$rc";fi
    if [[ -e logs/$name.retry ]];then exit "$rc";fi
    date -Is >logs/$name.retry; sleep 90
 done
 test -s logs/$flag
}
run_phase early20 early.ok
run_phase choose20 selected.ok
run_phase long20 long.ok
run_phase results20 results.ok
echo "STAGES_COMPLETE $(date -Is)"
