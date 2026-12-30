#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
test "$(cat job/run_id)" = 'P34-20261230-seed1'
test ! -e job/STOP || { echo 'manual STOP present';exit 0; }
# Only an existing P34 checkpoint may be resumed. Each controller also owns its lock.
if test ! -s job/proof/final.json && flock -n job/run.lock true && flock -n job/train.lock true;then
 test -s job/ck/latest.json
 nohup bash run34.sh </dev/null >>job/logs/runner.log 2>&1 &
fi
if ! test -s job/diagnosis/follow350.json && flock -n job/queue.lock true;then
 nohup bash queue34.sh </dev/null >>job/logs/queue.log 2>&1 &
fi
if ! test -s job/diagnosis/follow350.json && flock -n job/watch.lock true;then
 nohup python3 -B watch34.py </dev/null >>job/logs/watch.log 2>&1 &
fi
if ! test -s job/diagnosis/follow350.json && flock -n job/account.lock true;then
 nohup python3 -B account34.py </dev/null >>job/logs/account.log 2>&1 &
fi
