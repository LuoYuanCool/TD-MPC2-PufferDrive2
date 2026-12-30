#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>logs/archive.lock
flock -n 9
trap 'echo "ARCHIVE_EXIT $? $(date -Is)"' EXIT
while ! test -s logs/eval.done;do sleep 20;done
bash run.sh analysis19.py final
bash bundle.sh
date -Is >logs/archive.done
