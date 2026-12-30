#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
exec 8>P26B/logs/supervisor.lock
flock -n 8
echo $$ > P26B/logs/supervisor.pid
date -Is
test ! -e P26B/STOP || exit 0
if [[ ! -e P26B/proof/final.json ]];then
  bash cmd26.sh train26.py
fi
if [[ -s P26B/proof/final.json && ! -e P26B/STOP && -e finish26.sh ]];then
  bash finish26.sh
fi
