#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
exec 7>job/end.lock
flock -n 7 || exit 64
while [[ ! -f job/STOP && ! -f job/proof/final.json ]]; do sleep 90; done
test ! -f job/STOP || exit 0
CUDA_VISIBLE_DEVICES='' bash cmd32.sh finish32.py
