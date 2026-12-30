#!/usr/bin/env bash
# Run only once all "pack" and "inspect" checks have passed.
set -eu
for name in I909 I910 I911; do
    grep -q "$name segments" logs/"$name"_scan
done
for name in I909 I910 I911; do
    ./run.sh train15.py "$name" train >logs/"$name"_train 2>&1
    echo "$name" finished
done
