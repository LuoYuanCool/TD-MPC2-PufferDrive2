#!/usr/bin/env bash
set -eu
name=$1
./run.sh select15.py "$name"
./run.sh scan.py "$name" ref
./run.sh scan.py "$name" prefix > logs/"$name"_prefix 2>&1 &
pid=$!
./run.sh scan.py "$name" 3 > logs/"$name"_3 2>&1 &
other=$!
./run.sh scan.py "$name" 5 > logs/"$name"_5 2>&1
wait "$pid"
wait "$other"
./run.sh scan.py "$name" pack
./run.sh train15.py "$name" inspect
