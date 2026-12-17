#!/bin/bash
set -eu
cd "$(dirname "$0")"
v=/home/liangshuang/pufferdrive/PufferDrive
r="$v/raylib-5.5_linux_amd64"
mkdir -p build
gcc -O2 -fPIC -shared -fvisibility=hidden -ffunction-sections -fdata-sections -Wl,--gc-sections -Wno-implicit-function-declaration -I../build/native -I"$r/include" -I"$v/pufferlib/ocean/drive" -I/usr/include/python3.10 geometry02.c -lm -o build/geometry02.so
