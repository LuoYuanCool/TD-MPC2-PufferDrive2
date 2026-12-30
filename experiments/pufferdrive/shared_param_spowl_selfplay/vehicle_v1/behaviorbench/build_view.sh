#!/bin/bash
set -eu
cd "$(dirname "$0")"
gcc -O2 -ffunction-sections -fdata-sections -fvisibility=hidden -shared -fPIC -Wl,--gc-sections -Iupstream/pufferlib/ocean/drive -Iupstream/raylib-5.5_linux_amd64/include -o state_view.so state_view.c -lm
