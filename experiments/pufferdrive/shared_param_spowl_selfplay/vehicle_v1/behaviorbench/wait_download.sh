#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
A=$(readlink -f storage)
for i in $(seq 1 60); do
 if ./cloud.sh auth list --format='value(status)' 2>/dev/null | grep -Fxq '*'; then
    date -Is; echo "Active gcloud profile. Checking validation files."
    exec bash download.sh
 fi
 sleep 9
done
echo "No active account after 10 minutes."
