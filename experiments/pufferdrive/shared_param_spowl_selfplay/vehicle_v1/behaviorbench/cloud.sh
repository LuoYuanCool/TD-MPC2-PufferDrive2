#!/bin/bash
set -eu
umask 077
export CLOUDSDK_CONFIG="$HOME/.config/bb-waymo"
export CLOUDSDK_CORE_DISABLE_USAGE_REPORTING=1 CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK=1
export CLOUDSDK_CORE_DISABLE_PROMPTS=0
export CLOUDSDK_STORAGE_PROCESS_COUNT=4 CLOUDSDK_STORAGE_THREAD_COUNT=8
export NO_PROXY="storage.googleapis.com,.storage.googleapis.com,localhost,127.0.0.1,::1"
export no_proxy="$NO_PROXY"
if ( : >/dev/tcp/127.0.0.1/17890 ) 2>/dev/null; then
    export HTTPS_PROXY=http://127.0.0.1:17890
    export https_proxy="$HTTPS_PROXY"
fi
exec /mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/behaviorbench/sdk/google-cloud-sdk/bin/gcloud "$@"
