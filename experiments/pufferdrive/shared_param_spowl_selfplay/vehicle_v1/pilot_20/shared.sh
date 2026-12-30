#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gpu_wait(){
 local free
 free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
 echo "GPU_SHARED $(date -Is) free_mib=$free"
 while ((free<7800));do
   sleep 20
   free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
 done
}
if [[ "$0" == *shared.sh ]];then
 exec 9>logs/run.lock
 flock -n 9
 trap 'echo "ZERO_EXIT $? $(date -Is)"' EXIT
 if [[ ! -f zero/pilot_01/common/checkpoints/resume.pt ]];then
   gpu_wait
   bash cmd.sh zero zero/pilot_01/train.py --group common
 fi
 [[ -f initial.pt ]] || CUDA_VISIBLE_DEVICES="" bash run.sh initial.py
 touch logs/zero.ok
fi
