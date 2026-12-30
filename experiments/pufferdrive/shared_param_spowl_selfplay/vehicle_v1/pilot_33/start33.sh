#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
test "$PWD" = '/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/vehicle_v1/pilot_33'
test "$(readlink -f job)" = '/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/pilot_33'
rid=P33-20261229-seed1
test "$(cat job/run_id)" = "$rid"
exec 7>job/start.lock
flock -n 7 || exit 0
test ! -e job/STOP || exit 0
for f in run train;do flock -n "job/$f.lock" true || exit 0;done
echo $$ >job/start.pid
trap 'rc=$?;echo "$(date -Is) $rc" >>job/logs/bootstrap_exit.log; if test $rc != 0;then echo $rc >job/attention;fi' EXIT
date -Is
export PYTHONDONTWRITEBYTECODE=1
if test ! -e job/proof/preflight;then
  test -f ../pilot_32/job/STOP
  test -s ../pilot_32/job/archive/user_stop_64013/roll_1.pt
  test -s maps/map_000.bin
  df -h . job /dev/shm
  nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv
  {
    for f in net30.py setup30.py learner31.py p31_fast.py loss30.py segment30.py train31.py phase30.py warm31.py; do sha256sum "../pilot_31/$f"; done
    for f in isolate32.py sim32.py packet32.py roles32.py bank32.py train32.py eval32.py;do sha256sum "../pilot_32/$f"; done
    sha256sum ../../C_v11/imagination.py ../../C_v12/{learner,readout,cv12_model,cv12_replay}.py
  } >job/proof/installed.sha256
  python3 -B - <<'PY'
from pathlib import Path
import ast,json,hashlib
def read(p):return Path(p).read_text()
assert json.loads(read('../pilot_32/job/train.json'))['k']==64013
for p in Path('.').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
for ln in read('job/proof/installed.sha256').splitlines():
    p=ln.split(None,1)[1];ast.parse(read(p),filename=p)
def require(path,patterns):
    s=read(path)
    for t in patterns:assert t in s,(path,t)
require('../pilot_31/net30.py',['layer.out_features,5','class Transition','kinematics(p,a'])
require('../pilot_31/learner31.py',['root31','fixed_dynamics','rollout('])
require('../pilot_31/p31_fast.py',['.001','response_d','softplus(-2*u)'])
require('../../C_v11/imagination.py',['sampled_action','u = u * (pn + pc)','w = w * pn','return integrate'])
require('../../C_v12/learner.py',['imagination_rng','VehiclePID','V11Learner'])
require('../../C_v12/readout.py',['def fit(','rep.num_eps'])
for n in ['split.json','watch.json','official/lock.json','rosters/legal.json']:
    assert json.loads(read(n))==json.loads(read('../pilot_32/'+n))
PY
  for f in *.sh;do bash -n "$f";done
  python3 -B clock33.py >job/proof/clock.json
  python3 -B -c 'import json;assert json.load(open("job/proof/clock.json"))==json.load(open("时钟自检.json",encoding="utf-8-sig"))'
  CUDA_VISIBLE_DEVICES='' bash cmd33.sh test_core.py >job/logs/test.log 2>&1
  CUDA_VISIBLE_DEVICES='' bash cmd33.sh isolate33.py
  touch job/proof/preflight
fi
if ! test -s job/proof/final.json;then
  while true;do
    test ! -e job/STOP || exit 0
    gpu=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>=8192 {print $2+0, $3+0, $1+0}' |sort -k1,1nr -k2,2n |awk 'NR==1 {print $3}')
    if test -n "$gpu";then break;fi
    echo "$(date -Is) waiting for GPU";sleep 90
  done
  echo "$gpu" >job/gpu
  export CUDA_VISIBLE_DEVICES="$gpu"
  if ! test -s job/proof/zero.json;then
    if test -f job/ck/zero.pt;then bash cmd33.sh restore_zero33.py;else bash cmd33.sh warm33.py scratch "$rid" >>job/logs/warm.log 2>&1;fi
  fi
  test ! -e job/STOP || exit 0
  if ! test -s job/packet/0.json;then CUDA_VISIBLE_DEVICES='' bash cmd33.sh packet33.py 0 >>job/logs/sample.log 2>&1;fi
  test ! -e job/STOP || exit 0
  if ! test -s job/proof/iface.json;then bash cmd33.sh iface33.py >>job/logs/iface.log 2>&1;fi
fi
test ! -e job/STOP || exit 0
if ! test -s job/diagnosis/follow350.json;then
  nohup bash queue33.sh 7>&- >>job/queue.log 2>&1 </dev/null &
fi
if flock -n job/watch.lock true;then
  nohup python3 -B -u watch33.py 7>&- >>job/logs/watch.log 2>&1 </dev/null &
fi
if ! test -s job/proof/final.json;then bash run33.sh >>job/run.log 2>&1;fi
if test -s job/proof/final.json;then
  python3 -B clock33.py --check job/logs/committed.csv --final >job/proof/clock_final.json
  CUDA_VISIBLE_DEVICES='' bash cmd33.sh end33.py
fi
