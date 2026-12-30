#!/bin/bash
# One-time I/O upgrade. Clean handoff via the training loop's own state-save request.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
exec 7>job/handoff.lock
flock -n 7
test ! -e job/proof/upgrade.json
python3 -B - <<'PY'
import json,os,time
from pathlib import Path
p=Path('job');q=json.loads((p/'train.json').read_text())
assert q['pid']==2651709 and q['stage']=='running' and q['run']=='Pilot29-20261227-seed1'
assert os.path.isdir('/proc/2651709') and not (p/'STOP').exists()
# Wait for a completed 16-row batch to minimize the handoff state.
with open(p/'logs/steps.jsonl','rb') as f:
 f.seek(0,2)
 for _ in range(2400):
    row=f.readline()
    if row and row.endswith(b'\n') and json.loads(row)['step']%16==0:break
    time.sleep(.02)
with (p/'STOP').open('x') as f:f.write('transfer-2651709')
print(time.ctime(),'handoff requested')
PY
while test -e /proc/2651709;do sleep 2;done
sleep 2
python3 -B - <<'PY'
from pathlib import Path
import json,time,os
p=Path('job');f=p/'STOP'
c=json.loads((p/'ck/latest.json').read_text());q=json.loads((p/'train.json').read_text())
assert f.read_text()=='transfer-2651709' and q['stage']=='stopped' and c['k']==q['k']
assert c['offsets']['steps.jsonl']==(p/'logs/steps.jsonl').stat().st_size
(p/'proof/upgrade.json').write_text(json.dumps(dict(continuation=c,maintenance='GPU readbacks and asynchronous disk I/O only',at=time.time())))
os.replace(f,p/'archive/sealed-io-handoff')
print('handoff',q['k'],c['sha'],c['cursor'])
PY
restart(){
  local f=$1
  shift
  if ! pgrep -u "$USER" -f "^(.*[/ ])?python(3)? -B -u $f.py$" >/dev/null; then
    ( "$@" >>job/logs/$f.log 2>&1; echo $? >job/logs/$f.exit ) 7>&- </dev/null &
  fi
}
restart evaluate29 env CUDA_VISIBLE_DEVICES= bash cmd29.sh evaluate29.py
restart drift29 env CUDA_VISIBLE_DEVICES= bash cmd29.sh drift29.py
restart observe29 python3 -B -u observe29.py
exec 7>&-
exec bash run29.sh
