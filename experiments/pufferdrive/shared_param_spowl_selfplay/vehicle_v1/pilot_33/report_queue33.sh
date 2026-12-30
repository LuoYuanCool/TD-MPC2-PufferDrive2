#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
exec 8>job/report.lock
flock -n 8 || exit 0
echo $$ > job/report.pid
while [[ ! -f job/STOP ]]; do
    if test -s job/diagnosis/REPORT.md; then break;fi
    k=$(python3 -B - <<'PY'
import json
from pathlib import Path
p=Path('job');d=p/'diagnosis'
def data(n,k):
 f=p/n
 return json.loads(f.read_text()).get(k,0) if f.is_file() else 0
step=data('ck/latest.json','k')
done=data('diagnosis/reported.json','k')
ev=[int(s.stem) for s in (p/'eval_all').glob('*.json')]
plan={3000,5000,25000,64000,98000,226224,*range(10000,350001,10000)}
if not (d/'follow350.json').is_file() or not (p/'proof/verified_end.json').is_file():plan.discard(350000)
print(max([s for s in plan if done<s<=step and s//1000*1000 in ev] or [0]))
PY
    )
    if [[ "$k" -gt 0 ]];then
        echo "$(date -Is) $k"
        if bash cmd33.sh audit33.py && bash cmd33.sh score33.py && bash cmd33.sh summary33.py;then
            echo "{\"k\":$k}" > job/diagnosis/reported.tmp
            mv -f job/diagnosis/reported.tmp job/diagnosis/reported.json
        else
            echo "$(date -Is) report error"
            sleep 120
        fi
    fi
    sleep 60
done
