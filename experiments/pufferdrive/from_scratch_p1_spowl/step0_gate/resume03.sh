#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode_case() {
    local arm="$1" mode="$2" safe_name
    safe_name="${mode//./_}"
    if python3 - "$arm/$mode" <<'PY'
import json,sys
raise SystemExit(0 if sys.argv[1] in json.load(open('check03_updates.json')) else 1)
PY
    then
        return
    fi
    if ! bash run_step0.sh check03.py update --arm "$arm" --mode "$mode" >"check03_${arm}_${safe_name}.log" 2>&1; then
        python3 - "$arm/$mode" "check03_${arm}_${safe_name}.log" <<'PY'
import json,sys
from pathlib import Path
p=Path('check03_updates.json')
a=json.loads(p.read_text())
err=Path(sys.argv[2]).read_text().splitlines()
a[sys.argv[1]]=dict(status='FAIL',error='\n'.join(err[-8:]),temp_clone_updates_executed=None)
p.write_text(json.dumps(a,indent=2)+'\n')
PY
    fi
}
for arm in A B C; do
    mode_case "$arm" CapturedUpdate
done
for arm in B C; do
    mode_case "$arm" torch.compile
done
for arm in A B C; do
    if ! bash run_step0.sh check03.py e2e --arm "$arm" >"check03_e2e_${arm}.log" 2>&1; then
        python3 - "$arm" <<'PY'
import json,sys
from pathlib import Path
p=Path('check03_e2e_progress.json')
a=json.loads(p.read_text()) if p.is_file() else {}
a[sys.argv[1]]=dict(status='FAIL',error=Path('check03_e2e_'+sys.argv[1]+'.log').read_text().splitlines()[-6:])
p.write_text(json.dumps(a,indent=2)+'\n')
PY
    fi
done
bash run_step0.sh check03.py finish
python3 report_step0.py
