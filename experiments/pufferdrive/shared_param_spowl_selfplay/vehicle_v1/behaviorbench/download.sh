#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
A=$(readlink -f storage)
D=$A/womd_v1_3_1/uncompressed/scenario/validation
mkdir -p "$D" "$A/cache/tmp" "$A/source_inventory" "$A/logs"
export TMPDIR="$A/cache/tmp"
exec 8>"$A/download.lock"
flock -n 8 || exit 1
prefix=gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario/validation
list=$A/source_inventory/v131.list
./cloud.sh storage ls -l "$prefix/" > "$list.part"
python3 - "$list.part" "$D" <<'PY'
import sys,shutil,pathlib
q=[s.split() for s in open(sys.argv[1]) if 'gs://' in s]
assert len(q)==150,len(q)
assert {r[-1].split('/')[-1] for r in q}=={f'validation.tfrecord-{k:05d}-of-00150' for k in range(150)}
d=pathlib.Path(sys.argv[2]);need=0
for r in q:
    p=d/r[-1].split('/')[-1]
    if not p.exists():need+=int(r[0])
    else:assert p.stat().st_size==int(r[0]),p
print('validation bytes',sum(int(r[0]) for r in q),'remaining',need,flush=True)
if shutil.disk_usage(d).free<need+(35<<30):raise OSError('not enough space')
PY
mv -f "$list.part" "$list"
B=$PWD
"$HOME/tdmpc2/.venv/bin/python" -B "$B/inventory_gcs.py"
./prep_python.sh "$B/ranges.py" --workers 32
./prep_python.sh "$B/ranges.py" --verify
python3 - "$list" "$D" <<'PY'
import sys,pathlib
q=[s.split() for s in open(sys.argv[1]) if 'gs://' in s]
d=pathlib.Path(sys.argv[2]);assert len(q)==150
for r in q: assert (d/r[-1].split('/')[-1]).stat().st_size==int(r[0]),r[-1]
print('150 shards verified')
PY
