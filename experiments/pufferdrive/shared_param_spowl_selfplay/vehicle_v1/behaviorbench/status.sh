#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 -B - <<'PY'
import pathlib, json, time
A=pathlib.Path('storage').resolve()
R=A/'womd_v1_3_1'
val=R/'uncompressed/scenario/validation'
inv=json.loads((A/'source_inventory/metadata.json').read_text())
done=[v for v in inv if (f:=val/pathlib.Path(v['name']).name).exists() and f.stat().st_size==int(v['size'])]
inflight={}
for f in val.parent.rglob('*'):
    if f.is_file() and f.suffix in ('.gstmp','.part','.first'):
        key=f.name.split('00150')[0]
        inflight[key]=max(f.stat().st_blocks*512,inflight.get(key,0))
started=sum(inflight.values())
n=sum(int(v['size']) for v in done)
print(time.strftime('%F %T %Z'),f'  完整分片 {len(done)}/{len(inv)}   已落盘 {n/1e9:.2f} GB   传输中暂存 {started/1e9:.2f} GB')
print('索引',len(list((R/'index').glob('*.json'))),'/ 150   已核验原图',len(list((R/'benchmark_binaries').glob('*.json'))),'/ 1781')
if (A/'official/verified.json').exists():
    print('官方清单匹配',json.loads((A/'official/verified.json').read_text())['pairs'],'/ 2000')
d=A/'results/official/pilot29'
if d.exists():
    for sp in ('pufferinter','pufferrandom'):
        n=sum(len(f.read_bytes().splitlines()) for f in (d/sp).glob('part_*/*.jsonl'))
        print(sp,n,'/ 8000')
    if (d/'summary.json').exists():
        print('汇总完成',d/'summary.json',json.loads((d/'summary.json').read_text())['overall']['score'])
for log in ('official','prepare_v2','batch'):
    p=A/f'logs/{log}.log'
    if p.exists():
        tail=p.read_text().strip().splitlines()
        if tail:print(log,tail[-1][:180])
PY
