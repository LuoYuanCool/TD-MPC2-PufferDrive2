"""Collect only training statistics, frozen experiment settings and run logs, without data or weights."""
from pathlib import Path
import hashlib,zipfile
here=Path(__file__).resolve().parent
assert here.name=='pilot_09_policy'
dest=here.parent/'pilot_09_policy_keep'/'export'
dirs=[here]+[here.parent/f'pilot_09_policy_{s}' for s in ['keep','s910','s911']]
with zipfile.ZipFile(dest/'logs.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for root in dirs:
        for rel in ('config.json','scores_*.json','[A-E]/*.json','[A-E]/fit.jsonl','[DE]/critical*.csv',
                    '[DE]/train*.csv','warm/fit.jsonl','logs/*.log','data/identity.json','data/selection.*','*.py','*.sh'):
            for p in sorted(root.glob(rel)):
                z.write(p,p.relative_to(here.parent))
for p in sorted(dest.iterdir()):
    if p.is_file():print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name)
