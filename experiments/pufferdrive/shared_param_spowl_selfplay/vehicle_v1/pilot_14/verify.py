"""Compare the actual frozen and full snapshots without invoking any learner."""
import json, torch, csv
from pathlib import Path
root=Path(__file__).resolve().parent
def read(f):
    return torch.load(f,weights_only=False,map_location='cpu',mmap=True)
for model in ('D300','C300','C275'):
    base=root.parent/('pilot_12/runs/s1/D' if model[0]=='D' else 'pilot_13/runs/s1/C')
    k=int(model[1:])*1000
    path=base/'checkpoints'/f'step-{k:08d}.pt'
    s=read(path)
    out=root/'out'/model
    out.mkdir(exist_ok=True)
    meta=dict(path=str(path),size=path.stat().st_size,step=k,group=s['group'],scale=float(s['scale']['value']),
            pid=s['pid_readings'],keys=list(s),spec=s['spec'])
    if k==300000:
        r=read(base/'checkpoints/resume.pt')
        for field in ('model','scale','readout'):
            a,b=s[field],r[field]
            if field=='readout':a,b=a['params'],b['params']
            assert a.keys()==b.keys()
            for key in a:
                if torch.is_tensor(a[key]):assert torch.equal(a[key],b[key]),(field,key)
        assert s['pid_readings']==r['pid_readings'] and s['gradient_updates']==r['gradient_updates']
        meta.update(matches_full=True,full_fields=list(r),replay_fields=list(r['replay']['fields']),rng=list(r['rng']),
          adam=[dict(id=i,step=int(v['step']),m=float(v['exp_avg'].norm()),v=float(v['exp_avg_sq'].norm())) for i,v in r['policy_optimizer']['state'].items()])
    else:assert not {'policy_optimizer','replay','rng'} & set(s)
    print(model,k,meta.get('matches_full'),meta['scale'])
    (out/'snapshot.json').write_text(json.dumps(meta,indent=2))
