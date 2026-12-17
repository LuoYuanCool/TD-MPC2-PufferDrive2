"""Compare archived initialization and sampling evidence. Never restore either branch."""
from pathlib import Path
import csv,json,torch
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'C_v12'
order=json.loads((ROOT/'configs/experiment.json').read_text())['training_order']
def read(p):return json.loads(p.read_text())
def initial(p):
    ck=torch.load(p/'checkpoints/step-00000000.pt',map_location='cpu',mmap=True,weights_only=False)
    assert ck['group']==p.name and ck['gradient_updates']==0 and ck['experiment']==p.parent.name
    tensors={k:v for k,v in ck['model'].items() if torch.is_tensor(v) and not v.is_meta}
    assert tensors
    warm=read(p/'configs/warmup.json')
    warm.pop('seconds')
    warm['readout'].pop('total_seconds')
    return tensors,warm
def samples(p):
    if not (p/'logs/samples.jsonl').is_file():return {}
    with (p/'logs/samples.jsonl').open() as f:
        return {r['step']:(r['ids'],r['times']) for line in f if line.endswith('\n') for r in [json.loads(line)]}
def compare(a,b):
    x,w=initial(a);y,v=initial(b)
    ax,bx=samples(a),samples(b)
    shared=x.keys()&y.keys()
    return dict(left=a.parent.name+'_'+a.name,right=b.parent.name+'_'+b.name,seed=int(a.name[1]),model_tensors=len(x),
        changed_tensors=len(x.keys()^y.keys())+sum(not torch.equal(x[k],y[k]) for k in shared),
        policy_equal=all(torch.equal(x[k],y[k]) for k in shared if k.startswith(('_encoder.','_pi.'))),
        warmup_equal=w==v,warmup_vehicles=w['vehicles'],warmup_committed=w['committed'],
        readout_seed=w['readout']['seed'],imagination_seed=120000+int(a.name[1]),
        **{f'same_ids_times_{t}':ax[t]==bx[t] if t in ax and t in bx else 'NA' for t in [1,5000,10000,50000,100000]})
def main():
    path=ROOT/'alignment.csv'
    pairs=[(p/g,p/('B'+g[1])) for p in (OLD,ROOT) for g in order if g[0]=='D']+[(ROOT/g,OLD/g) for g in order]
    rows=[compare(a,b) for a,b in pairs if all((p/'evaluations/0/default_actor.json').is_file() for p in [a,b])]
    with path.with_suffix('.tmp').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)
    print('Initial alignment checks',len(rows))
if __name__=='__main__':main()
