from shared import *
import risks,batches,instant,gc

def node(g,k,src,obs,w):
    print('CPU mmap',g,k)
    saved=torch.load(src,mmap=True,map_location='cpu',weights_only=False)
    assert (saved['experiment'],saved['group'],saved['gradient_updates'],saved['spec']['seed'])==('C_v12',g,k,int(g[1]))
    ag,read=network.build(saved)
    grad=[]
    f=risks.first_compare(ag,read,g,k,obs,w,grad)
    print(g,k,'J0,1,3 Brier',*[f[0][f'J{i}_bs'] for i in (0,1,3)],
          'diff',*[f[0]['bs3_minus_1'+s] for s in ('','_low','_high')],flush=True)
    spans=batches.sample(saved)
    batches.batches(ag,read,saved,spans,grad)
    batches.replay(ag,read,saved,spans,grad)
    return f,grad

def run():
    w=weights()
    if not (OUT/'immediate.csv').exists():
        instant.run(w)
    tables=['first_risk','gradients']
    file=[OUT/(s+'.csv') for s in tables]
    data=[pd.read_csv(p) if p.exists() else pd.DataFrame() for p in file]
    obs=None
    for g,k in GROUPS:
        if not inputs.ready(g,k): continue
        src=inputs.ROOT/g/'checkpoints'/f'resume-{k:08d}.pt'
        if not src.is_file(): continue
        if all(len(t) and ((t.model==g)&(t.step==k)).any() for t in data): continue
        if obs is None: obs=risks.starts()
        result=node(g,k,src,obs,w)
        gc.collect()
        for i,records in enumerate(result):
            meta=dict(experiment='C_v12',model=g,seed=int(g[1]),step=k,risk_path='full' if g[0]=='D' else 'stop')
            prev=data[i]
            if len(prev):prev=prev[~((prev.model==g)&(prev.step==k))]
            part=pd.DataFrame([dict(**meta,**r) for r in records])
            data[i]=pd.concat([prev,part],ignore_index=True) if len(prev) else part
            save(data[i],file[i])
        print('saved',g,k,flush=True)
    if '--data-only' not in sys.argv:
        from review import write
        write()
if __name__=='__main__':run()
