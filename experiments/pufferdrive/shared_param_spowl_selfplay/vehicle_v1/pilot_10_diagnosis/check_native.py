"""Run one fixed diagnostic tape per scenario. No Actor calls or controller corrections."""
from pathlib import Path
import sys,csv,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'pilot_10_retention'))
import sim09 as sim
with (here/'lengths.csv').open() as f:
    info=list(csv.DictReader(f))
with np.load(here/'feasibility.npz') as f:
    actions=f['actions']; pred=f['pred']
    assert np.array_equal(f['ids'],[int(r['map_id']) for r in info])
assert len(info)==len(actions)==422 and np.isfinite(actions).all() and np.abs(actions).max()<=1
sim.test={int(r['map_id']):r for r in info}
assert len(sim.test)==len(info)
results=[]
for start in range(0,len(info),48):
    rows=info[start:start+48]
    env=sim.new([int(r['map_id']) for r in rows],'test')
    try:
        initial=env.motion().astype(float)
        c,s=np.cos(initial[:,4]),np.sin(initial[:,4])
        n=len(rows)
        y=np.full(n,-1)
        live=np.ones(n,bool)
        discrepancy=np.zeros(n)
        length=np.zeros(n,int)
        for t in range(90):
            a=np.zeros((n,env.cap,2),np.float32)
            a[live,0]=actions[start:start+n,t][live]
            o=env.step_all_agents(a,live)
            dx,dy=(o['motion'][:,:2]-initial[:,:2]).T
            xy=np.column_stack((c*dx+s*dy,c*dy-s*dx))
            err=np.linalg.norm(xy-pred[start:start+n,t,:2],axis=1)
            discrepancy[live]=np.maximum(discrepancy[live],err[live])
            hit=o['events'][:,0]
            end=live&((hit>0)|o['terminated'][:,0].astype(bool)|o['truncated'][:,0].astype(bool))
            tag=np.where(hit>0,hit,np.where(o['reached'][:,0],0,3))
            length[live]+=1
            y[end]=tag[end]
            live&=~end
            if not live.any():break
        assert (y>=0).all()
        for i,row in enumerate(rows):
            results.append(dict(**row,ref_result=int(y[i]),step=int(length[i]),max_diff_m=discrepancy[i]))
    finally:env.close()
print(np.bincount([z['ref_result'] for z in results],minlength=4),np.percentile([z['max_diff_m'] for z in results],[50,95,100]))
with (here/'feasibility_check.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,list(results[0]))
    w.writeheader()
    w.writerows(results)
