"""Lock split IDs first. Zero-policy stochastic rolls run in a process with private RNGs."""
import os,sys,json
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ['P11_WOMD']='0'
sys.path.insert(0,str(root.parent/'pilot_11'))
import model11
import collect17 as sim
import torch,numpy as np
from common import math as tdmath

@torch.no_grad()
def gather(ids,b,ck):
    env=model11.VehicleEnv(sim.TROOT,len(ids),20261900+b,1,map_ids=ids,evaluation=True,condition_mode='train',route='Global')
    try:
        head=sim.install(ck['model'],env.envs[0])
        gen=torch.Generator().manual_seed(190000+b)
        active=env.active_mask.astype(bool).copy()
        who=np.argwhere(active)
        x=np.zeros((len(who),4,1126),'f')
        aa=np.zeros((len(who),90,2),'f')
        y=np.full(active.shape,-1,int)
        end=np.zeros_like(y)
        for i,mid in enumerate(ids):assert env.identity(i)['scenario_id']==sim.roster[mid]['scenario_id']
        tracks=[int(env.slot_identity(int(i),int(j))['track_id']) for i,j in who]
        for t in range(90):
            alive=active&(y<0)
            lanes=alive.any(1)
            if not lanes.any():break
            used=active&lanes[:,None]
            obs=env.actor_observations()[used]
            if t<4:x[used[active],t]=obs
            h=sim.encode(obs)
            for n in ('_pi.0','_pi.1'):
                h=torch.nn.functional.mish(sim.ln(sim.lin(h,head,n),head,n))
            mu,sd=sim.lin(h,head,'_pi.2').chunk(2,-1)
            std=tdmath.log_std(sd,ck['model']['log_std_min'],ck['model']['log_std_dif']).exp()
            a=(mu+std*torch.randn(mu.size(),generator=gen)).tanh().numpy()
            acts=np.zeros((*active.shape,2),'f')
            acts[used]=a
            aa[used[active],t]=a
            u=env.step_all_agents(acts,lanes)
            e=u['events']
            done=alive&((e>0)|u['terminated'].astype(bool)|u['truncated'].astype(bool))
            y[done]=np.where(e[done]>0,e[done],np.where(u['reached'][done],0,3))
            end[done]=t+1
        assert (end[active]>0).all()
        return [dict(mid=int(ids[i]),track=tracks[k],slot=int(j),scenario=sim.roster[ids[i]]['scenario_id'],version=0,
                x=torch.from_numpy(x[k].copy()),a=torch.from_numpy(aa[k,:end[i,j]].copy()),y=int(y[i,j]),T=int(end[i,j]))
                for k,(i,j) in enumerate(who)],int(end.max(1).sum())
    finally:env.close()

def main():
    sim.enforce_strict_fp32(1,label='initial')
    sim.device='cpu'
    torch.set_num_threads(1)
    perm=np.random.default_rng(20261222).permutation(sorted(sim.train)).tolist()
    # Same diagnostic roster as the revision, held out from all added labels.
    split=dict(diagnostic=perm[:512],confirm=perm[512:1024],initial=perm[1024:1280],uniform=perm[1280:],dev=sim.dev)
    assert len(set(perm+sim.dev))==8721
    import csv
    for f in (root/'eval/rosters').glob('*.csv'):
        rows=list(csv.DictReader(f.open()))
        if f.stem=='dev':
            assert {(int(r['map_id']),r['scenario_id'],int(r['track_id'])) for r in rows}=={(m,sim.roster[m]['scenario_id'],int(sim.roster[m]['track_id'])) for m in sim.dev}
        else:assert not {r['scenario_id'] for r in rows}.intersection(r['scenario_id'] for r in sim.roster.values())
    if (root/'split.json').exists():assert sim.load(root/'split.json')==split
    else:sim.dump(root/'split.json',split)
    if 'lock' in sys.argv:return
    ck=sim.get(root/'zero/pilot_01/common/checkpoints/step-00000000.pt')
    assert ck['gradient_updates']==0
    data=[];steps=0
    for j in range(4):
        rows,n=gather(split['initial'][64*j:64*j+64],j,ck)
        data+=rows;steps+=n
    print('INIT',len(data),sum(r['T']>3 for r in data),steps,np.bincount([r['y'] for r in data]))
    sim.save(root/'initial.pt',dict(rows=data,steps=steps))
if __name__=='__main__':main()
