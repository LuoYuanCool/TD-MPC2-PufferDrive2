from diag_env import *
sys.path.append(str(RUN.parent/'diagnose_world_model_critic'))
from planner_trace import trace
from numerical_parity import probe

@torch.no_grad()
def run():
    a=agent()
    states=torch.load(RAW/'fork-states.pt',map_location='cpu',weights_only=False)
    idx=np.random.default_rng(1809).choice(len(states),32,replace=False)
    chosen=[states[i] for i in idx]; rows=[]; comparisons=[];network=None
    for off in (0,16):
        group=chosen[off:off+16]; maps=[s['map_id'] for s in group]
        bank=np.stack([s['obs'] for s in group]);first=np.array([s['t']==0 for s in group])
        x=torch.from_numpy(bank).cuda();previous=torch.stack([s['previous'] for s in group],dim=1).cuda()
        for precision in ('high','highest'):
            for s,q in zip(group,probe(a,x,first,previous,2840+off,precision)):
                rows.append(dict(map_id=s['map_id'],**q))
        torch.set_float32_matmul_precision('high')
        d=trace(a,bank,first,previous,2840+off)
        e=MixedBatch(CFG['drive_validation_dir'],16,SEED,8,map_ids=maps,network=network,evaluation=True)
        network=e.network
        try:
            for typ in ('chosen','scalar','actor'):
                for i,s in enumerate(group):e.restore_slot(i,s) if hasattr(e,'restore_slot') else DiagnoseBatch.restore_slot(e,i,s)
                prev=d['mean'].clone();on=np.ones(16,bool);total=np.zeros(16);hit=np.zeros(16,bool);goal=np.zeros(16,bool)
                for t in range(90):
                    if t:
                        torch.manual_seed(SEED+99301+off*101+t)
                        u=a.act_batch(e.obs,np.zeros(16,bool),True,previous=prev)
                    else:u=d[typ]
                    _,r,te,tr=e.step(u,on);total+=.95**t*r*on; hit|=on&(e.stats['event']!=0);goal|=on&te
                    on&=~(te|tr)
                    if not on.any():break
                for i,s in enumerate(group):comparisons.append(dict(map_id=s['map_id'],policy=typ,real_return=total[i],hit=hit[i],goal=goal[i]))
        finally:e.close()
    atomic_csv(RAW/'planner-precision.csv',rows);atomic_csv(RAW/'planner-first-action-control.csv',comparisons)
    print('Scalar, batched, and prior first actions evaluated on real identical states',flush=True)
if __name__=='__main__':run()
