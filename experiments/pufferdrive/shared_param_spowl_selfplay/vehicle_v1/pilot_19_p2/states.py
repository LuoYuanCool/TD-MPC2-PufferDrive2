import torch,numpy as np,json
from locate import root,find
import collect17 as sim
from all_agents_env import DDR_PARAMS_PATH
@torch.no_grad()
def make():
    ddr=json.loads(DDR_PARAMS_PATH.read_text())
    sim.enforce_strict_fp32(sim.EVAL_SEED,label='objective-state')
    sim.device='cpu'
    torch.set_num_threads(1)
    ids=json.loads((root/'split.json').read_text())['diagnostic']
    prev={r['mid']:r for r in sim.get(root/'heldout/B1/10000.pt')['rows']}
    env=sim.environment([sim.roster[ids[0]]],sim.TROOT)
    try:
        w=sim.install(sim.get(find('B1',10000))['model'],env.envs[0])
        rad=float(env.cfg['goal_radius'])
    finally:env.close()
    x=[];amp=[];used=[]
    for part in np.array_split(ids,16):
        res=sim.drive(part,w,record=True)
        for j,i in enumerate(part.tolist()):
            if i not in prev:continue
            r=prev[i];t=r['t']
            if int(r['T'][0])<=3:continue
            seq=torch.from_numpy(res['x'][j,t:t+4])
            assert torch.equal(r['x'],seq[0]) and torch.equal(r['r'][0],seq[-1])
            x.append(seq.clone());used.append(i)
            amp.append(ddr['goal_weight']*np.clip((float(sim.roster[i]['initial_distance'])-rad)/ddr['goal_ramp_m'],0,1))
    assert len(x)>=256 and rad==2.
    # Sampling locked before looking at cross-model scores.
    rng=np.random.default_rng(191941)
    v=rng.permutation(len(x))[:256]
    p=torch.zeros(3,256,9)
    p[:,:,5]=1.;p[:,:,8]=1.;p[:,:,6]=torch.tensor(amp)[v].float()
    sim.save(root/'heldout/states.pt',dict(ids=[used[i] for i in v],obs=torch.stack(x,1)[:,v].contiguous(),packed=p))
    sim.dump(root/'heldout/states.json',dict(total=len(x),ids=[used[i] for i in v],radius=rad))
    print('STATES',len(used))
if __name__=='__main__':make()
