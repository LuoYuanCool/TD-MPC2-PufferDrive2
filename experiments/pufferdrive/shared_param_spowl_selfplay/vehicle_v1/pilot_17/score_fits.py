"""One offline comparison AFTER correction. Score the same Pilot17 teacher states in each head."""
import json
from pathlib import Path
import torch
from pilot_09_policy_keep.core09 import mu,get,table
from traj17 import windows,errors

ROOT=Path(__file__).resolve().parent
CORR=ROOT/'correction'

@torch.no_grad()
def main():
    assert get(CORR/'round9.pt')['step']==2560
    status=json.loads((ROOT/'logs/reproduction.json').read_text())['pilot_05_ego/R0-LR']
    assert status['max_policy_abs']==0  # valid to use the same encoded states
    heads={'warm':get(CORR/'warm.pt')['head'],'D':get(CORR/'round9.pt')['head']}
    for s in (909,910,911):
        heads[f'I{s}']=get(ROOT.parent/f'pilot_10_retention/I{s}/actor.pt')['head']
    rows=[]
    # The teacher data after the first G round depend on the Pilot17 policy.
    for b in range(1,10):
        d=get(CORR/f'data{b-1}.pt')['demo']
        w=windows(d)
        sid=torch.arange(len(d['n'])).repeat_interleave(d['n'])
        which=sid[w['ix'][:,0]]
        for name,head in heads.items():
            raw=mu(d['z'],head)
            pred=raw.tanh()
            p,v,yaw=errors(pred[w['ix']],w)
            angle=torch.atan2(yaw.sin(),yaw.cos()).abs()
            for j,i in enumerate(d['mid'].tolist()):
                valid=sid==j
                row=dict(block=b,map_id=i,segment=j,model=name,n=int(valid.sum()))
                for k,ax in enumerate(('u','steer')):
                    a=pred[valid,k]
                    y=d['a'][valid,k]
                    e=(a-y).abs()
                    sat=a.abs()>.95
                    for tag,val in dict(mae=e,mse=e.square(),sat=sat,sat_large=sat&(e>1),
                                        sign=(a.sign()!=y.sign()),mu=raw[valid,k]).items():
                        row[ax+'_'+tag]=float(val.float().mean())
                for h in (1,3,6):
                    for tag,x in [('p',p),('v',v.abs()),('yaw',angle)]:
                        valid=(which==j)&w['speed' if tag=='v' else 'mask'][:,h-1]
                        row[f'n_{tag}{h}']=int(valid.sum())
                        row[f'{tag}{h}']=float(x[valid,h-1].mean()) if valid.any() else None
                rows.append(row)
    table(CORR/'stats/frozen_fits.csv',rows)
    print('segments per head',len(rows)//len(heads))
    cache=get(CORR/'cache.pt')
    for b in range(1,9):
        heads['step'+str(256*(b+1))]=get(CORR/f'round{b}.pt')['head']
    records=[]
    mids=cache['ref_mid'].view(-1,8)
    assert (mids==mids[:,:1]).all()
    for name,head in heads.items():
        x=torch.cat([mu(z,head).tanh() for z in cache['ref'].split(512)]).reshape(-1,8,2)
        delta=x-cache['ref_act'].reshape_as(x)
        mae=delta.abs().mean(1)
        sat=(x.abs()>.95).float().mean(1)
        for k,mid in enumerate(mids[:,0].tolist()):
            records.append(dict(map_id=mid,model=name,mae_u=float(mae[k,0]),mae_s=float(mae[k,1]),
                bias_u=float(delta[k,:,0].mean()),bias_s=float(delta[k,:,1].mean()),
                sat_u=float(sat[k,0]),sat_s=float(sat[k,1]),first_du=float(delta[k,0,0]),first_ds=float(delta[k,0,1])))
    table(CORR/'stats/anchors.csv',records)

if __name__=='__main__':
    torch.set_num_threads(1)
    main()
