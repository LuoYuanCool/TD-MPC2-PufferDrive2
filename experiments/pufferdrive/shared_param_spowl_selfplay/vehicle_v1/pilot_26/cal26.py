"""Additional offline calibration. The simulator inputs are frozen read-only probes."""
from probe26b import folder,points,deepcopy
from base26 import *
import subprocess
@torch.no_grad()
def calibration(k):
 from pilot_model import create_agent,cv4,task_scores,safety_members
 cv4.base.enforce_strict_fp32(20261119,label='P26B/calibration')
 ck=get(root/f'restore/{k}.pt')
 assert ck['run']==RUN and ck['gradient_updates']==k
 ag,_,_=create_agent(ck['layout'],'D',seed=1,compile_flag=False)
 ag.ec=deepcopy(ag.model._encoder);ag.ec.load_state_dict(ck['ec']);ag.load(ck)
 ag.model.eval();ag.ec.eval()
 q=get(folder/f'{k}.roll.pt')
 assert digest(deploy(ag))==q['version']==rd(folder/f'{k}.json')['version']
 cases=[]
 for r in q['base'].values():
    cases.append((r,0,'base'))
    if r['T']>5:cases.append((r,5,'base'))
 cases.extend((r,5,'branch') for r in q['branches'] if r['n']==1)
 x,a=[torch.as_tensor(np.stack([r[key][t] for r,t,_ in cases]),device=ag.device) for key in ('x','a')]
 w=ag.model.encode(x,None)
 goal,prob,full=task_scores(ag,w,a)
 risk=safety_members(ag,w,a,detach=True)[0].mean(0)
 val=torch.cat([goal,prob,full[:,90:],risk],dim=1).cpu().numpy()
 assert np.isfinite(val).all() and np.allclose(val[:,1:5].sum(1),1,atol=1.e-5)
 rows=[]
 for (r,t,n),v in zip(cases,val.tolist(),strict=True):
    rows.append(dict(m=r['m'],t=t,kind=n,axis=r.get('axis'),sign=r.get('sign'),outcome=r['y'],steps=r['T'],trace=r['hash'],
     weighted=v[0],goal=v[1],collision=v[2],exit=v[3],timeout=v[4],risk=v[5]))
 write(folder/f'{k}.values.json',dict(k=k,run=RUN,version=q['version'],cases=rows))
 print('CAL',k,len(rows),np.round(val[:1],5))
if __name__=='__main__':
 if len(sys.argv)>1:calibration(int(sys.argv[1]))
 else:
    guard=lock('cal')
    for k in points:
        if (folder/f'{k}.values.json').is_file():continue
        while not (folder/f'{k}.json').is_file():
            if (root/'STOP').exists():sys.exit(0)
            time.sleep(45)
        subprocess.run(['bash','cmd26.sh','cal26.py',str(k)],cwd=HOME,check=True)
