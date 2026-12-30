"""One frozen Actor per rollout. Separate the short checks and this run's training data."""
from pathlib import Path
import csv
import sys
from time import monotonic
import torch
import numpy as np
import collect17 as sim
from pilot_09_policy_keep.core09 import digest, get, load, table, save, dump, pi
from cohorts17 import read
ROOT=Path(__file__).resolve().parent
HIST=ROOT.parent/'pilot_17'
PILOT10=ROOT.parent/'pilot_10_retention'
C=ROOT/'correction'
P=HIST/'correction'
BASE=sim.EMA.relative_to(ROOT)
def frozen(shared):
    sim.enforce_strict_fp32(sim.EVAL_SEED,label='pilot18/WOMD')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return sim.load_policy((HIST if shared==P else ROOT)/BASE)

def ckpath(shared,folder,b):
    if b==0:return shared/'warm.pt'
    if folder==ROOT/'quick/A':return PILOT10/'G909'/f'round{b}.pt'
    if folder==ROOT/'quick/D':return P/f'round{b}.pt'
    return folder/f'round{b}.pt'

def play(ids,head):
    rows=[]
    for j in range(0,len(ids),40):
        group=ids[j:j+40]
        y,end=sim.drive(group,head)
        rows.extend([dict(map_id=i,scenario_id=sim.roster[i]['scenario_id'],track_id=int(sim.roster[i]['track_id']),
                          y=int(a),end=int(b)) for i,a,b in zip(group,y,end,strict=True)])
    return rows

def measure(folder,b,head,train=None):
    if train is None:train=play(sim.train,head)
    dev=play(sim.dev,head)
    row={'block':b,'step':(b+1)*256}
    for split,rows in [('train',train),('dev',dev)]:
        table(folder/f'{split}{b}.csv',[{k:r[k] for k in ('map_id','scenario_id','track_id','y','end')} for r in rows])
        row[split]=np.bincount([int(r['y']) for r in rows],minlength=4).tolist()
    print(folder.name,row,flush=True)
    return row

def ref(arm):
    folder=ROOT/'quick'/arm
    folder.mkdir(exist_ok=True)
    m=frozen(P)
    if arm=='base':
        measure(folder,-1,m,read(P/'base.csv'))
        measure(folder,0,get(P/'warm.pt')['head'],read(P/'auto0.csv'))
    else:
        for j in [1,2]:
            state=get(ckpath(P,folder,j))
            assert state['step']==(1+j)*256
            measure(folder,j,state['head'],read(P/f'auto{j}.csv') if arm=='D' else None)
    print('REFERENCE_DONE',arm)

def collect(shared,folder,b,ck,origin,agenda,previous):
    # Reuse the historical sampler and native success verification, with no writes to previous runs.
    assert b in range(1,9) and ck['step']==(1+b)*256 and agenda['train']==sim.train
    plan=agenda['rounds'][b]
    history=set(i for r in previous for i in r['new']['mid'].tolist())
    sim.OUT=folder
    w=ck['head']
    rows,new=sim.autonomous(w,plan,origin,history,b,digest(folder/f'round{b}.pt'))
    demos,steps=sim.query(w,plan,agenda['acts'],rows,b)
    critical,lost,k=sim.critical(w,plan['probe'],rows)
    out=dict(step=ck['step'],source=digest(folder/f'round{b}.pt'),parent_id=ck['parent_id'],
             demo=sim.pack_segments(demos),critical=sim.pack_segments(critical),
             new=sim.pack_segments(new),lost=lost,query_steps=steps,probe_steps=k)
    save(folder/f'data{b}.pt',out)
    full=[rows[i] for i in sim.train]
    table(folder/f'auto{b}.csv',full)
    print('collect',folder.name,b,'demo,critical,new',len(demos),len(critical),len(new),flush=True)
    return out,full

if __name__=='__main__':ref(sys.argv[1])
