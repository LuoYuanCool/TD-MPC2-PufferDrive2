"""Rebuild the first local dual update from real observations and reference operators on CPU."""
from sim34 import *
from bank34 import ref
from pilot34_core import point_rows,dual_step
import numpy as np
torch.set_num_threads(1)
guard()
st=torch.load(J/'ck/full_1.pt',map_location='cpu',weights_only=False,mmap=True)
pi,version=get_actor(0)
model=st['model']
weights={}
for n in pi.state_dict():
    key='_encoder.state.'+n[2:] if n.startswith('e.') else '_pi.'+n[5:]
    weights[n]=model[key]
pi.load_state_dict(weights)
assert digest(pi)==st['actor']
record=json.loads((J/'logs/samples.jsonl').open().readline())
assert record['step']==1 and not st['memory']['gate']['decisions'][0]['written']
d=np.fromfile(J/'logs/K.f32',count=2*517*2,dtype='f').reshape(2,517,2)
assert np.array_equal(d[1],pi.head.K.numpy())
pi.head.K.copy_(torch.from_numpy(d[0]))
assert not pi.head.K.any()
families=[];probes=[]
for h,name in enumerate(('new','old')):
    batch=[z for z in record['rows'] if z[0]==h]
    if not batch:continue
    xs=[];ys=[];which=[]
    for tag,v,m,i,t,ax in batch:
        g=ref((v,m,name));j=g['v'].index(i);assert t<g['T'][j] and g['mask'][j,t,ax]
        xs.append(g['x'][j,t]);ys.append(g['a'][j,t]);which.append(ax)
    x=torch.tensor(np.stack(xs));y=torch.tensor(np.stack(ys))
    X,u=pi.parts(x);probes.append(X)
    families.append(point_rows(X,u[:,:2],y,0 if not h else torch.tensor([.15,.06]),F.one_hot(torch.tensor(which),2).bool(),1.))
probes.append(pi.parts(st['memory']['gate']['refs']['x'])[0])
dk,residual=dual_step(families,torch.cat(probes))
report=dict(run=RUN,step=1,initial=version,actor=st['actor'],new_old_rows=[len(z[1]) for z in families],
    max_abs_K_error=float((dk-torch.tensor(d[1])).abs().max()),delta_norm=float(dk.norm()),residual=float(residual.norm()))
assert report['max_abs_K_error']<1.e-5
atom(J/'proof/independent_1.json',report,True)
print('REFERENCE MATCH',report)
