from setup33 import *
from bank33 import Ordinary
guard()
from clock33 import check
st=json.loads((J/'proof/final.json').read_text())
ck=st['ck']
assert ck['k']==350000 and ck['run']==RUN and sha(J/'ck'/ck['file'])==ck['sha']
v=torch.load(J/'ck'/ck['file'],map_location='cpu',weights_only=False,mmap=True)
assert v['k']==350000 and v['run']==RUN and v['actor']==get_actor(350000)[1]==st['actor']
assert not v['global_cursor'] and v['batch'] is None and v['ema'] and v['flags'] is not None
for q in ['optim','pi_optim']:assert all(int(t['step'])==350000 for t in v[q]['state'].values())
assert len(v['memory']['index'])==350 and v['steps']['aux_entered']==43750
c=check(J/'logs/committed.csv',True)
atom(J/'proof/verified_end.json',dict(run=RUN,sha=ck['sha'],clock=c,rows=v['replay']['total_rows'],loaded=True,keys=list(v)),True)
