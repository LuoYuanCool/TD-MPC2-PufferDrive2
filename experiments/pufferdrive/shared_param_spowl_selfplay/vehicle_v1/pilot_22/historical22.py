from pathlib import Path
import json,torch, numpy as np,csv,hashlib
from collections import Counter
old=Path('../pilot_20/bulk')
out={}
for k,N,exp in [(100000,128,(1450,156)),(0,512,(5843,695))]:
 path=old/('D' if k else 'zero')/'pairs'/f'{k}.pt'
 z=torch.load(path,map_location='cpu',weights_only=False)
 tr=json.loads(path.with_suffix('.trace.json').read_text())
 rows=[]
 for group in z['ce']:
  for m,i,w in group:
   j,b=divmod(-1-i,3);a=tr[j+b*N]
   assert (m,a['how'])==(a['m'],['auto','near','wide'][b])
   t,L,T,y=[a[f] for f in ('t','L','T','y')]
   mask=np.zeros(T,bool);mask[t:t+L]=1
   for step,x,r,act,label,plan in w:
    u=90-round(float(x[-2])*90);q=90-round(float(r[-2])*90)
    assert step==k and q==u+3 and 0<=u<=T-4 and label==(T-q-1 if not y else y+89)
    future=int(mask[q+1:].sum());assert bool(future)==(max(q+1,t)<min(t+L,T))
    rows.append(dict(k=k,m=m,uid=i,how=a['how'],start=t,L=L,T=T,y=y,i=u,q=q,future=future,plan=plan,label=label,trace=a['hash']))
 out[k]=[len(rows),sum(r['future']>0 for r in rows)]
 print(k,out[k],len(set(r['m'] for r in rows if r['future'])),flush=True)
 with open(f'evidence/old{k}.csv','w') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
 assert tuple(out[k])==exp
Path('evidence/old.json').write_text(json.dumps(out))
