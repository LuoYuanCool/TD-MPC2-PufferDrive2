"""Read-only audit. Run from the server's pilot_23 directory with the original training environment."""
import numpy as np,torch,json,collections
from pathlib import Path
f=torch.load('bulk/D20/pairs/99000.pt',map_location='cpu',mmap=True,weights_only=False)
h=f['hist']
pool=set(json.load(open('split.json'))['uniform'])
print(len(h),len(pool),len(pool-set(h)),len(set(h)-pool))
held=[m for m in h if m in pool and 'tape' in h[m]]
tape=[np.array(h[m]['tape']) for m in held]
print(f.keys(),h[held[0]].keys(),len(held),tape[0].shape)
print("active",len([m for m in held if h[m]['y']==0]))
def pct(x):return np.round(np.percentile(x,[0,25,50,75,95,100]),3).tolist()
print("length",pct([len(i) for i in tape]))
a=np.concatenate(tape)
print("actions",a.shape,pct(a[:,0]),pct(a[:,1]))
for t in [.95,.999,1.]:
 print('saturation',t,(abs(a)>=t).mean(0).tolist(),sum((r[:,0]>t-1.e-7).any() and (r[:,0]<-t+1.e-7).any() for r in tape))
def flips(r):
 y=r[abs(r[:,0])>=.95,0]
 return int((y[:-1]*y[1:]<0).sum())
print('switch quantiles',pct([flips(r) for r in tape]),'any',sum(flips(r)>0 for r in tape))
print('adjacent big changes',sum((abs(np.diff(r[:,0]))>1.8).sum() for r in tape),sum((abs(np.diff(r[:,0]))>1.8).any() for r in tape))
print('steer reverse at .18',sum((r[:,1]>.18).any() and (r[:,1]<-.18).any() for r in tape))
print('counts success switch, most recent',collections.Counter([bool(h[m]['switches']) for m in held]),collections.Counter([int(h[m]['last'])//10000 for m in held]))
mem=f['mem']
kept=[m for m in mem if m in pool]
print("mem size, frames, directed, switch",len(kept),sum(len(mem[m]['x']) for m in kept),sum((abs(mem[m]['neg'])>0).any() for m in kept),sum(h[m]['switches']>0 for m in kept))
print("latest fail",sum(h[m]['y']!=0 for m in held),sum(h[m]['y']!=0 for m in kept))
print("eligible at 100k before refresh",sum(mem[m]['k']>=92000 for m in kept))
print("frac extreme act: consistency at next 1-5 frames")
for delay in [1,2,3,6,12]:
  seq=[(u[:-delay,0],u[delay:,0]) for u in tape if len(u)>delay]
  cmp=np.concatenate([np.stack(j,1) for j in seq])
  print(delay,len(cmp), (cmp.prod(1)<-.9).mean(), np.median(abs(cmp[:,1]-cmp[:,0])))
rev=[int(((u[:-2,0]*u[1:-1,0]<-.9)&(u[1:-1,0]*u[2:,0]<-.9)).sum()) for u in tape]
print("+-+ exact strong",sum(r>0 for r in rev),sum(rev))
root=Path('../pilot_20/bulk/D/pairs')
fn=list(sorted({h[m]['last'] for m in held}));print("last",len(fn),fn[:3],sum((root / (str(k)+'.success.pt')).exists() for k in fn))
mismatches=0; missing=0; shapes=set();verified=0
for k in fn:
    file=root/(str(k)+'.success.pt')
    if not file.exists():continue
    ds=torch.load(file,map_location='cpu',mmap=True,weights_only=False)
    for m in held:
        if h[m]['last']!=k:continue
        if m not in ds:missing+=1;continue
        row=ds[m];shapes.add((row['x'].shape[-1],row['a'].shape[-1]))
        if (row['y']!=0 or row['how']!='auto' or not np.array_equal(np.array(row['a']),h[m]['tape']) or row['x'].shape[0]!=len(row['a'])):mismatches+=1
        else:verified+=1
print('last k sample',row.keys())
print('verified',verified,'missing',missing,'mismatches',mismatches,'shapes',shapes)
