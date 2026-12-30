"""Post-training diagnostic on the I training split. Replay the last verified action per map."""
from fit10 import *
seed=int(sys.argv[1])
model=ROOT/f'I{seed}'
w=get(model/'actor.pt')['head']
with open(ROOT/f'transfer/{seed}.csv') as f:
    ref={int(r['map_id']):int(r['I']) for r in csv.DictReader(f)}
chosen={}
for j in range(6):
    for r in get(model/f'data{j}.pt')['extra']:
        i=r['map_id'];rank=r['selected']
        if rank:
            rng=np.random.default_rng([seed,i,j//3])
            rng.permutation(3) # consume the onset order used by extend10.explore
            action=rng.uniform(-1,1,(rank,2))[-1]
            chosen[i]=(j,r['t'],(3,6,10,15)[(rank-1)//3],action)
assert set(chosen)<=trainids
rows=[]
for stage in range(6):
    cp=ROOT/f'G{seed}/actor.pt' if not stage else model/f'round{stage}.pt'
    original=get(cp)['head']
    group=sorted(i for i,v in chosen.items() if v[0]==stage)
    for j in range(0,len(group),40):
        ids=group[j:j+40]
        n=len(ids);x=np.zeros((n,90,2),np.float32)
        start=np.empty(n,int);end=start.copy()
        for b,i in enumerate(ids):
            _,t,d,action=chosen[i]
            start[b]=t;end[b]=min(t+d,90)
            x[b,t:end[b]]=action
        def outcome(policy,k=None,teacher=False):
            right=end if k is None else np.minimum(start+k,end)
            return drive(ids,policy,forced=(x,start,right),teacher_at=right if teacher else None)[0]
        before=outcome(original,teacher=True)
        one=outcome(w,1)
        three=outcome(w,3)
        full=outcome(w)
        same=outcome(w,teacher=True)
        for b,i in enumerate(ids):
            rows.append(dict(map_id=i,seed=seed,stage=stage+1,t=int(start[b]),duration=int(end[b]-start[b]),
                     autonomous=ref[i],one=int(one[b]),three=int(three[b]),full=int(full[b]),
                     full_plus_reference=int(same[b]),replay=int(before[b])))
table(ROOT/f'transfer/release{seed}.csv',rows)
print(seed,len(rows),{k:sum(r[k]==0 for r in rows) for k in ('autonomous','one','three','full','full_plus_reference','replay')})
