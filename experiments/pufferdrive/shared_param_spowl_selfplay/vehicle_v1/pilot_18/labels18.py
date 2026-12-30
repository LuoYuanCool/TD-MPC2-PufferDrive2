"""Post-run check of the sampled steering labels, distinct from the autonomous keep set."""
from sim18 import C, HIST, ROOT, PILOT10, get, read, table, torch, dump
from learn18 import frame_tags

def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(p,q) for p,q in zip(a,b))
    return a==b

def main():
    torch.set_num_threads(1)
    out=ROOT/'formal'
    rows=[]
    groups={int(r['map_id']):r for r in read(C/'base.csv')}
    table(out/'near_train.csv',read(HIST/'eval/rosters/near_train.csv'))
    def check(a,b):
        p=get(a);q=get(b)
        return {k:same(p[k],q[k]) for k in ('head','optim','step')}
    eq=dict(warm=check(C/'warm.pt',HIST/'correction/warm.pt'),CD=check(out/'C/round1.pt',out/'D/round1.pt'),
            BF=check(out/'B/round1.pt',ROOT/'quick/F/round1.pt'))
    for b in range(1,10):
        eq['A'+str(b)]=check(out/f'A/round{b}.pt',PILOT10/(f'G909/round{b}.pt' if b<4 else f'I909/round{b-3}.pt'))
    for arm in 'ABCD':
        src=out/arm
        demos=[]
        for b in range(1,10):
            d=get((C if b==1 else src)/f'data{b-1}.pt')['demo']
            ids=get(src/f'draws{b}.pt')['demo']
            assert ids.shape==(256,64)
            use=[d]+(demos if arm=='D' else [])
            a=torch.cat([p['a'][:,1] for p in use])[ids]
            kind=torch.cat([frame_tags(p,groups) for p in use])[ids]
            history=ids>=len(d['a'])
            assert int(history.sum())==(8192 if arm=='D' and b>1 else 0)
            for sample,keep in [('full',ids>=0),('current',~history),('history',history)]:
                for label,mask in [('all',keep),('turn',keep&kind)]:
                    z=a[mask]
                    if z.numel():
                        rows.append(dict(arm=arm,block=b,source=sample,group=label,frames=z.numel(),
                            mean_s=z.mean().item(),abs_s=z.abs().mean().item(),positive=int((z>0).sum()),
                            negative=int((z<0).sum())))
            demos.append(d)
    table(out/'labels.csv',rows)
    dump(out/'optimizer_check.json',eq)
    print('parameter and optimizer matches',eq)
if __name__=='__main__':main()
