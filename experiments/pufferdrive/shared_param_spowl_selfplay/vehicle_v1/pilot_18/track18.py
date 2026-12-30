"""Training-side and dev-only checkpoint diagnostics. Never imports the eval outcomes."""
from sim18 import *
from cohorts17 import key,write

def labels(rows,oldhard=None):
    dist,ang,v=np.array([[float(r['initial_distance']),float(r['bearing_deg']),float(r['v0'])] for r in rows]).T
    turn=(dist<100)&(abs(ang)>=25)
    mid=turn&(dist>=30)
    g=dict(all=np.ones(len(rows),bool),turn=turn,near=turn&(dist<30),mid=mid,
           mid45_90=mid&(abs(ang)>=45)&(abs(ang)<=90),small=(dist<100)&~turn,long=dist>=100,
           turn_pos=turn&(ang>=25),turn_neg=turn&(ang<=-25),pos=ang>0,neg=ang<0,
           slow=v<2,turn_slow=turn&(v<2),turn_mid=turn&(v>=2)&(v<10),turn_fast=turn&(v>=10))
    if oldhard:
        for k in ['hard52','hard129']:
            g[k]=np.array([key(r) in oldhard[k] for r in rows])
            assert int(g[k].sum())==int(k[4:])
    return g

def change(out,origin):
    return dict(old=int((origin==0).sum()),retained=int(((out==0)&(origin==0)).sum()),
                gained=int(((out==0)&(origin>0)).sum()),lost=int(((out>0)&(origin==0)).sum()),
                net=int((out==0).sum()-(origin==0).sum()),
                lost_collision=int(((origin==0)&(out==1)).sum()),lost_road=int(((origin==0)&(out==2)).sum()),
                lost_timeout=int(((origin==0)&(out==3)).sum()),timeout_accident=int(((origin==3)&np.isin(out,[1,2])).sum()))

def tracking(base,arms,shared,n):
    hard=read(HIST/'eval/rosters/near_train.csv')
    hard={k:{key(r) for r in hard if int(r[k])} for k in ['hard52','hard129']}
    out=[];moves=[]
    for split in ['train','dev']:
        rows=read(shared/'base.csv' if split=='train' else ROOT/'eval/rosters/dev.csv')
        groups=labels(rows,hard if split=='train' else None)
        ids=list(map(key,rows))
        def gety(folder,j):
            r=read(folder/f'{split}{j}.csv')
            assert list(map(key,r))==ids
            return np.array([int(x['y']) for x in r])
        y=gety(base/'base',-1)
        warm=gety(base/'base',0)
        a={b:gety(base/'A',b) for b in range(1,n+1)}
        for arm in arms:
            ys=[y,warm]
            for b in range(1,n+1):
                folder=base/(arm[0] if b==1 else arm)
                ys.append(gety(folder,b))
            for index,current in enumerate(ys):
                b=index-1
                if not arm=='A' and b<1:continue
                for tag,m in groups.items():
                    if not m.any():continue
                    c=current[m]
                    meta=dict(arm=arm,step=256*index,split=split,group=tag,n=len(c))
                    cn=np.bincount(c,minlength=4)
                    stable=np.logical_and.reduce([z[m]==0 for z in ys[index-2:index+1]]) if index>=2 else None
                    out.append(dict(**meta,safe=cn[0],collision=cn[1],offroad=cn[2],timeout=cn[3],
                        safe_pct=100*cn[0]/len(c),accident_pct=100*(cn[1]+cn[2])/len(c),
                        stable3=int(stable.sum()) if index>=3 else '',
                        stable3_new=int((stable&(y[m]!=0)).sum()) if index>=3 else '',
                        ever_new=int(((np.stack(ys[:index+1])[:,m]==0).any(0)&(y[m]!=0)).sum()),
                        **change(c,y[m])))
                    if b>=1:
                        refs={'A':a[b],'prev':ys[index-1]}
                        if b==2 and arm.endswith('_fixed'):refs['refreshed']=gety(base/arm[0],b)
                        for label,r in refs.items():moves.append(dict(**meta,reference=label,**change(c,r[m])))
    write(base/'checkpoints.csv',out)
    write(base/'changes.csv',moves)

@torch.no_grad()
def anchors(base,arms,shared,n):
    cache=get(shared/'cache.pt')
    g={int(r['map_id']):r for r in read(shared/'base.csv')}
    mids=cache['ref_mid'].view(-1,8)
    assert (mids==mids[:,0:1]).all()
    groups=labels([g[i] for i in mids[:,0].tolist()])
    rows=[]
    def values(path):
        w=get(path)['head']
        return torch.cat([pi(x,w) for x in cache['ref'].split(512)]).view(-1,8,2).numpy()
    raw=cache['ref_act'].view(-1,8,2).numpy()
    warm=values(shared/'warm.pt')
    for arm in arms:
        prev=raw
        for b in range(n+1):
            folder=base/(arm[0] if b==1 else arm)
            now=values(ckpath(shared,folder,b)) if b else warm
            for tag,m in groups.items():
                if not m.any():continue
                diff=now[m]-raw[m]
                moved=now[m]-prev[m]
                u,s=abs(diff).mean((0,1))
                maps=moved[:,:,1].mean(1)
                rows.append(dict(arm=arm,step=256*(b+1),group=tag,n=int(m.sum()),mean_u=diff[:,:,0].mean(),
                      B_delta=diff[:,:,1].mean(),mae_u=u,mae_s=s,p95_s=np.percentile(abs(diff[:,:,1]),95),
                      p95_u=np.percentile(abs(diff[:,:,0]),95),p99_s=np.percentile(abs(diff[:,:,1]),99),
                      mean_shift=maps.mean(),positive_shift=(maps>0).sum(),negative_shift=(maps<0).sum(),
                      positive_start=(moved[:,0,1]>0).sum(),negative_start=(moved[:,0,1]<0).sum()))
            prev=now
    write(base/'anchors.csv',rows)

if __name__=='__main__':
    torch.set_num_threads(1)
    fast=sys.argv[1]=='quick'
    base=ROOT/('quick' if fast else 'formal')
    arms=list('ABCDEFG')+[k+'_fixed' for k in 'BCEFG'] if fast else list('ABCD')
    shared,n=(P,2) if fast else (C,9)
    tracking(base,arms,shared,n)
    anchors(base,arms,shared,n)
    print('tracking finished',base)
