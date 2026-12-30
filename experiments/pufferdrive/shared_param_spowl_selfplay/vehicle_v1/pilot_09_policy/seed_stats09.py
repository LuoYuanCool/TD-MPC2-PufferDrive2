"""Validate the three matched D/E training runs. Never triple the independent scenario count."""
from core09 import *
from score09 import read_rows
seeds=[909,910,911]
paths={s:ROOT if s==909 else ROOT.parent/f'pilot_09_policy_s{s}' for s in seeds}
out=ROOT/'export'
def run():
    parent_id=digest(PARENT);w=parent()
    def audit(root,arm,seed):
        cp=root/arm/'actor.pt';policy=root/arm/'policy.pt'
        ck=get(cp);state=get(policy)
        assert ck['parent_id']==parent_id==state['parent_id'] and ck['step']==1024
        assert ck['config']==dict(load(ROOT/'config.json'),seed=seed) and ck['arm']==arm
        assert all((torch.equal(t,ck['head'][k] if k.startswith('_pi.') else w[k])
                  if torch.is_tensor(t) else t==w[k]) for k,t in state['model'].items())
        assert set(state['model'])==set(w)
        for split in ['dev','test']:
            assert load(root/arm/f'{split}.json')['checkpoint']==digest(cp)
        assert [load(root/arm/f'stage{i}.json')['priority_draws'] for i in range(3)]==[16 if arm=='E' else 0]*3
        return dict(actor=str(cp),actor_sha256=digest(cp),policy=str(policy),policy_sha256=digest(policy))
    artifacts={f'{a}{s}':audit(paths[s],a,s) for s in seeds for a in 'DE'}
    dump(out/'seed_checkpoints.json',artifacts)
    rows=[];avgs=[]
    for split,n in [('test',736),('dev',768)]:
        def getdata(root,arm):
            with open(root/arm/f'{split}.csv') as f:return read_rows(f,n)
        a=getdata(ROOT,'A');keys=sorted(a)
        base=np.array([a[k][2] for k in keys])
        strata=np.array([a[k][1] for k in keys])
        data=dict(A=base)
        for s in seeds:
            root=paths[s]
            assert getdata(root,'A')==a
            for g in 'DE':
                res=getdata(root,g)
                assert res.keys()==a.keys() and all(res[k][:2]==a[k][:2] for k in keys)
                y=data[f'{g}{s}']=np.array([res[k][2] for k in keys])
                report=load(root/f'scores_{split}.json')['runs'][g]
                gain=int(sum((base!=0)&(y==0)));loss=int(sum((base==0)&(y!=0)))
                assert (gain,loss)==(report['vs']['A']['gained'],report['vs']['A']['lost'])
                safe,c,o,t=classifier(y)
                assert (safe,c,o,t)==tuple(report[k] for k in ('safe','collision','offroad','timeout'))
                rows.append(dict(split=split,seed=s,arm=g,safe=safe,safe_pct=round(100*safe/n,3),incident=c+o,collision=c,
                   offroad=o,timeout=t,rescued=gain,lost=loss,net_vs_A=gain-loss,net_vs_D=safe-int((data[f'D{s}']==0).sum())))
        table(out/f'{split}_seeds.csv',[dict(scenario_id=k[0],track_id=k[1],map_id=a[k][0],cohort=a[k][1],
                 **{g:int(y[i]) for g,y in data.items()}) for i,k in enumerate(keys)])
        def wins(g):
            if g=='A':return 3*(base==0).astype(int)
            return np.sum([data[f'{g}{s}']==0 for s in seeds],axis=0)
        for g,r in [('D','A'),('E','A'),('E','D')]:
            diff=wins(g)-wins(r)
            boot=np.zeros(10000)
            rng=np.random.default_rng(20261219)
            for st in np.unique(strata):
                d=diff[strata==st]
                probs=np.bincount(3+d,minlength=7)/len(d)
                boot+=rng.multinomial(len(d),probs,size=len(boot))@np.arange(-3,4)
            lo,hi=np.quantile(100*boot/(3*n),[.025,.975])
            avgs.append(dict(split=split,arm=g,ref=r,mean_safe=round(float(sum(wins(g))/3),3),
                 mean_pct=round(float(100*np.mean(wins(g))/3),3),mean_gain=round(float(diff.sum()/3),3),
                 paired_delta_pp=round(100*float(diff.mean())/3,3),
                 scene_ci95_low_pp=round(float(lo),3),scene_ci95_high_pp=round(float(hi),3)))
        print(split,'shared rescues',int(((base!=0)&(wins('E')==3)).sum()),'shared losses',int(((base==0)&(wins('E')==0)).sum()))
    table(out/'seeds.csv',rows);table(out/'seed_means.csv',avgs)
    for t in rows:print(*list(t.values()))
    for t in avgs:print(*list(t.values()))
    print('PASS')
if __name__=='__main__':run()
