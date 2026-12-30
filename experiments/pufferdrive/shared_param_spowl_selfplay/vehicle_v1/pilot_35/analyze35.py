"""Detached observation of completed clocks, behavior retention and controls."""
from score35 import *
from audit35 import tally,items
from clock35 import RUNTIME,SOURCES
import time
from collections import Counter
def verification(stop):
    samples=items('samples')
    steps=items('steps')
    summaries=items('summary')
    epochs=[];multiple=[];proof=[]
    for origin in range(0,stop,1000):
        uses={z:Counter() for z in ('wm','new','response','old')};per_map=Counter()
        data=Counter();amount=Counter();ages=Counter()
        for s in range(origin+1,origin+1001):
            x=next(samples);r=next(steps);assert x['step']==s==r['step']
            assert r['packet_start']==origin and r['cursor']==(s-1)%16 and r['main3']==1
            assert r['batch']==256 and abs(r['lr']-(.0003 if s<=330000 else .0001))<1e-10
            assert all(r[k]==1 for k in RUNTIME)
            assert r['check_error']<=.000002 and r['check_score']<=1.00001
            used=set()
            for f in uses:
                actions=set(tuple(z) for z in x[f])
                maps=set(k[2] for k in actions)
                uses[f].update(actions);used.update(maps)
                assert len(maps)<=8 if f!='wm' else True
                assert len(maps)==r[f+'_maps'] if f!='wm' else len(actions)==r['F_rows']
                for u in actions:
                    year=(origin-(u[0] if f=='wm' else u[1]))//1000
                    assert year>=0
                    if f=='old': assert year>0
                    ages[f+('_0' if not year else '_1' if year<10 else '_10' if year<50 else '_50')]+=1
            assert set(x['guard']).isdisjoint(used) and len(set(x['guard']))==r['guard_n']
            for age in x['age']:ages['guard_'+str(age)]+=1
            per_map.update(used)
            for term in SOURCES:
                g=term[0];hit=r.get(term+'_clipped',0)>0
                data[term+'_grad']+=int(r.get(term+'_grad',0)>0)
                data[term+'_merged']+=int(r.get(term+'_add',0)>0)
                data[term+'_postclip']+=int(hit)
                data[term+'_moving']+=int(hit and r[g+'_move']>0)
                data[term+'_action_with_move']+=int(hit and r[g+'_move']>0 and r['act_change']>0)
                data[term+'_sum_fraction']+=r.get(term+'_add',0)/max(1e-30,r[g+'_base'])
            for g in ('E','H','F'):
                data[g+'_moved']+=int(r[g+'_move']>0)
                data[g+'_move_sum']+=r[g+'_move']
                data[g+'_proposal_sum']+=r[g+'_proposal']
            data['H3_nonzero']+=int(r['H_base']>0)
            data['H3_applied']+=int(r['H_base']>0 and r['H_move']>0)
            for name in ('alpha_E','alpha_H','full_score','selected_score','check_score','check_error','act_change','diff_change','world_loss','actor_loss','sat_long','sat_turn','entropy'):
                data[name+'_avg']+=r[name]/1000
                data[name+'_max']=max(r[name],data.get(name+'_max',-1e20))
        v=next(summaries);k=origin+1000
        assert v['k']==k
        independent=v['independent']
        for f,c in uses.items():
            assert len(c)==independent[f]['distinct']
            assert sum(c.values())==independent[f]['count']
            assert max(c.values(),default=0)==independent[f]['maximum']<=8
        assert max(per_map.values(),default=0)==independent['max_map']<=128
        epochs.append(dict(k=k,**data,**ages))
    if epochs:save('independent',epochs)
    print('integrity',stop,'steps')
def experiments():
    extra=[];mixed=[]
    for path in sorted((J/'diagnosis').glob('impulse_*.csv')):
        d=pd.read_csv(path);k=int(d.k.iloc[0]);base=d[d['mode']=='base'].set_index(ID[::2])
        for t,g in d.groupby('mode'):
            z=g.set_index(ID[::2]).loc[base.index]
            extra.append(dict(k=k,mode=t,n_cases=len(z),baseline_reproduced=(base.y==base.reference).sum(),
                    changed_inputs=(z['shift'].abs()>1e-8).sum(),mean_shift=z['shift'].mean(),
                    **arr(z.y),**delta(base.y,z.y),scene_net=int(z.success.sum()-base.success.sum()),
                    scene_incidents=int(z.accidents.sum()-base.accidents.sum())))
    for path in sorted((J/'diagnosis').glob('cross_*.csv')):
        d=pd.read_csv(path);k=int(d.k.iloc[0]);p=d.pivot(index=ID[::2],columns='mode',values='y')
        baseline=(p.oo==0)&(p.nn!=0)
        ref=d[d['mode']=='nn'].set_index(ID[::2]).loc[p.index]
        a=(p.on==0);b=(p.no==0)
        mixed.append(dict(k=k,n=len(p),exact_final=int((p.nn==ref.reference).sum()),flip_reproduced=baseline.sum(),
          old_ego_sufficient=(baseline&a&~b).sum(),old_peers_sufficient=(baseline&b&~a).sum(),
          either=(baseline&a&b).sum(),need_both=(baseline&~a&~b).sum()))
    for name,x in [('perturbation',extra),('traffic_cross',mixed)]:
        if x:save(name,sorted(x,key=lambda r:r['k']))
def main():
    summarize();tally();experiments()
    ck=json.loads((J/'ck/latest.json').read_text())
    k=(ck['k']//1000)*1000
    if k>=1000 and '--verify' in sys.argv:verification(k)
if __name__=='__main__':main()
