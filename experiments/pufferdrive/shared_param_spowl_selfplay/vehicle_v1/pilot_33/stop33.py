"""Pilot33 stopped-state accounting, CPU only. No import of a training module."""
from score33 import *
from clock33 import check,FOLLOW
from collections import Counter
import time
src=J/'archive/user_stop_40035'
dest=J/'diagnosis/stopped_40035';dest.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def tab(name):return pd.read_csv(T/(name+'.csv'))
def series(name):
    with (J/f'logs/{name}.jsonl').open() as f:
        for line in f:yield json.loads(line)
v=read(src/'verified.json');c=read(J/'ck/latest.json');k=c['k']
assert k==40035 and c==v['checkpoint'] and v['restored_on_cpu'] and c['sha']==v['sha256_checked'] and (J/'STOP').exists()
assert all(((J/'logs'/n).stat().st_size if (J/'logs'/n).exists() else 0)==s for n,s in c['offsets'].items())
clock=check(J/'logs/committed.csv')
assert clock['steps']==k and clock['aux_entered']==5005
assert clock['next_tick']['batch_cursor']==3 and c['cursor']==3
base=tab('mechanisms');terms=base.mechanism.to_list()
records=[];samples=Counter();updates=Counter();origin={};probes=[];commit=0
for n,z in enumerate(series('steps'),1):
    assert n==z['step'] and z['cursor']==(n-1)%16
    assert all(z[t]==1 for t in ['main3','base_applied','pi_commit','wm_commit','entropy_calls'])
    assert z['aux_entered']==z['aux_due']==int(n%8==1)
    if not z['aux_entered']:continue
    commit+=1
    for term in terms:
        if term+'_raw' not in z:continue
        samples[term]+=1
        if z[term+'_written']>0:
            origin.setdefault(term,n);updates[term]+=1
        if z['probe']:
            t=term[0];null=z[t+'_null_parameter'];d=z[term+'_parameter']
            probes.append(dict(step=n,term=term,null=null,movement=d,dlong=z[term+'_long'],dturn=z[term+'_turn'],
                changed=d>max(1e-10,2*null),impact=d>max(1e-10,2*null) and (z[term+'_long']>0 or z[term+'_turn']>0)))
assert n==k and commit==5005
sh=pd.DataFrame(probes);sh.to_csv(dest/'probe_stop.csv',index=False)
for t in terms:
    r=sh[sh.term==t];b=base[base.mechanism==t].iloc[0]
    assert 0<=updates[t]-b.written<=5
    records.append(dict(term=t,scheduled=commit,nonempty=samples[t],written=updates[t],first_written=origin.get(t),probed=len(r),changed=int(r.changed.sum()),
        impact=int(r.impact.sum()),first_changed=r[r.changed].step.min(),mean_ratio_40k=b.mean_ratio))
m=pd.DataFrame(records);m.to_csv(dest/'effect_stop.csv',index=False)
enroll=list(series('enroll'));follow=list(series('follow'))
assert len({i['m'] for i in enroll})==len(enroll)
assert {(w['m'],w['gap']) for w in follow}=={(w['m'],g) for w in enroll for g in FOLLOW if w['k']+g<=40000}
assert len(follow)==len({(w['m'],w['gap']) for w in follow})
ret={};rows=[]
for w in follow:
    y=w['y'];old=w['old'];new=w['new'];out=all(y[j]==0 for j in new)
    kept=all(y[j]==0 for j in old)
    harm=sum(a in (0,3) and b in (1,2) for a,b in zip(w['base_y'],y))
    assert (out,kept,harm)==(w['target'],w['peers'],w['harm'])
    safe=out and kept and not harm;ret.setdefault(w['m'],{})[w['gap']]=safe
    rows.append(dict(gap=w['gap'],maps=1,tgt=len(new),ok=sum(y[i]==0 for i in new),original=len(old),survive=sum(y[i]==0 for i in old),
         first=w['gain_type'].count('first'),repair=w['gain_type'].count('repair'),
         first_ok=sum(y[i]==0 for i,t in zip(new,w['gain_type']) if t=='first'),repair_ok=sum(y[i]==0 for i,t in zip(new,w['gain_type']) if t=='repair'),
         both=out and kept,clean=safe,incidents=harm))
retained=[i for i,u in ret.items() if len(u)==4]
r4=sum(all(ret[i].values()) for i in retained)
r=pd.DataFrame(rows).groupby('gap').sum().reset_index();r.to_csv(dest/'retest_stop.csv',index=False)
print(clock,'enrolled',len(enroll),'due',len(follow),'all4',r4,len(retained))
print(r.to_string(index=False))
print(m.to_string(index=False))
panel0=np.load(D/'safety_panel.npz');y=panel0['y']
assert y.shape==(4861,40)
cm=pd.crosstab(y[:,-2],y[:,-1]).to_numpy()
print(cm)
transitions=pd.DataFrame(dict(map_id=panel0['ids'][:,0],scenario_id=panel0['scenarios'],track_id=panel0['ids'][:,1],sdc=panel0['ids'][:,2],
        y31000=y[:,30],y39000=y[:,38],y40000=y[:,39],ok_count_last10=(y[:,-10:]==0).sum(1)))
transitions.to_csv(dest/'car_changes.csv',index=False)
a=tab('performance');p=tab('paired');best=a.loc[a.success.idxmax()]
assert (best.k,best.success)==(31000,4282)
t=tab('holdout_summary');h=t[t.window=='all']
print('last10',a.rate.tail(10).mean(),int((y[:,-10:]==0).any(1).sum()),int((y[:,-10:]==0).all(1).sum()))
print('median steering difference',tab('shadow').groupby('term')['steer'].median().to_dict())
print('lost_to_timeout',cm[0,3]/cm[0,1:].sum())
print(tab('response_retests').groupby('gap')[['passed','comparable','changed','normal_ok','harm']].sum())

g=tab('packets')
print('stats',g[['new_axis0','new_axis1','unseen_blocks','new','old','seg','pairs','resp','critical']].sum().to_dict(),g.iloc[-1][['pending','unseen_blocks','held','strong','feedback_store']].to_dict())
print('f4',[(t,sum(ret[i][t] for i in retained)) for t in FOLLOW])
print('all40',len(list(series('packets'))),sum(t['winners'] for t in series('packets')),sum(t['gained'] for t in series('packets')))
q=tab('response_retests')
print('response retests',len(q),int(q.comparable.sum()),int(q.changed.sum()),int(q.normal_ok.sum()))
print('ref med',sh.groupby('term').dturn.median().to_dict())
print('win',a[(a.k>30000)].success.mean(),(a[(a.k>30000)].collision+a[(a.k>30000)].offroad).mean())
