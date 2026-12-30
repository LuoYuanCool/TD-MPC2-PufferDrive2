"""Committed evidence only. Verify per-event and per-packet traces independently of the learner."""
from score33 import *
from collections import defaultdict
from clock33 import tick,FOLLOW
import math
names='A_new A_seg A_old A_resp E_new E_old E_resp F_full F_level F_scene'.split()
def audit():
    ck=json.loads((J/'ck/latest.json').read_bytes());end=ck['k'];stop=1000*(end//1000)
    if not stop:return
    def read(n):
        p=n+'.jsonl'
        if not ck['offsets'].get(p,0):return
        with (J/'logs'/p).open('rb') as f:
            while f.tell()<ck['offsets'][p]:
                yield json.loads(f.readline())
    packets={d['k']:d for d in read('packets') if d['k']<stop}
    assert set(packets)==set(range(0,stop,1000))
    periods={d['k']-1000:d for d in read('summary')}
    enroll=list(v for v in read('enroll') if v['k']<stop)
    follows=list(v for v in read('follow') if v['check']<=stop)
    flag=D/'follow350.json'
    if flag.is_file() and stop==350000:follows+=json.loads(flag.read_text())['follow']
    prior=defaultdict(list);qual=[];treat=[];ev=[];summary=[];prefix=[];charts=[];test=[]
    pool={int(row['map_id']) for row in table(J/'proof/pool.csv')}
    assert len(pool)==5428
    stats={key:Counter() for key in names}
    by_step=iter(read('steps'));selected=iter(read('samples'))
    sr=0;prev=0;first={};flagged=[]
    for b,p in packets.items():
        s=periods[b]
        q=J/f'packet/{b}.audit';assert sha256(q.read_bytes()).hexdigest()==p['audit']
        a=json.loads(q.read_bytes());ids=a['ids']
        assert sum(p['ledger'].values())==len(ids)==600 and set(r['m'] for r in ids)<=pool
        base={r['m']:r for r in ids if r['kind']=='base'}
        assert len(base)==96
        reserved={i for t in a['tests'] if t['reserved'] for i in t['idx'][1:]}
        for w in a['labels']:
            r=ids[w['winner']];m=r['m'];by=base[m]['y'];y=r['y']
            assert w['winner'] not in reserved and set(w['teach'])<=set(r['changed'])
            assert all(y[i]==0 for i in w['teach']) and all((u!=0 or v==0) and (u not in (0,3) or v not in (1,2)) for u,v in zip(by,y))
            assert w['new'] and set(w['new'])=={i for i,(u,v) in enumerate(zip(by,y)) if u!=0 and v==0}
        for t in a['tests']:
            if t['necessary']:assert t['valid'] and t['changed'] and t['y'][0:2]==[0,0] and t['y'][2]!=0
            test.append({v:t[v] for v in ('k','m','track','axis','sign','t','valid','changed','reserved','necessary','rms','prefix')})
        assert p['critical']==sum(t['necessary'] and not t['reserved'] and t['rms']>=.02 for t in a['tests'])
        pair_ids={tuple(t['ids']) for t in a['pairs'] if not t['reserved']}
        seen=Counter();slots=Counter();delta=Counter()
        for step in range(b+1,b+1001):
            u=next(by_step);due=(step-1)%8==0
            assert u['step']==step and u['packet_start']==b and u['cursor']==(step-1)%16
            assert all(u[v]==1 for v in ('main3','entropy_calls','base_applied','wm_commit','pi_commit'))
            assert u['aux_entered']==u['aux_due']==int(due)
            assert all(math.isfinite(x) for x in u.values() if isinstance(x,float))
            if not due:continue
            ix=next(selected);assert ix['step']==step and ix['k']==b and ix['packet']==p['sha']
            assert all(tuple(t['ids']) in pair_ids and not set(t['ids'])&reserved for t in ix['pairs'])
            assert all(not t['reserved'] and t['necessary'] and t['rms']>=.02 for t in ix['resp'])
            for part in ('new','old','seg','resp','pairs'):
                slots[part]+=len(ix[part]);assert len(ix[part])==u[part+'_n']
            for key,cap in [('E',.03),('F',.10),('new',.10),('old',.05)]:assert u.get(key+'_combined',0)<=cap+2e-5
            for tag in names:
                z=stats[tag]
                if tag+'_raw' in u:
                    for field in ['nonempty','raw','effective','written','clipped']:
                        if field=='nonempty' or u[tag+'_'+field]>0:
                            seen[tag+'_'+field]+=1;z[field]+=1
                            first.setdefault((tag,field),step)
                    z['ratio_sum']+=u[tag+'_ratio']
                    z['negative']+=int(u[tag+'_effective']>0 and u[tag+'_cos']<0)
                    if u['probe']:
                        null=u[tag[0]+'_null_parameter']
                        movement=u[tag+'_parameter']
                        changed=movement>max(1e-10,2*null)
                        if changed:first.setdefault((tag,'parameter'),step)
                        z['probes']+=1;z['changed']+=int(changed)
                        z['action']+=int(changed and (u[tag+'_long']>0 or u[tag+'_turn']>0))
                        ev.append(dict(step=step,term=tag,null=null,parameter=movement,
                           accel=u[tag+'_long'],steer=u[tag+'_turn'],latent=u.get(tag+'_latent'),raw=u[tag+'_raw'],added=u[tag+'_written'],effective=u[tag+'_effective'],ratio=u[tag+'_ratio']))
                if tag in u['why']:
                    why=u['why'][tag]
                    if tag.endswith('_resp') and why=='zero_derivative' and u[tag+'_loss']==0 and u[tag[0]+'_resp_used']==1:
                        why='idle_zero_loss'
                    z[why]+=1
            sr+=1;prev=step
        assert s['aux_entered']==125 and s['probe']==1
        for tag in names:
            for x in ['nonempty','raw','written','clipped','effective']:
                name=tag+'_'+x
                assert seen[name]==s.get(name+('' if x=='nonempty' else '_steps'),0)
        coverage={t+'_'+field:x for t,details in s['coverage'].items() for field,x in details.items()}
        charts.append(dict(k=b+1000,base_ok=p['base_ok'],cars=p['cars'],winners=p['winners'],gained=p['gained'],roots=p['roots'],
             reserved=p['reserved'],necessary=p['necessary'],critical=p['critical'],held=s['held'],strong=s['strong'],pending=s['pending'],
             unseen_blocks=s['unseen_blocks'],feedback_store=s['feedback_store'],new_axis0=s['new_axis0'],new_axis1=s['new_axis1'],
             enter=s['aux_entered'],joint=s['joint'],h1=s['h1'],h3=s['h3'],probe=s['probe'],**slots,**coverage,**seen,**s['turnover'],
             **{'sim_'+i:t for i,t in p['ledger'].items()}))
    assert sr==stop//8 and prev==stop-7
    out=[]
    for name,z in stats.items():
        out.append(dict(mechanism=name,scheduled=sr,**{t:z[t] for t in ('nonempty','raw','effective','written','clipped','probes','changed','action','negative','in_band','idle_zero_loss','no_verified_direction','zero_derivative','zero_budget','below_precision')},
             mean_ratio=z['ratio_sum']/max(z['nonempty'],1),**{'first_'+t:first.get((name,t)) for t in ('nonempty','raw','effective','written','parameter')}))
    save('mechanisms',out);save('shadow',ev);save('packets',charts);save('withdraw',test)
    # Outcomes tie if both are successes, or if neither is a safe arrival.
    for u in read('holdout'):
        if u['k']>stop:continue
        dy=int(u['y'][1]==0)-int(u['y'][0]==0)
        dp=u['score'][1]-u['score'][0]
        ae=np.abs(np.subtract(u['pred'],u['actual']))
        sc=np.abs(np.subtract(u['scene'],u['implicit']))
        qual.append(dict(k=u['k'],h=u['h'],m=u['m'],track=u['track'],axis=u['axis'],dy=dy,dp=dp,
             accel=ae[0],turn=ae[1],absolute_long=u['absolute'][0],scene_long=sc[0],scene_turn=sc[1],
             flip=int(dy!=0),hit=int(dp*dy>0),tie=int(dy!=0 and dp==0)))
    if qual:
        hold=save('holdout',qual)
        group=[]
        for tick,win in [('all',hold)]+[(int(n),g) for n,g in hold.groupby((hold.k-1)//10000*10000+10000)]:
            for h,g in win.groupby('h'):
                n=g.flip.sum();ties=g.tie.sum()
                group.append(dict(window=tick,h=h,n=len(g),maps=g.m.nunique(),flips=n,hit=g.hit.sum(),ties=ties,
                    accuracy=g.hit.sum()/(n-ties) if n>ties else None,**g[['accel','turn','absolute_long','scene_long','scene_turn']].mean().to_dict()))
        save('holdout_summary',group)
    # Packet b retests are durable at the end of its 1,000 commits. Never impute a missing future check.
    plan={(w['k'],w['m'],gap) for w in enroll for gap in FOLLOW}
    eligible={x for x in plan if x[0]+x[2]<stop or flag.is_file() and x[0]+x[2]==350000}
    have={(w['k'],w['m'],w['gap']) for w in follows}
    assert eligible==have and len(have)==len(follows)
    for w in follows:
        group=w['gap'];targets=w['new'];y=w['y'];old=w['old']
        assert w['restored']==sum(y[i]==0 for i in targets)
        good=all(y[i]==0 for i in targets);kept=all(y[i]==0 for i in old)
        assert w['target']==good and w['peers']==kept
        treat.append(dict(packet=w['k'],m=w['m'],gap=group,targets=len(targets),successful=w['restored'],prior=len(old),
             prior_ok=sum(y[i]==0 for i in old),total=int(good),peers=int(kept),joint=int(good and kept),clean=int(good and kept and w['harm']==0),
             extra_incidents=w['harm'],both_teach=int(len(w['teach'])>1),both_ok=int(len(w['teach'])>1 and good and kept and w['harm']==0),
             first=w['gain_type'].count('first'),repair=w['gain_type'].count('repair'),
             first_ok=sum(y[i]==0 for i,t in zip(targets,w['gain_type']) if t=='first'),
             repair_ok=sum(y[i]==0 for i,t in zip(targets,w['gain_type']) if t=='repair')))
    if treat:
        df=save('trajectory_retests',treat)
        ag=df.drop(columns=['packet']).groupby('gap').agg({c:'sum' if c!='m' else 'nunique' for c in list(df)[1:] if c!='gap'}).reset_index()
        save('transfer',ag)
        if len(ag)==4:
            w=df.pivot(index='m',columns='gap',values='clean').dropna()
            if len(w):save('joint_retention',w.reset_index())
    rechecks=[]
    for p in sorted(D.glob('check_*.json')):
        if int(p.stem.split('_')[1])<=stop:
            for t in json.loads(p.read_text())['response']:
                rechecks.append(dict(k=t['k'],m=t['m'],i=t['track'],gap=t['gap'],axis=t['axis'],sign=t['sign'],
                  passed=t['autonomous'],comparable=t['comparable'],changed=t.get('changed_now'),normal=t.get('normal'),
                  normal_ok=t.get('normal')==0 if t.get('changed_now') else None,withdraw=t.get('off'),harm=t.get('harm')))
    if rechecks:save('response_retests',rechecks)
    d=dict(run=ck['run'],k=stop,aux=sr,last=prev,packets=len(packets),enroll=len(enroll),follow=len(have),pending=len(plan-have))
    print(d);(D/'audit.json').write_text(json.dumps(d))
if __name__=='__main__':audit()
