"""Stage-locked summaries. All confidence intervals resample scenarios, never actions."""
from analysis20 import *
from audit20 import cycle,summary
from collections import Counter
import csv
def get(p):return json.loads(p.read_text())
def save(name,rows):write(tables/(name+'.csv'),rows)
def trajectory(y):
    s=y==0
    n=np.stack([s[:,i-3:i].all(1) for i in range(3,y.shape[1])],1)
    return dict(passes=s.sum(1),all_pass=s.all(1).astype(int),never=(~s.any(1)).astype(int),
      lost=(s[:,:-1]&~s[:,1:]).sum(1),gain=(~s[:,:-1]&s[:,1:]).sum(1),lost_acc=(s[:,:-1]&accident(y[:,1:])).sum(1),
      new_stable=(~s[:,:-3]&s[:,1:-2]&s[:,2:-1]&s[:,3:]).sum(1),trials=n.sum(1),errors=(n&~s[:,3:]).sum(1),acc=accident(y).sum(1))
def development():
    ids=list(map(key,read(root/'eval/rosters/dev.csv')))
    steps=get(root/'design.json')['steps'];out=[];late=[];pairing=[];vectors=[];compare=[];detail=[]
    spans={}
    for a in ['H','D','C0','C1']:
        home=historical if a in ('C0','C1') else root
        nodes=steps if a in ['H','C0','C1']+full else steps[:5]
        if a in ('C0','C1'):nodes=steps[-11:]
        y=np.stack([extract(home/'dev'/a/f'{k}.csv',ids) for k in nodes],1)
        out+=series(a,nodes,y)
        spans[a]=dict(zip(nodes,y.T))
        for m,v in zip(ids,y):
            for k,r in zip(nodes,v):detail.append(dict(arm=a,map_id=m[0],scenario_id=m[1],track_id=m[2],k=k,y=r))
        if len(nodes)<11:continue
        tail=y[:,-11:]
        rows=series(a,nodes[-11:],tail);late+=rows
        d=trajectory(tail)
        if a=='H':assert (d['all_pass'].sum(),d['lost'].sum(),d['errors'].sum(),d['trials'].sum())==(421,555,202,4221)
        z={k:int(v.sum()) for k,v in d.items()}
        vectors.append(dict(arm=a,**z,recovery=z['gain']-sum(r['first'] for r in rows[1:]),
              loss_rate=z['errors']/z['trials'],average=z['passes']/11))
        for b in (['H','C'] if a=='D' and 'C' in full else ['H']):
            if b==a:continue
            ref=trajectory(np.stack([spans[b][k] for k in nodes[-11:]],1))
            cols=list(d)
            v=np.column_stack([d[k].astype(int)-ref[k] for k in cols]+[x[f] for x in [d,ref] for f in ['errors','trials']])
            rng=np.random.default_rng(20261223)
            sims=np.concatenate([v[rng.integers(len(v),size=(100,len(v)))].sum(1) for _ in range(100)])
            for j,f in enumerate(cols+['loss_rate']):
                if f=='loss_rate':
                    diff=d['errors'].sum()/d['trials'].sum()-ref['errors'].sum()/ref['trials'].sum()
                    boot=sims[:,-4]/sims[:,-3]-sims[:,-2]/sims[:,-1]
                else:diff=v[:,j].sum();boot=sims[:,j]
                l,h=np.percentile(boot,[2.5,97.5])
                compare.append(dict(arm=a,ref=b,metric=f,diff=diff,low=l,high=h))
    for a,b in [('D','H'),('C','H'),('D','C'),('C','B'),('B','A'),('A','H')]:
        if a not in spans or b not in spans:continue
        pairing+=bounds([pair(a,y,b,spans[b][k],str(k),'womd') for k,y in spans[a].items() if k in spans[b]])
    save('curve',out);save('late_curve',late);save('late',vectors);save('late_ci',compare);save('dev_pairs',pairing);save('dev_maps',detail)
    corr=[]
    for a in full:
        y=[extract(root/a/('formal/base' if j<1 else 'formal/A')/f'dev{j}.csv',ids) for j in range(-1,10)]
        corr+=bounds([pair(str(j*256),q,'ema',y[0],'dev',a) for j,q in enumerate(y)])
    save('correction',corr)

def audit():
    t=[];summ=[];progress=[];cost=[]
    for arm in ['D']:
        end=350000 if arm in full else 50000
        total=[];regular=0;last=None
        for k in range(0,end,1000):
            record=get(root/arm/'data'/f'{k}.json')
            info=get((root/record['packet']).with_suffix('.json'))
            rows=record['rows']
            v=cycle(k,rows,info,arm)
            total.append(v)
            assert v==record['audit']
            gaps=np.diff(([last] if last else [])+v['steps'])
            if len(gaps):assert max(gaps)<=128
            last=v['last']
            off=info.get('assisted',[])
            regular+=v['runs']-v['extra']
            tab=dict(arm=arm,**{f:v[f] for f in ['k','slots','first','last','ordinary','windows','womd','checks','keep_enc','keep_pi','actor','graph','verified','runs','extra','sim_steps','seconds']},
               updates=len(v['steps']),gap=max(gaps,default=0),ratio=np.median(v['ratio']) if v['ratio'] else '',impact=np.median(v['impact']) if v['impact'] else '',
               rescue=len(v['maps']['rescue']),breaks=len(v['maps']['break']),distinct=len(set(v['maps']['rescue']+v['maps']['break'])),
               max_reuse=max(v['reuse'].values(),default=0),supply_rescue=info['rescue'],million=1e6*info['rescue']/v['sim_steps'],
               mean_assist=np.mean([p['j'] for p in info['pairs']]),assist_n=len(off),less_success=sum(r['y']==0 for r in off),
               zero_success=sum(r['autonomous']==0 for r in off),reopened=info.get('reopen',0),regressed=info.get('regressed',0),
               old_verified=sum(p['source']=='old' for p in info['pairs']),mem=info['memory'],filtered=record['count'].get('filtered_plan',0),
               clip_hits=sum(r['clip']<1 for r in rows),age=max(r.get('max_age',0) for r in rows))
            t.append(tab)
            if len(total)%10==0:summ.append(dict(arm=arm,**summary(total[-10:])))
        assert regular<=211024
        for edge in [50000,100000,300000,310000,330000,350000]:
            p=root/f'logs/{arm}_{edge}.json'
            if not p.exists():continue
            g=get(p)
            cost.append(dict(arm=arm,k=edge,wall=g['wall'],io=g['io'],train=g['train'],runs=g['count']['runs'],extra=g['count']['extra'],steps=g['count']['sim_steps']))
        stagepaths=list((root/arm).glob('pilot_*/*/logs/training.jsonl'))
        for path in stagepaths:
            for line in path.open():
                r=json.loads(line)
                progress.append(dict(arm=arm,stage=path.parent.parent.name,k=r.get('gradient_updates',r.get('step')),time=r.get('timestamp'),train=r.get('train_seconds'),wall=r.get('wall_seconds')))
    save('cycles',t)
    with (tables/'blocks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in summ))))
        w.writeheader();w.writerows(summ)
    save('cost',cost);save('progress',progress)

def estimation():
    table=[];prefs=[];clusters={}
    for a in ['H','D']:
        for p in (root/'diag'/a).glob('*.csv'):
            fields=p.stem.split('_');k=int(fields[0]);rows=read(p)
            if fields[-1]=='objective':continue
            if fields[-1]=='fixed':
                for m in ['real','record','free']:
                    col=lambda key:np.array([float(r[key]) if r[key] else np.nan for r in rows]).reshape(-1,3)
                    y=col('y');T=col('T');G=col('G');v=col(m+'_V');pr=col(m+'_P')
                    valid=T>3
                    test=valid[:,0:1]&valid[:,1:];ok=y==0;inc=lambda x:x[:,1:]-x[:,:1]
                    diff=inc(v)-inc(G);actual=ok[valid].astype(float)
                    table.append(dict(arm=a,k=k,cohort='fixed',m=m,n=len(actual),p=pr[valid].sum(),truth=actual.sum(),
                        brier=np.mean((pr[valid]-actual)**2),bias=np.mean(pr[valid]-actual),diff_n=int(test.sum()),diff_mse=np.mean(diff[test]**2)))
                for name in ('real_P','real_V','record_P','record_V','free_P','free_V','record_J','free_J','free_safe'):
                    v=col(name);d=inc(v)
                    for side,mask in [('rescue',~ok[:,0:1]&ok[:,1:]),('break',ok[:,0:1]&~ok[:,1:])]:
                        valid=mask&np.isfinite(d)
                        desired=d if side=='rescue' else -d
                        prefs.append(dict(arm=a,k=k,cohort='fixed',m=name,side=side,maps=int(valid.any(1).sum()),n=int(valid.sum()),
                            correct=int((desired[valid]>0).sum()),wrong=int((desired[valid]<0).sum()),tie=int((desired[valid]==0).sum())))
                continue
            tag='_'.join(fields[1:3])
            conditional=fields[-1]=='conditional'
            names=['J'] if conditional else ['real_P','real_V','record_P','record_V','free_P','free_V','dist','J']
            for m in names:
                subset=[r for r in rows if r[m+'_good']!='']
                name='sampled_J' if conditional else m
                good=np.array([float(r[m+'_good']) for r in subset])
                bad=np.array([float(r[m+'_bad']) for r in subset])
                if m.endswith('_P'):
                    v=m[:-1]+'V'
                    gap=np.array([float(r[v+'_good'])-float(r[v+'_bad'])-float(r['G']) for r in subset])
                    table.append(dict(arm=a,k=k,cohort=tag,m=m,n=2*len(good),p=(good+bad).sum(),truth=len(good),
                       brier=np.mean(((good-1)**2+bad**2)/2),bias=np.mean((good+bad-1)/2),diff_n=len(gap),diff_mse=np.mean(gap**2)))
                for side in ['rescue','break']:
                    keep=np.array([r['side']==side for r in subset])
                    d=(good-bad)[keep]*(-1 if m=='dist' else 1)
                    prefs.append(dict(arm=a,k=k,cohort=tag,m=name,side=side,maps=len(d),n=len(d),
                       correct=int((d>0).sum()),wrong=int((d<0).sum()),tie=int((d==0).sum())))
                    clusters[a,k,tag,name,side]=([r['sid'] for r in subset if r['side']==side],(d>0).astype(float))
    paired=[]
    for (a,k,tag,m,s),(ids,x) in clusters.items():
        if a=='H':continue
        for b in (['H','C'] if a=='D' else ['H']):
            if (b,k,tag,m,s) not in clusters:continue
            idx,y=clusters[b,k,tag,m,s];assert idx==ids
            if not len(x):continue
            low,high=ci((x-y)[:,None]).ravel()
            paired.append(dict(arm=a,ref=b,k=k,cohort=tag,m=m,side=s,maps=len(x),delta=int((x-y).sum()),low=low,high=high))
    save('estimation',table);save('recognition',prefs);save('recognition_ci',paired)
if __name__=='__main__':
    development();audit();estimation()
    print('STATISTICS_OK')
