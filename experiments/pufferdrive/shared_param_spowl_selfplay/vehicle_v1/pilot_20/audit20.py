"""Recompute admission from one committed branch. No dependency on learner state."""
from pathlib import Path
import json,sys,statistics,math
from collections import Counter
root=Path(__file__).resolve().parent

def require(ok,msg):
    if not ok:raise ValueError(msg)
def positive(x):return math.isfinite(x) and x>0
def accepted(r,bank):
    step=r['step'];k=(step-1)//1000*1000
    require((step-1)%1000 in range(0,1000,64) and r['k']==k,'wrong version/slot')
    require(r['adam']==step and r['pi_adam']==step and r['merge']==step,'optimizer skipped')
    require(all(positive(r[f]) for f in ('raw_rank','applied','base','ema','total','adam_move','impact','ratio')),'zero or nonfinite')
    require(math.isfinite(r['noise']) and 0<=r['noise']<=1e-6 and r['impact']>max(1e-9,5*r['noise']),'no measurable independent effect')
    require(math.isclose(r['ratio'],r['applied']/r['ema'],rel_tol=1e-5) and r['ratio']<=.30001,'gradient scale')
    require(1<=len(r['ids'])<=2 and len(r['ids'])==len(set(r['ids'])),'duplicate supervision')
    directions={}
    for sid in r['ids']:
        p=bank[sid];side=p['side']
        require(p['id']==sid and p['verified'] and p['k']==k and p['sha']==r['sha'] and p['d']>=1e-6,'unverified/expired')
        require(len(set(p['ends']))==2 and 0<=p['t']<min(p['win'],p['fail'])<=90 and p['y'] in (1,2,3) and
                p['R1']==p['win']-p['t']-1 and p['negative']==89+p['y'],'false terminal pair')
        require(side in ('rescue','break') and (p['auto']==0)==(side=='break') and side not in directions,'false direction')
        require(positive(r['g_'+side]),'no directional gradient')
        directions[side]=p['m']
    return directions

def applied(r,channel):
    if r.get(channel+'_zero') in ('matched','tanh_saturation','fp32_no_displacement'):
        return r[channel+'_effect']==0
    return positive(r[channel+'_applied']) and positive(r[channel+'_effect'])
def cycle(k,rows,info,mode):
    require(info['k']==k and info['runs']-info['extra']<=(600 if k else 1624),'budget')
    pairs=info['pairs'];bank={p['id']:p for p in pairs}
    require(4<=len(set(p['m'] for p in pairs))==len(bank)==len(pairs) and max(Counter(p['side'] for p in pairs).values())<=4,'supply')
    require(all(k<r['step']<=k+1000 for r in rows) and all(a['step']<b['step'] for a,b in zip(rows,rows[1:])),'duplicate or out of order')
    rank=[r for r in rows if 'ids' in r]
    use=Counter();maps={'rescue':[],'break':[]};rat=[];disp=[];last=set()
    for r in rank:
        require(not last.intersection(r['ids']),'consecutive reuse')
        last=set(r['ids']);use.update(last)
        for side,m in accepted(r,bank).items():maps[side].append(m)
        rat.append(r['ratio']);disp.append(r['impact'])
        if mode in ('C','D') and 'g_rescue' in r:
            require(applied(r,'rescue'),'rescue disconnected')
    steps=[r['step'] for r in rank]
    if mode in ('C','D') and maps['rescue']:
        require(any(r.get('rescue_effect',0)>0 for r in rank),'cycle without rescue displacement')
    if mode!='A':
        require(len(steps)>=12 and (k or steps[0]==1) and steps[-1]>=k+872 and max(use.values())<=4,'rank count, first or reuse')
        require(len(set(maps['rescue']+maps['break']))>=3,'map coverage')
        require(all(b-a<=128 for a,b in zip(steps,steps[1:])),'rank gap')
        require(bool(maps['rescue']) and bool(maps['break']),'direction outage')
    ce=[r for r in rows if 'ce_g' in r]
    require(ce and (k or ce[0]['step']==1) and all(positive(r['ce_g']) and r['merge']==r['step'] and r['max_age']<=2000 and r['min_age']>=0 and r['planned']==0 for r in ce),'ordinary supervision')
    require(sum(r['womd'] for r in ce)==info['ce_branches'],'branch consumption')
    checks=[r for r in rows if r.get('keep_n')]
    if mode=='D' and info['memory']:require(checks,'no retention checks')
    for r in checks:
        for name in ['enc','pi']:
            if r.get(name+'_violate',0):require(applied(r,name),'retention disconnected')
    return dict(k=k,slots=16 if mode!='A' else 0,steps=steps,ratio=rat,impact=disp,maps=maps,reuse=dict(use),
        ordinary=len(ce),windows=sum(r['windows'] for r in ce),womd=info['ce_branches'],checks=len(checks),
        keep_enc=sum(r.get('enc_effect',0)>0 for r in checks),keep_pi=sum(r.get('pi_effect',0)>0 for r in checks),
        actor=sum(r.get('rescue_effect',0)>0 for r in rank),graph=sum(r['graph'] for r in rank),
        verified=len(bank),runs=info['runs'],extra=info['extra'],sim_steps=info['steps'],seconds=info['seconds'],
        assisted=info.get('assisted',[]),first=steps[0] if steps else None,last=steps[-1] if steps else None)

def summary(cs):
    require(len(cs)==10 and cs[0]['k']%10000==0 and all(a['k']+1000==b['k'] for a,b in zip(cs,cs[1:])),'missing cycle')
    def flat(f):return [x for c in cs for x in c[f]]
    steps=flat('steps');ratio=flat('ratio');disp=flat('impact')
    d=dict(start=cs[0]['k'],end=cs[-1]['k']+1000,updates=len(steps))
    for f in ('ordinary','windows','womd','checks','keep_enc','keep_pi','actor','graph','runs','extra','verified','sim_steps','seconds'):
        d[f]=sum(c[f] for c in cs)
    if not cs[0]['slots']:return d
    require(len(steps)>=120,'10k shortage')
    d.update(first=steps[0],last=steps[-1],gap=max(b-a for a,b in zip(steps,steps[1:])),
        ratio=statistics.median(ratio),cap=sum(x>=.29999 for x in ratio),median=statistics.median(disp),min=min(disp),max=max(disp))
    require(d['gap']<=128 and d['ratio']>=.05 and d['cap']<len(steps)*.1,'gap/strength')
    for side in ('rescue','break'):
        ids=[m for c in cs for m in c['maps'][side]]
        require(len(ids)>=20 and len(set(ids))>=5,'10k missing '+side)
        d[side]=len(ids);d[side+'_maps']=len(set(ids))
    return d

def audit(arm,end):
    path=root/arm/'data';cs=[];last=None
    for k in range(0,end,1000):
        raw=json.loads((path/f'{k}.json').read_text())
        info=json.loads((root/raw['packet']).with_suffix('.json').read_text())
        c=cycle(k,raw['rows'],info,arm)
        require(c==raw['audit'],'audit changed')
        if last:require(c['first']-last<=128,'boundary gap')
        last=c['last'];cs.append(c)
        if len(cs)%10==0:print(json.dumps(summary(cs[-10:])))
    if end==350000:
        allsteps=[s for c in cs for s in c['steps']]
        require(len(allsteps)>=4200 and allsteps[0]==1 and end-allsteps[-1]<=128 and sum(x>250000 for x in allsteps)>=1200,'full run')
    print('ACCEPTED',arm,end)

def test():
    def check(error):
        a=[]
        for k in range(0,10000,1000):
            ps=[dict(id=str(k+i),k=k,sha=str(k),verified=True,side='break' if i>=4 else 'rescue',auto=int(i<4),
                m=k+i,d=.3,ends=['h','j'],t=0,win=1,fail=2,R1=0,negative=90,y=1) for i in range(8)]
            info=dict(k=k,pairs=ps,runs=555,extra=0,memory=0,ce_branches=16,steps=23000,seconds=1)
            rows=[]
            for j in range(16):
                t=k+1+64*j
                r=dict(k=k,step=t,adam=t,pi_adam=t,merge=t,sha=str(k),ids=[str(k+j%4),str(k+4+j%4)],g_rescue=1,g_break=1,
                    raw_rank=1,applied=.2,base=1,ema=1,total=2,adam_move=.01,impact=.0001,ratio=.2,noise=0,graph=False,
                    ce_g=1,windows=1,max_age=1,min_age=0,womd=1,planned=0)
                if error=='32' and k>=2000:continue
                if error=='outage' and k>=9000:continue
                if error=='loss':r.update(impact=0)
                if error=='break':r.pop('g_rescue');r['ids']=r['ids'][1:]
                if error=='double' and j==1:rows.append(r)
                if error=='stale':r['sha']='old'
                if error=='gap' and j in (8,9):continue
                rows.append(r)
            if error=='restart':rows+=rows[:3]
            a.append(cycle(k,rows,info,'B'))
        return summary(a)
    assert check(None)['updates']==160
    for name in ['32','outage','loss','double','break','restart','stale','gap']:
        try:check(name)
        except ValueError as e:print('REJECT',name,str(e))
        else:raise RuntimeError(name)
    print('CHECKER_OK')
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:audit(sys.argv[1],int(sys.argv[2]))
