"""Independent post-run gate. Only reads immutable evidence, never imports simulation or training."""
import csv,hashlib,math,json
from pathlib import Path
from collections import Counter
from lock23 import verify,read,authorize,freeze,sha,id23
def tab(f):return list(csv.DictReader(open('tables/'+f+'.csv')))
def ids(rr):return {int(r['map_id']) for r in rr}
def main():
    p=verify();version=sha('preregistration.json')
    assert p['id']==id23 and p['limit']==12000
    h=read('evidence/history23.json')['verified'];assert h==dict(train=[2,19],diagnostic=[3,44],mix90=[27,4],F=[80,28,52,45],S=[47,50,57])
    a=read('evidence/point.json');assert a['submitted']==0 and a['actor_adam_step']==100000 and a['sha']==p['policy'] and a['parallel']==16
    for k in ['B_code_v2','C_code','C_done','D_code','roll_done','locked_selection']:
        assert all(sha(f)==v for f,v in read('evidence/'+k+'.json').items())
    assert read('evidence/B_initial.json')['b23.py']==sha('evidence/b23_initial.py')
    assert read('evidence/roll_code.json')['code']==sha('roll23.py')
    assert all(sha(f)==v for f,v in read('evidence/D_adam.json')['files'].items())
    evidence=read('evidence/raw.json')
    assert evidence['verified'] and all(sha(f)==v for f,v in evidence['files'].items())
    b=tab('bounds');u=tab('screen');t=tab('heldout');ro=read('rosters/p0.json')
    reg={int(r['map_id']):(r['scenario_id'],r['track_id']) for r in csv.DictReader(open('rosters/split.csv')) if r['pool']=='uniform'}
    assert len(reg)==6673 and len(set(reg.values()))==6673
    native=tab('native')
    assert len(native)==evidence['branches']==len({r['id'] for r in native})<=p['limit'] and sum(int(r['T']) for r in native)==evidence['frames']
    assert not (set(ro['wire']+ro['excluded'])&set(ro['blocked_for_R'])) and ids(u)==set(ro['blocked_for_R'][:len(u)]) and len(u)==len(ids(u))<=1024
    for rows in [b,u,t,native,tab('axis'),tab('selected'),tab('demo'),tab('entry'),tab('candidates')]:
        assert all(reg[int(v['map_id'])]==(v['scenario_id'],v['track_id']) for v in rows)
    assert ids(b)=={int(r['map_id']) for r in u if r['offer']=='1'} and len(ids(b))==len(b)
    ii=ids([r for r in b if r['focus']=='1'])
    long=ids([r for r in b if int(r['L'])>6])&ii;xl=ids([r for r in b if int(r['L'])>12])&ii
    assert ii==set([int(r['map_id']) for r in b if int(r['L'])>1][:64])
    A='PASS' if len(ii)==64 and len(long)>=24 and len(xl)>=8 and len(ii-long)>0 else 'INSUFFICIENT'
    q=tab('entry');mainq=[r for r in q if r['primary']=='1']
    assert ids(mainq)==ii and len(mainq)==len(ii) and all(int(r['delta'])==min(3,int(r['L'])-1) and int(r['q'])==int(r['e'])+int(r['delta']) for r in mainq)
    for r in b:
        m=int(r['map_id']);L=int(r['L'])
        if m in ii:assert {int(x['delta']) for x in q if int(x['map_id'])==m}=={x for x in [1,3,6,min(3,L-1)] if x<L}
    w=tab('selected');assert max(int(r['attempts']) for r in w)<=8
    clean={};trials={}
    for method in ['A0','A1','B0','B1','C','R']:
        g=[r for r in t if r['method']==method and r['rule']=='full' and r['focus']=='1']
        assert len(g)==6*len(ii) and ids(g)==ii
        clean[method]=ids([r for r in g if r['test']=='clean' and r['y']=='0'])
        trials[method]={}
        for r in g:
            if r['test'] in ('clean','mix'):continue
            m=int(r['map_id']);v=int(r['y']);d=int(r['changed']);L=int(r['L']);c=int(r['cover'])
            assert r['test'] in p['C']['test'] and v in range(4)
            strict=v==0 and c<L and d<int(r['changed_A1'])
            assert strict==bool(int(r['strict'])) and int(r['cost'])==(L+1 if v else d)
            trials[method][m,r['test']]=dict(success=int(not v),strict=int(strict),acc=int(v in [1,2]),timeout=int(v==3),cost=L+1 if v else d,changed=d,cover=c)
        assert len(trials[method])==4*len(ii)
    assert clean['A0']==clean['A1']==ii
    B='PASS' if len(clean['R'])>max(len(clean['C']),len(clean['B1'])) else 'FAIL'
    def group(ms):
        return {k:{x:sum(v[x] for (m,_),v in y.items() if m in ms) for x in ['success','strict','acc','timeout','cost']} for k,y in trials.items()}
    g=group(long);al=group(ii);R=g['R'];Z=g['A1'];both=[]
    for key,v in trials['R'].items():
        z=trials['A1'][key]
        if key[0] in long and z['success'] and v['success'] and v['changed']<z['changed'] and v['cover']<z['cover']:both.append(key)
    robust={m for m in long&clean['R'] if sum(trials['R'][m,k]['strict'] for k in p['C']['test'])>=2}
    checks=dict(long24=len(long)>=24,over12_8=len(xl)>=8,short=len(ii-long)>0,strict_vs_B1=R['strict']>g['B1']['strict'],strict_vs_C=R['strict']>g['C']['strict'],acc_B1=R['acc']<=g['B1']['acc'],acc_C=R['acc']<=g['C']['acc'],acc_A1=R['acc']<=Z['acc'],paired_less=bool(both),penalty=R['cost']<Z['cost'],robust5=len(robust)>=5,robust2=len(robust&xl)>=2,all_net_B1=al['R']['success']>al['B1']['success'],all_net_C=al['R']['success']>al['C']['success'])
    for method in ['C','R']:
        for rule in ['frames','unique','elapsed']:
            x=[r for r in t if r['rule']==rule and r['test'] in p['C']['test'] and int(r['map_id']) in long and r['method']==method]
            assert len(x)==4*len(long)
            g[method+'_'+rule]=sum(int(r['strict']) for r in x)
    checks['budget']=g['R_frames']>g['C_frames'] and g['R_unique']>g['C_unique']
    C='PASS' if all(checks.values()) else 'FAIL'
    demos=tab('demo');assert ids(demos)==clean['R'] and all(x['permit_train']==x['permit_value']=='False' for x in demos)
    result={};ad=read('evidence/D_adam.json');assert ad['submitted']==ad['F_max_error']==0 and ad['adam']==100000
    for j in ['long','steer']:
        rows=[r for r in tab('axis') if r['method']=='R' and r['axis']==j]
        assert ids(rows)==clean['R'] and len(rows)==len(clean['R'])
        good=[];sat=big=0;gain=[]
        for r in rows:
            def x(k):return float(r[k])
            assert all(math.isfinite(x(k)) for k in ['grad','action','target','axis_dp','joint_dp','gain','direct','deriv'])
            if abs(x('action')-x('target'))>.1:
                big+=1;sat+=int(abs(x('action'))==1 and x('deriv')==0)
            if x('grad')>0 and min(x('joint_dp'),x('axis_dp'))>max(1e-9,5*x('param_noise')) and min(x('gain'),x('direct'))>max(1.e-6,5*x('noise')):good.append(int(r['map_id']))
            gain.append(x('gain'))
        result[j]=dict(n=len(rows),large=big,saturated=sat,pass_ids=good,mean_gain=sum(gain)/len(rows) if rows else None)
    harm=sum(int(r['verified_harm']) for r in tab('after') if r['method']=='R')
    fail=harm>0 or any((v['mean_gain'] or 0)<0 for v in result.values()) or bool(result['long']['large'] and result['long']['saturated']>=.90*result['long']['large'])
    D='FAIL' if fail else 'PASS' if all(len(v['pass_ids'])>=3 for v in result.values()) else 'INSUFFICIENT'
    decision='FAIL' if 'FAIL' in [A,B,C,D] else 'PASS' if A==B==C==D=='PASS' else 'INSUFFICIENT'
    summary=dict(run_id=id23,stage='P0',decision=decision,A=A,B=B,C=C,D=D,version=version,complete=True,duplicate=False,commits=0,screen=len(u),failures=sum(int(r['y'])!=0 for r in u),solutions=len(b),multi=len(ii),long=len(long),over12=len(xl),B_note='empirical clean answer, no new release exception or threshold. C binds independently',clean={k:len(v) for k,v in clean.items()},arrived=sum(int(x['reached']) for x in mainq),different=sum(x['same']=='0' for x in mainq),all_tests=al,long_tests=g,over12_tests=group(xl),checks=checks,robust_ids=sorted(robust),over12_robust=sorted(robust&xl),both_less=both,axes=result,harm=harm,branches=len(native),frames=evidence['frames'],verified=True)
    summary['permit']=authorize(summary,'P0',version)
    summary['input']={str(f):sha(f) for f in sorted([*Path('tables').glob('*.csv'),*Path('evidence').glob('*.json'),*Path('.').glob('*23.py')])}
    freeze('p0_gate.json',summary)
    if not summary['permit']:
        stop=dict(run_id=id23,stage='120k',arm='R',decision='INSUFFICIENT',status='NOT_RUN',version=version,complete=False,reason='P0 denied, no branch, checkpoints or paired outcomes',permit=False,commits=0,parent=100000,observations=None,thresholds=p['R']['screen'],gate=sha('p0_gate.json'))
        assert not authorize(stop,'120k',version)
        freeze('stage120_gate.json',stop)
        freeze('status.json',dict(run_id=id23,stopped='P0',decision=decision,submitted=0,checkpoint=100000,no_automatic_retry=True,training_slots=None,follow_up=None,first_cycle='NOT_RUN',raw=None,confirm=None,stage140='NOT_RUN'))
    print(decision,A,B,C,D,summary['permit'],checks,result)
if __name__=='__main__':main()
