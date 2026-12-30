import os,json,time,sys,csv,fcntl,math,shutil,subprocess
from pathlib import Path
from collections import Counter
arm=sys.argv[1];os.chdir(arm)
file=open('logs/validate.lock','a');fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
def rd(f):return json.loads(Path(f).read_text())
def save(f,obj):
 t=Path(f+'.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(f)
d=Path('audit');d.mkdir(exist_ok=True)
cols='arm s adam_step slot guard alpha teacher_maps assist_maps aux_grad aux_dp aux_da guard_dp guard_da submit_dp'.split()
chart={int(r['s']):r for r in csv.DictReader(open('../Pilot25_全局步表.csv',encoding='utf-8-sig'))}
run=rd('evidence/formal_lock.json')['run']
def audit(r):
 u=r['step'];sl=u in chart
 assert r['adam_step']==r['merge']==u and bool(r['slot'])==sl and r['guard']==int(arm=='P25B')
 if sl:
    assert len(set(r['teacher']+r['watch']))==32 and len(r['teacher'])==8
    assert int(chart[u]['batch_index_0'])==r['slot_index']
    assert r['noise']<=1e-6 and (r['aux_dp']>0)==(r['raw_dp']>max(1.e-9,5*r['noise']))
    assert r['effective']==(r['aux_dp']>0 and r['aux_grad']>0)
    assert r['act_effective']==(r['effective'] and r['aux_da']>0)
    if arm=='P25B':
        m=r['search'];x=m['choices']
        assert m['selected']==min((t['obj'],t['move'],i) for i,t in enumerate(x) if t['valid'])[2]
    else:assert all(x['post']<=min(x['cap'],x['g'])+1e-7 for x in r['axis'])
 if arm=='P25B':
    for a,ok,checks in r['alpha_checks']:
        assert ok==all(all(v<=p+1.e-9 for v,p in zip(group,[.003,.02,.01,.15])) for group in checks)
    assert [a for a,ok,q in r['alpha_checks'] if ok]==[r['alpha']]
 return {**{f:r.get(f,0) for f in cols},'arm':arm,'s':u,'teacher_maps':len(r.get('teacher',[])),'assist_maps':r.get('assist',0)}
def snapshot(n):
 f=d/(arm+'.tmp')
 with open(f,'w') as out:
    w=csv.DictWriter(out,fieldnames=cols);w.writeheader();w.writerows(rows)
 f.replace(d/(arm+'.csv'))
 cnt=Counter();alpha=Counter()
 recent=rows[-1000:]
 for r in recent:
    for j in ('slot','aux_grad','aux_dp','aux_da','guard','guard_dp','submit_dp','assist_maps'):cnt[j]+=int(r[j]>0)
    alpha[r['alpha']]+=1
 q=dict(k=n,arm=arm,last=len(recent),cnt=cnt,alpha=alpha,clock=time.time(),free_GB=round(shutil.disk_usage('fast').free/1.e9,1))
 if n%1000==0:
    c=rd(f'data/{n-1000}.json')['audit']
    assert cnt['slot']==c['plan'] and cnt['aux_dp']==c['effective'] and cnt['aux_da']==c['actions'] and cnt['guard']==c['guard']
    q.update(warnings=c['review'],policy=rd(f'fast/pairs/{n-1000}.done.json')['version'],rank=len(c['steps']))
 save('audit/'+str(n)+'.json',q);print(q,flush=True)
rows=[];offset=0;last=100000;end=140000
with open('data/events.jsonl','rb') as f:
 while last<end:
    if Path('evidence/stop.json').exists() and Path('evidence/latest.json').exists() and rd('evidence/latest.json')['step']>=120000:end=rd('evidence/latest.json')['step']
    line=f.readline()
    if not line.endswith(b'\n'):f.seek(offset);time.sleep(2);continue
    v=json.loads(line);assert v['step']==last+1
    rows.append(audit(v));last+=1;offset=f.tell()
    if last in [100001,100016,100017,100256] or last%1000==0:
        if last%1000==0:
            while not Path(f'data/{last-1000}.json').exists():time.sleep(.5)
        snapshot(last)
    if last%1000==0 or last%256==0:
        with open('logs/resources.jsonl','a') as fd:
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True)
            fd.write(json.dumps(dict(at=time.time(),step=last,load=os.getloadavg(),gpu=gpu.strip(),gb=shutil.disk_usage('fast').free/1e9))+'\n')
