from save26 import *
from contextlib import ExitStack
import subprocess,traceback
os.chdir(HOME)
stop=False
def halt(*args):
 global stop
 stop=True
def heartbeat(o,phase):
 now=time.monotonic();elapsed=max(.01,now-o.t0);speed=(o.k-o.start)/elapsed
 data=dict(step=o.k,stage=stage(max(o.k,1)),version=o.source,rate=speed,eta_hours=(350000-o.k)/speed/3600 if speed else None,
     checkpoint=rd(dest/'latest.json') if (dest/'latest.json').exists() else None,
     cuda_peak=torch.cuda.max_memory_allocated(),cuda_free=torch.cuda.mem_get_info()[0],disk_free=shutil.disk_usage(dest).free,
     load=os.getloadavg(),rank_last=o.history['rank'],counts=dict(o.history['counts']),bridge=o.bridge.version)
 pulse(o.k,phase,**data)
 p=root/'progress.md';b=tmp(p)
 b.write_text(f"# Pilot26-B　{phase}\n\n{time.ctime()}　{RUN}　PID {os.getpid()}\n\n已提交 {o.k} / 350000 步，当前阶段 {data['stage']}。本次进程平均每秒 {speed:.3f} 步。\n\n最近桥接版本 {o.bridge.version}，最近排序产生参数影响的步号 {o.history['rank']}。\n\n"+json.dumps(data,ensure_ascii=False,indent=2))
 b.replace(p)
 print('PROGRESS',o.k,phase,round(speed,3),time.ctime(),flush=True)
def normalized(row):
 s=row['s'];v=row['value'];a=row['aux']
 r,n,k=bool(v.get('impact')),a.get('N',{}),a.get('K',{})
 return dict(run_id=RUN,arm=ARM,s=s,wm=1,h1=1,bridge_due=int((s-1)%64==0),rank_due=int((s-1)%1000%64==0),
     teach_due=int((s-1)%16==0),keep_due=1,bridge_done=int(row.get('bridge_fit',False) and row['version']==s),
     rank_effect=int(r),teach_effect=n.get('effect',0),keep_effect=k.get('effect',0),
     rank_sampled=int('ids' in v),rank_audited=int('impact' in v),rank_improve=int(bool(v.get('score_delta')) and np.mean(v['score_delta'])>0),
     **{label+'_'+key:x.get(key,'no_supply' if key=='reason' and (label=='keep' or (s-1)%16==0) else 'not_due' if key=='reason' else 0)
        for label,x in [('teach',n),('keep',k)] for key in ['sampled','audited','nonzero','improve','reason']})
def record(o,r):
 c=normalized(r);s=r['s'];h=o.history;counts=h['counts']
 assert tuple(c[k] for k in EVENTS[:6])==plan(s) and c['bridge_done']==c['bridge_due']
 if s==1:assert c['rank_effect'] and r['h1diag']['via']>0 and r['wm_shift']==0
 if s==1 or s==17 or edge(s):
    if s==1 or s==17:
        r['proof']['world_moments']=fingerprint(o.ag.optim.state_dict())
        r['proof']['scale']=fingerprint(o.ag.scale.state_dict())
    write(root/f'proof/formal{s}.json',r)
    if s==1:
        x=rd(root/'proof/shadow1.json')
        eq={k:r['proof'][k]==x['proof'][k] for k in x['proof']}
        write(root/'proof/initial_compare.json',eq)
        assert all(eq[k] for k in ('ec','pi','ew','inputs','optim','rng','world_moments','imag','M')),eq
 if c['rank_effect']:h['rank']=s
 for k,v in c.items():
    if type(v)==int and k!='s':counts[k]+=v
 if s%1000==1:h['cycle']=Counter()
 h['cycle'].update({k:v for k,v in c.items() if type(v)==int and k!='s'})
 if s-h['rank']==129:print('ALERT rank gap',s,r['value'],flush=True)
 if s%1000==0:
    a=h['cycle'];h['n'].append(a['teach_improve'])
    if len(h['n'])>1 and sum(h['n'][-2:])<20:print('ALERT N supply and impact',s,dict(a))
    if a['rank_effect']<12:print('ALERT rank',s,dict(a))
    write(root/f'proof/window{s}.json',dict(k=s,counts=a,actor_steps=int(o.ag.model.actor_update_count),risk=o.l.first_risk,bridge=o.bridge.version))
 f=o.logs['committed'];w=csv.DictWriter(f,fieldnames=list(c))
 if not f.tell():w.writeheader()
 w.writerow(c)
 o.logs['events'].write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
def audit(s):
 f=root/'logs/committed.csv'
 with (root/'logs/clock.log').open('a') as h:
    print('through',s,file=h,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8',str(HOME/'clock26.py'),'--audit',str(f),'--through',str(s)],stdout=h,check=True)
def run():
 global stop
 with ExitStack() as stack:
    stack.enter_context(lock('train'))
    if (root/'STOP').exists():return
    if (root/'proof/final.json').exists():return
    assert (root/'proof/shadow1.json').exists()
    signal.signal(signal.SIGINT,halt);signal.signal(signal.SIGTERM,halt)
    path=latest()
    logs={}
    for key in ('episodes','collect','feedback','marks','bridge','events','committed'):
        logs[key]=stack.enter_context((root/'logs'/(key+('.csv' if key=='committed' else '.jsonl'))).open('a+',buffering=1))
    o=Session(path,logs);stack.callback(o.env.close)
    for key,h in logs.items():
        offset=o.offsets.get(key,0);assert h.tell()>=offset
        if h.tell()>offset:
            h.seek(offset);(root/'logs'/f'{key}.uncommitted.{time.time_ns()}').write_text(h.read());h.truncate(offset);h.seek(0,2)
    v=dict(files=modules(),contract=sha(HOME/'contract.json'),run=RUN,torch=torch.__version__)
    o.source=fingerprint(v);write(root/f'proof/source_{o.source}.json',v)
    if not o.k and not (dest/'latest.json').exists():
        checkpoint(o,'s0 complete, no optimizer step, packet ready')
    o.start=o.k;o.t0=last=time.monotonic();heartbeat(o,'ready')
    while o.k<350000:
        if stop or (root/'STOP').exists():
            if rd(dest/'latest.json')['s']!=o.k:checkpoint(o,'stop')
            heartbeat(o,'paused');return
        if o.k%1000==0 and o.packet_version!=o.k:
            heartbeat(o,'collect');o.prepare();heartbeat(o,'learn')
        r=o.tick();s=o.k
        record(o,r)
        if s in [1,16,32,256] or s%1000==0:
            print('VERIFIED',s,dict(o.history['cycle']),r['move'],r['wm_shift'],flush=True)
            if s in [1,16,32,256,1000] or s%10000==0:audit(s)
            if s!=1:
                heartbeat(o,'saving');checkpoint(o,'regular')
            if s%1000==0:snapshot(o.ag,s)
            heartbeat(o,'learn');last=time.monotonic()
        elif time.monotonic()-last>=25:
            heartbeat(o,'learn');last=time.monotonic()
    assert o.k==350000 and o.ema is not None and o.l.pid.post_total['n']==250000
    a=deploy(o.ag)
    for n,v in o.ema.items():a[n]=v.detach().cpu().clone()
    save(root/'snap/ema.pt',dict(model=a,sha=digest(a),run=RUN,k=o.k,ema_count=20000))
    seal={str(p):sha(p) for p in [root/'snap/350000.pt',root/'snap/ema.pt',root/'logs/committed.csv',root/'logs/events.jsonl',HOME/'contract.json',dest/'latest.json']}
    write(root/'proof/final.json',dict(run=RUN,s=o.k,sha=seal,source=o.source,order=['raw','ema'],counts=o.history['counts']))
    heartbeat(o,'sealed')
if __name__=='__main__':run()
