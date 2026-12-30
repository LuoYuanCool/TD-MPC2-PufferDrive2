"""One training chain, one writer. Only local P29 states are admissible."""
from loss29 import *
from pilot_model import policy_actions
from bank29 import Packet,Ordinary,empty,expected
from clock29 import stage
from train_optim import check_equal
import signal,csv,shutil,subprocess,random,tempfile
from concurrent.futures import ThreadPoolExecutor
def publish(buffer,meta):
    """The writer sees immutable serialized bytes and metadata, never a live tensor."""
    path=C/meta['file'];tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    h=hashlib.sha256()
    with buffer, tmp.open('wb') as f:
        buffer.seek(0)
        for block in iter(lambda:buffer.read(8<<20),b''):
            h.update(block);f.write(block)
        f.flush();os.fsync(f.fileno())
    meta.update(sha=h.hexdigest(),time=time.time(),size=tmp.stat().st_size)
    os.replace(tmp,path)
    atom(path.with_suffix('.json'),meta,True);atom(C/'latest.json',meta,True)
    log('checkpoints.jsonl',meta)
    print('CK',meta['k'],meta['file'],meta['reason'],meta['sha'],flush=True)
    return meta
C=J/'ck'
BOUND=(100000,300000,310000,330000,350000)
LOGS=['steps.jsonl','samples.jsonl','episodes.jsonl','enroll.jsonl','collection.jsonl','feedback.jsonl','committed.csv','probes.jsonl']
FIELDS='step base_applied response_due behavior_due packet_start response_pairs response_applied behavior_applied rank_applied h3 teach rank_pairs'.split()
def paths():return [J/'logs'/f for f in LOGS]
def offsets():return {p.name:p.stat().st_size if p.exists() else 0 for p in paths()}
def restore_logs(o):
 for p in paths():
    n=o.get(p.name,0)
    if p.exists():
        assert p.stat().st_size>=n
        if p.stat().st_size>n:
            with p.open('rb+') as f:
                f.seek(n)
                with (J/'archive'/(p.name+f'.uncommitted.{time.time_ns()}')).open('wb') as out:shutil.copyfileobj(f,out)
                f.truncate(n)
    else:assert not n
class Train:
 def __init__(self):
    self.t0=time.time()
    self.pending=[];self.io=ThreadPoolExecutor(max_workers=1);self.writing=None
    last=C/'latest.json'
    if last.exists():
        ck=json.loads(last.read_text())
    else:
        init=json.loads((J/'proof/zero.json').read_text())
        ck=dict(k=0,run=RUN,sha=init['sha'],file='zero.pt')
    assert ck['run']==RUN
    status('train',ck['k'],'restore',file=ck['file'])
    p=C/ck['file'];assert sha(p)==ck['sha']
    st=load(p);self.k=k=st['k']
    if 'anchor' in st:
        ref=st['anchor'];src=C/ref['file']
        assert sha(src)==ref['sha']
        master=torch.load(src,map_location='cpu',weights_only=False,mmap=True)
        assert master['run']==RUN and master['k']==ref['k'] and master['replay']['total_rows']==ref['rows']
        replay=st['replay'];cap=replay['capacity'];ix=torch.arange(ref['rows'],replay['total_rows'])%cap
        for field,val in replay['fields'].items():
            old=master['replay']['fields'][field]
            full=val.new_empty((min(replay['total_rows'],cap),*val.shape[1:]))
            full[:len(old)]=old;full[ix]=val;replay['fields'][field]=full
        del master
    assert k==ck['k'] and st['run']==RUN
    self.env,ag,self.rep,self.pi,self.spec=setup()
    self.ag=ag;env=self.env;rep=self.rep
    assert st['spec']==self.spec
    ag.model.load_state_dict(st['model']);ag.optim.load_state_dict(st['optim']);ag.pi_optim.load_state_dict(st['pi_optim'])
    ag.scale.load_state_dict(st['scale']);ag.model.eval()
    rd=OnlineReadout(st['readout'],ag.device);self.lr=makelearner(ag,self.spec,rd)
    self.lr.load_state_dict(st['learner'])
    self.ordinary=st.get('ordinary',Ordinary())
    self.mem=st.get('memory',empty())
    self.baseline=st.get('baseline',torch.zeros(())).to(ag.device)
    self.step=Step(self.lr,self.pi,self.ordinary,self.baseline)
    self.step.capturable=not (J/'eager').exists()
    self.col=Collector(env) if k<300000 else MarkedCollector(env,rep.capacity,st['replay']['total_rows'])
    env.restore(st['env']);self.col.restore(st['col']);rep.restore(st['replay'])
    rep.extra=self.ordinary
    self.planner=None
    if k>=300000:
        self.col.restore_assignment(st['flags'])
        self.planner=Planner(ag,self.lr.online.read)
    self.ema=None if st['ema'] is None else {n:p.to(ag.device) for n,p in st['ema'].items()}
    self.world=st['world']
    assert self.world==10000+16*((k+15)//16)
    self.data=st['batch']
    assert (self.data is not None)==bool(k%16)
    if self.data is not None:self.data=self.data.to(rep._storage_device)
    self.bank=Packet(k//1000*1000,self.mem) if k%1000 else None
    self.steps=st.get('steps',dict(base_applied=0,response_due=0,behavior_due=0,response_applied=0,behavior_applied=0,rank_applied=0))
    assert self.steps['base_applied']==k
    assert k==int(ag.model.actor_update_count)==self.lr.pid.total['n']==rd.updates
    assert digest(self.pi)==st['actor']
    assert self.lr.pid.total['n']==rep.counts['updates']
    check_equal(ag.optim.state_dict(),st['optim']);check_equal(ag.pi_optim.state_dict(),st['pi_optim'])
    check_equal(self.lr.state_dict(),st['learner']);check_equal(rd.state_dict(),st['readout'])
    restore_logs(st['offsets'])
    self.ep=(J/'logs/episodes.jsonl').open('a')
    self.cfile=(J/'logs/committed.csv').open('a',newline='')
    self.writer=csv.DictWriter(self.cfile,fieldnames=FIELDS,extrasaction='ignore')
    if not k:self.writer.writeheader()
    base.restore_rng(st['rng'])
    self.anchor=st.get('anchor')
    if k>=1000 and k%10000==0:self.anchor=dict(k=k,file=ck['file'],sha=ck['sha'],rows=self.rep.total_rows)
    self.boot=k;self.bt=time.time()
    if k>=48 and self.step.capturable:
        # Prime CUDA kernels after cold restoration, with isolated inputs and no optimizer or counter writes.
        p=load(J/'packet/0.pt')
        x=torch.tensor(np.stack([r['root'] for r in p['pairs'][:32]]),device=ag.device).repeat(8,1)
        ob=x[None].repeat(4,1,1)
        a=torch.zeros((3,256,2),device=ag.device);y=a[:,:,:1]
        pk=torch.zeros((3,256,9),device=ag.device);pk[...,5:7]=1;pk[...,8]=1
        with torch.random.fork_rng(devices=[ag.device]):
            self.step.world(ob,a,y,pk);ag.optim.zero_grad(set_to_none=True)
            with torch.no_grad():z=ag.model.encode(ob,None)
            self.step.actor_grad(z,pk,self.lr._lam_buf,self.lr._d_buf)
            ag.pi_optim.zero_grad(set_to_none=True);ag.scale.load_state_dict(st['scale']);ag.model.eval()
        base.restore_rng(st['rng'])
        assert int(ag.model.actor_update_count)==k
    print('RESTORED',k,rep.total_rows,self.world,ck,flush=True)
    log('recover.jsonl',dict(ck=ck,run=RUN,actor=st['actor'],world=self.world,batch=k%16,replay=rep.total_rows,
       ordinary=len(self.ordinary.q),pid=self.lr.pid.total,elapsed=self.bt-self.t0,device=str(rep._storage_device),
       actor_lr=ag.pi_optim.param_groups[0]['lr'],code={f.name:sha(f) for f in HOME.glob('*.py')}))
 def push(self,result):
    if isinstance(result,tuple):
        self.pending.append(result)
        return None
    self.drain()
    self.record(result)
    return result
 def record(self,row):
    for p in self.steps:self.steps[p]+=row[p]
    log('steps.jsonl',row);self.writer.writerow(row)
 def drain(self):
    if not self.pending:return
    # At most seven ordinary steps between scheduled responses in normal operation.
    data=torch.cat([q[2] for q in self.pending]).tolist();i=0
    assert all(maths.isfinite(x) for x in data)
    for row,fields,values in self.pending:
        row.update(zip(fields,data[i:i+len(fields)]));i+=len(fields)
        self.record(row)
    self.pending.clear()
    return row
 def sync(self):
    if self.writing is not None:
        self.writing.result();self.writing=None
 def checkpoint(self,reason):
    self.drain();self.sync()
    k=self.k;ag=self.ag
    self.ep.flush();self.cfile.flush()
    assert k==int(ag.model.actor_update_count)==self.lr.pid.total['n']==self.lr.online.updates==self.rep.counts['updates']
    assert k==self.steps['base_applied']
    assert self.world==10000+16*((k+15)//16) and (k%16 or not (self.rep.queue or self.rep.full))
    assert all(int(v['step'])==k for opt in (ag.optim,ag.pi_optim) for v in opt.state.values())
    status('train',k,'checkpoint',reason=reason,totals=self.steps)
    old=json.loads((C/'latest.json').read_text()) if (C/'latest.json').exists() else dict(seq=0)
    seq=old['seq']+1
    name=f'full_{k}.pt' if k in BOUND or k in (1,17,32,1000,1009) else f'roll_{seq%2}.pt'
    data=self.data.cpu() if k%16 else None
    state=dict(run=RUN,k=k,version=(k//1000)*1000,global_cursor=k%16,world=self.world,batch=data,spec=self.spec,
       actor=digest(self.pi),model=ag.model.state_dict(),optim=ag.optim.state_dict(),pi_optim=ag.pi_optim.state_dict(),
       scale=ag.scale.state_dict(),learner=self.lr.state_dict(),readout=self.lr.online.state_dict(),replay=self.rep.save_state(),
       env=self.env.save(),col=self.col.save(),flags=self.col.assignment_state() if self.planner else None,ema=self.ema,
       offsets=offsets(),rng=base.rng_state(),baseline=self.baseline,ordinary=self.ordinary,memory=self.mem,steps=self.steps,
       packet=None if self.bank is None else dict(k=self.bank.k,sha=self.bank.sha))
    # Use immutable full replay anchors. A rolling delta also includes the unconsumed 16-way minibatch.
    if k%10000==0 and k>=10000:name=f'full_{k}.pt'
    if self.anchor and k>=2000 and k%10000 and reason=='interval' and self.rep.total_rows-self.anchor['rows']<self.rep.capacity:
        state['anchor']=self.anchor
        r=state['replay'];ix=torch.arange(self.anchor['rows'],r['total_rows'])%r['capacity']
        r['fields']={f:v.index_select(0,ix) for f,v in r['fields'].items()}
    path=C/name
    # A complete state is captured synchronously. Only the slower physical disk copy overlaps the next packet.
    meta=dict(run=RUN,k=k,world=self.world,actor=state['actor'],seq=seq,file=name,
              reason=reason,offsets=state['offsets'],clock=self.steps.copy(),cursor=k%16,start_time=time.time(),anchor=state.get('anchor'))
    buf=tempfile.TemporaryFile(dir='/dev/shm')
    torch.save(state,buf);buf.flush()
    meta['serialized']=time.time()
    self.writing=self.io.submit(publish,buf,meta)
    if k%10000 and k not in (1,1000,1009,32) and reason=='interval':
        return None
    self.sync()
    if k==1000 or not k%10000:self.anchor=dict(k=k,file=name,sha=meta['sha'],rows=self.rep.total_rows)
    if k in BOUND or k in (1,1000,1009,32):
        loaded=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        check_equal(loaded['learner'],state['learner'])
        check_equal(loaded['optim'],state['optim']);check_equal(loaded['pi_optim'],state['pi_optim'])
        check_equal(loaded['model'],state['model'])
        assert loaded['world']==self.world and loaded['k']==k and loaded['memory']==self.mem
        if data is not None:assert (loaded['batch']['episode']==data['episode']).all()
        atom(J/f'proof/reload_{k}.json',meta,True)
    return meta
 def collect(self):
    env,ag,rep=self.env,self.ag,self.rep
    world=self.world+16
    if self.planner is None:
        active=env.active_mask.astype(bool);a=np.zeros((env.size,env.cap,2),np.float32)
        a[active]=policy_actions(ag,env.actor_observations()[active],deterministic=False)
        if not (np.isfinite(a).all() and (abs(a)<=1).all()):raise FloatingPointError('action')
        out=env.step_all_agents(a,np.ones(env.size,bool))
        self.col.observe_and_commit(env,a,out,rep,self.ep,world)
    else:
        a,v=self.col.step(env,ag,self.planner,rep,self.ep,world)
        log('collection.jsonl',dict(world=world,**v))
    self.world=world
    if rep.pending:
        self.lr.pid.refresh(rep.pending,self.k+1)
        log('feedback.jsonl',dict(**self.lr.pid.readings))
    self.data=rep.sample_updates(16,world_step=world)
 def transition(self):
    k=self.k
    if k==300000:
        origin=self.col.save()
        self.col=MarkedCollector(self.env,self.rep.capacity,self.rep.total_rows)
        self.col.restore(origin)
        self.planner=Planner(self.ag,self.lr.online.read)
    if k==330000:
        self.ag.pi_optim.param_groups[0]['lr']=1.e-4
        self.ema={n:p.detach().clone() for n,p in self.pi.named_parameters()}
    if k in BOUND:
        atom(J/f'proof/stage_{k}.json',dict(k=k,actor=digest(self.pi),stage=stage(k),planner=self.planner is not None,
            ledger=self.steps,lr=self.ag.pi_optim.param_groups[0]['lr'],ema=self.ema is not None,
            pid=self.lr.pid.state_dict(),rows=self.rep.total_rows,rd=self.lr.online.updates,sha=digest(self.ag.model)),True)
 def progress(self,row):
    k=self.k;since=time.time()-self.bt;speed=(k-self.boot)/max(since,.01)
    info=dict(run_time=since,sps=speed,eta_h=(350000-k)/max(speed,.001)/3600,
        vram=torch.cuda.max_memory_allocated()/1e9,world=self.world,totals=self.steps,last=row)
    status('train',k,'running',**info)
    print('RUN',k,round(speed,4),self.steps,round(info['vram'],2),flush=True)
 def finish(self):
    freeze_actor(self.pi,350000);freeze_actor(self.pi,350000,self.ema)
    final=dict(run=RUN,k=self.k,actor=digest(self.pi),ema=get_actor('ema')[1],
        ck=json.loads((C/'latest.json').read_text()),effects=self.mem['effects'],steps=self.steps,committed=sha(J/'logs/committed.csv'))
    atom(J/'proof/final.json',final,True);status('train',350000,'trained',totals=self.steps)
 def run(self):
    while self.k<350000:
        k=self.k;s=k+1
        if (J/'STOP').exists():
            if k>self.boot:self.checkpoint('user_stop')
            status('train',k,'stopped');return
        if k%1000==0:
            self.bank=Packet(k,self.mem,self.pi)
            if k==0:atom(J/'proof/zero_packet.json',dict(run=RUN,k=0,sha=self.bank.sha,actor=digest(self.pi)),True)
        if k%16==0:
            try:self.collect()
            except Exception:
                # The simulator may have partly committed a life. Preserve the actual learned weights for recovery checks.
                atom(J/f'proof/collection_error_{k}.pt',dict(k=k,actor=digest(self.pi),model=self.ag.model.state_dict(),optim=self.ag.optim.state_dict(),pi_optim=self.ag.pi_optim.state_dict()))
                raise
        j=k%16
        outcome=self.rep.pop_outcome(self.world,16-j)
        batch=self.rep._prepare_batch(self.data[j])
        row=self.step.call(s,batch,outcome,self.bank)
        self.k=s
        if self.ema is not None:
            with torch.no_grad():torch._foreach_lerp_(list(self.ema.values()),list(self.pi.parameters()),1-2**(-1/2000))
        row=self.push(row)
        if row is None and (s%16==0 or s%50==0 or s%1000==0 or len(self.pending)>=8):row=self.drain()
        if row is None:continue
        if s%1000==0:
            self.bank.finish();self.transition();self.bank=None
            freeze_actor(self.pi,s)
        if s<=2 or s in (9,16,17,32,33,1000,1001,1008,1009) or s%50==0 or time.time()-self.note>50:
            self.progress(row);self.note=time.time();self.cfile.flush()
        if s in (1,17,32,48,80,1000,1009) or s%1000==0:
            self.checkpoint('stage' if s in BOUND else 'interval')
            self.progress(row)
    self.finish()
def main():
    gate=lock('train')
    assert os.environ['ARM']=='P29' and 'PASS ZERO NO COMMIT' in (J/'logs/wire.log').read_text()
    if (J/'proof/final.json').exists():return
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:(J/'STOP').touch())
    t=Train()
    try:t.note=time.time();t.run()
    finally:
        try:t.sync()
        finally:t.io.shutdown();t.ep.close();t.cfile.close();t.env.close()
if __name__=='__main__':main()
