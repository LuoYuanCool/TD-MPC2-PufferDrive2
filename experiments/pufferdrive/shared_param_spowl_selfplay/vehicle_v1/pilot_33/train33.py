"""One training chain, one writer. Only local arm states are admissible."""
from loss33 import *
from pilot_model import policy_actions
from bank33 import Packet,Ordinary,empty
import train_marks
train_marks.OLD_WORLD=10000+D_END
from train_optim import check_equal
import signal,csv,shutil,tempfile
from collections import Counter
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
BOUND=(100000,D_END,300000,310000,330000,350000)
LOGS='steps.jsonl samples.jsonl episodes.jsonl enroll.jsonl collection.jsonl feedback.jsonl committed.csv packets.jsonl holdout.jsonl follow.jsonl warnings.jsonl summary.jsonl'.split()
FIELDS='step packet_start aux_due aux_entered wm_commit pi_commit main3 entropy_calls stage lr cursor valid world_loss actor_loss lam event new_n old_n resp_n pairs_n seg_n ag wg'.split()
TERMS='A_new A_seg A_old A_resp E_new E_old E_resp F_full F_level F_scene'.split()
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
def signature(t,batch):
    def stamp(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return dict(k=t.k,run=RUN,packet=t.bank.sha,actor=digest(t.pi),imagination=stamp(t.lr.imagination_rng),
        cpu=stamp(torch.get_rng_state()),gpu=stamp(torch.cuda.get_rng_state()),data=[stamp(x) for x in batch if torch.is_tensor(x)])
class Train:
 def __init__(self,mode,runid,sandbox=None):
    self.sandbox=sandbox
    self.t0=time.time()
    self.pending=[];self.io=ThreadPoolExecutor(max_workers=1);self.writing=None
    last=C/'latest.json'
    assert runid==RUN and mode in ('scratch','resume')
    init=json.loads((J/'proof/zero.json').read_text())
    assert init['run']==RUN and init['optimizer_states']==[0,0] and sha(C/'zero.pt')==init['sha']
    if mode=='resume':
        assert last.is_file() and not last.is_symlink()
        ck=json.loads(last.read_text())
    else:
        assert not last.exists() and not (C/'full_1.pt').exists()
        ck=dict(k=0,run=RUN,sha=init['sha'],file='zero.pt')
    assert ck['run']==RUN and Path(ck['file']).name==ck['file'] and not (C/ck['file']).is_symlink()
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
    if mode=='resume':assert st['origin']==sha(J/'proof/zero.json')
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
    # Build against pristine slots before restoring live, possibly respawned, vehicles.
    self.col=Collector(env) if k<D_END else MarkedCollector(env,rep.capacity,st['replay']['total_rows'])
    assert (st['flags'] is not None)==(k>=D_END)
    env.restore(st['env']);self.col.restore(st['col']);rep.restore(st['replay'])
    rep.extra=self.ordinary
    self.planner=None
    if k>=D_END:
        self.col.restore_assignment(st['flags'])
        self.planner=Planner(ag,self.lr.online.read)
    self.ema=None if st['ema'] is None else {n:p.to(ag.device) for n,p in st['ema'].items()}
    self.world=st['world']
    self.prepared=k==0 and st['batch'] is not None
    assert self.world==10000+16*((k+15)//16+int(self.prepared))
    self.data=st['batch']
    assert (self.data is not None)==bool(k%16 or self.prepared)
    if self.data is not None:self.data=self.data.to(rep._storage_device)
    self.bank=Packet(k//1000*1000,self.mem) if k%1000 or self.prepared else None
    if self.bank:assert st['packet']['sha']==self.bank.sha
    self.steps=st.get('steps',dict(base_applied=0,entropy_calls=0,main3=0,wm_commit=0,pi_commit=0,aux_due=0,aux_entered=0))
    self.period=st.get('period',Counter())
    self.ep_pos=st.get('ep_pos',0)
    assert self.steps['base_applied']==k
    assert k==int(ag.model.actor_update_count)==self.lr.pid.total['n']==rd.updates
    assert digest(self.pi)==st['actor']
    assert self.lr.pid.total['n']==rep.counts['updates']
    check_equal(ag.optim.state_dict(),st['optim']);check_equal(ag.pi_optim.state_dict(),st['pi_optim'])
    check_equal(self.lr.state_dict(),st['learner']);check_equal(rd.state_dict(),st['readout'])
    if sandbox is None:restore_logs(st['offsets'])
    logs=(J/'logs') if sandbox is None else sandbox
    self.ep=(logs/'episodes.jsonl').open('a')
    self.cfile=(logs/'committed.csv').open('a',newline='')
    self.writer=csv.DictWriter(self.cfile,fieldnames=FIELDS,extrasaction='ignore')
    if not k and not self.prepared:self.writer.writeheader()
    base.restore_rng(st['rng'])
    self.anchor=st.get('anchor')
    if k>=1000 and (k%10000==0 or k==D_END):self.anchor=dict(k=k,file=ck['file'],sha=ck['sha'],rows=self.rep.total_rows)
    self.boot=k;self.bt=time.time()
    self.step.after=k+48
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
    z=self.period
    for key in list(self.steps)+['ag','wg','probe','seg_n','new_n','old_n','resp_n','pairs_n','joint','h1','h3',
                                    'new_axis0','new_axis1','old_axis0','old_axis1','ordinary','raw_ce']:
        z[key]+=row.get(key,0)
    for key in ['sat_long','sat_turn','entropy','valid','lam','world_loss','actor_loss']:
        z['sum_'+key]+=row[key]
    if row['aux_entered']:
        for key in TERMS:
            if key+'_raw' in row:
                z[key+'_nonempty']+=1
                for x in ('raw','effective','written','clipped'):
                    z[key+'_'+x+'_steps']+=int(row[key+'_'+x]>0)
                z[key+'_ratio_sum']+=row[key+'_ratio']
                z[key+'_negative']+=int(row[key+'_cos']<0 and row[key+'_effective']>0)
                if key+'_parameter' in row:
                    z[key+'_probe_step']=row['step']
                    for y in ('parameter','long','turn')+(('latent',) if key[0]=='F' else ()):
                        z[key+'_probe_'+y]=row[key+'_'+y]
            if key in row['why']:z[key+'_'+row['why'][key]]+=1
    if row['step'] in (1,2,9,16,17,49,50,57,1000,1001,1008,1009,100001,D_END,D_END+1,300001,310001,330001,349993,350000) or row['step']==self.boot+1:
        atom(J/f"proof/step_{row['step']}.json",row,True)
 @torch.no_grad()
 def diagnostic(self):
    b=self.bank
    if not b.test:return
    ag=self.ag;m=ag.model
    data=pairdata(b.test,ag.device)
    root,controls,real,ok=data
    pred,y=dynamics(m,data)
    real_act=mu(m,y).tanh();pred_act=mu(m,pred).tanh()
    def read(z,p):return mu(m,torch.cat([p,z[...,4:]],-1)).tanh()
    implicit=read(y[:,1],y[:,0,:,:4])-real_act[:,0]
    physical=read(y[:,0],y[:,1,:,:4])-real_act[:,0]
    scene=read(pred[:,1],y[:,0,:,:4])-read(pred[:,0],y[:,0,:,:4])
    delta=pred_act[:,1]-pred_act[:,0]
    actual=real_act[:,1]-real_act[:,0]
    err=(pred_act-real_act).abs().mean(1)
    z=m.encode(root,None)[:,None].expand(-1,2,-1)
    scores=[];alive=torch.ones_like(z[...,:1]);score=0
    for i in range(3):
        a=controls[:,:,i];_,e=self.lr.online.read(z,a)
        score=score+alive*e[...,1:2]
        z=m.next(z,a,None)
        alive=alive*e[...,:1]*ag.before_deadline(z)
        if i!=1:
            tail=task_scores(ag,z,mu(m,z).tanh())[1]
            scores.append((score+alive*tail).squeeze(-1))
    for i,r in enumerate(b.test):
        for h,lag in enumerate([1,3]):
            if not r['ok'][h]:continue
            log('holdout.jsonl',dict(k=self.k,h=lag,m=r['m'],track=r['track'],axis=r['axis'],ids=r['ids'],root=r['t'],
                y=r['y'],score=scores[h][i].tolist(),actual=actual[i,h].tolist(),pred=delta[i,h].tolist(),
                absolute=err[i,h].tolist(),implicit=implicit[i,h].tolist(),physical=physical[i,h].tolist(),scene=scene[i,h].tolist()))
 def report(self):
    z=self.period;self.ep.flush()
    with (J/'logs/episodes.jsonl').open('rb') as f:
        f.seek(self.ep_pos)
        while line:=f.readline():
            e=json.loads(line)
            if e['world_steps']>self.k+10000:break
            self.ep_pos=f.tell()
            y='incident' if e['collision_steps'] or e['offroad_steps'] else 'ok' if e['success'] else 'timeout'
            z[y]+=1;z['vehicles']+=1
    assert all(z[tag]==1000 for tag in ('wm_commit','pi_commit','main3','base_applied','entropy_calls'))
    assert z['aux_due']==z['aux_entered']==125 and z['probe']==1
    for key in ('incident','timeout','ok'):z.setdefault(key,0)
    prior=self.mem.setdefault('streak',Counter())
    for name in TERMS:
        n=z[name+'_nonempty']
        empty=not n
        lost=z[name+'_raw_steps']>0 and not z[name+'_written_steps']
        prior[name]=prior[name]+1 if empty or lost else 0
        if prior[name]>=2:
            log('warnings.jsonl',dict(k=self.k,term=name,packets=prior[name],no_samples=empty,missing_gradient=lost))
            if lost:raise RuntimeError(('auxiliary gradient missing in two packets',name))
    self.diagnostic()
    log('summary.jsonl',dict(k=self.k,when=time.time(),planned=125,valid_raw=self.bank.meta['base_ok'],**self.bank.finish(),**z))
    self.period=Counter()
 def drain(self):
    if not self.pending:return
    # Export scalar GPU metrics between bounded checkpoints.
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
    assert k==self.steps['base_applied']==self.steps['wm_commit']==self.steps['pi_commit']==self.steps['main3']==self.steps['entropy_calls']
    assert self.steps['aux_due']==self.steps['aux_entered']==(k+7)//8
    assert self.world==10000+16*((k+15)//16+int(self.prepared)) and (k%16 or self.prepared or not (self.rep.queue or self.rep.full))
    assert all(int(v['step'])==k for opt in (ag.optim,ag.pi_optim) for v in opt.state.values())
    status('train',k,'checkpoint',reason=reason,totals=self.steps)
    old=json.loads((C/'latest.json').read_text()) if (C/'latest.json').exists() else dict(seq=0)
    seq=old['seq']+1
    name=f'full_{k}.pt' if k in BOUND or k in (0,1,16,48,64,1000) else f'roll_{seq%2}.pt'
    data=self.data.cpu() if k%16 or self.prepared else None
    state=dict(run=RUN,k=k,origin=sha(J/'proof/zero.json'),src={f.name:sha(f) for f in HOME.glob('*.py')},version=(k//1000)*1000,global_cursor=k%16,world=self.world,batch=data,spec=self.spec,
       actor=digest(self.pi),model=ag.model.state_dict(),optim=ag.optim.state_dict(),pi_optim=ag.pi_optim.state_dict(),
       scale=ag.scale.state_dict(),learner=self.lr.state_dict(),readout=self.lr.online.state_dict(),replay=self.rep.save_state(),
       env=self.env.save(),col=self.col.save(),flags=self.col.assignment_state() if self.planner else None,ema=self.ema,
       offsets=offsets(),rng=base.rng_state(),baseline=self.baseline,ordinary=self.ordinary,memory=self.mem,steps=self.steps,period=self.period,ep_pos=self.ep_pos,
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
    if k%10000 and k not in (1,16,48,64,1000) and reason=='interval':
        return None
    self.sync()
    if k and (k in (1000,D_END) or not k%10000):self.anchor=dict(k=k,file=name,sha=meta['sha'],rows=self.rep.total_rows)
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
    if k==D_END:
        assert self.world==train_marks.OLD_WORLD and not k%16 and self.planner is None
        assert self.col.tick==self.world and self.bank.k==226000
        self.col=MarkedCollector(self.env,self.rep.capacity,self.rep.total_rows,current=self.col)
        self.planner=Planner(self.ag,self.lr.online.read)
    if k==330000:
        self.ag.pi_optim.param_groups[0]['lr']=1.e-4
        self.ema={n:p.detach().clone() for n,p in self.pi.named_parameters()}
    if k in BOUND:
        atom(J/f'proof/stage_{k}.json',dict(k=k,actor=digest(self.pi),stage=stage(k),next_stage=stage(k+1) if k<350000 else None,world=self.world,planner=self.planner is not None,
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
        ck=json.loads((C/'latest.json').read_text()),pending={str(k):len(v) for k,v in self.mem['search']['due'].items()},steps=self.steps,committed=sha(J/'logs/committed.csv'))
    atom(J/'proof/final.json',final,True);status('train',350000,'trained',totals=self.steps)
 def run(self):
    while self.k<350000:
        k=self.k;s=k+1
        if (J/'STOP').exists():
            if k>self.boot:self.checkpoint('user_stop')
            status('train',k,'stopped');return
        if k%1000==0 and not self.prepared:
            self.bank=Packet(k,self.mem,self.pi)
            if k==0:atom(J/'proof/zero_packet.json',dict(run=RUN,k=0,sha=self.bank.sha,actor=digest(self.pi)),True)
        if k%16==0 and not self.prepared:
            try:self.collect()
            except Exception:
                # The simulator may have partly committed a life. Preserve the actual learned weights for recovery checks.
                atom(J/f'proof/collection_error_{k}.pt',dict(k=k,actor=digest(self.pi),model=self.ag.model.state_dict(),optim=self.ag.optim.state_dict(),pi_optim=self.ag.pi_optim.state_dict()))
                raise
        self.prepared=False
        j=tick(s).batch_cursor
        assert j==k%16
        outcome=self.rep.pop_outcome(self.world,16-j)
        batch=self.rep._prepare_batch(self.data[j])
        if s==1:
            check=signature(self,batch)
            path=J/'proof/input_1.json'
            if path.exists():assert json.loads(path.read_text())==check
            else:
                atom(path,check,True)
                atom(J/'proof/input_1.pt',dict(run=RUN,batch=batch,outcome=outcome,rng=base.rng_state(),imagination=self.lr.imagination_rng))
        row=self.step.call(s,batch,outcome,self.bank)
        if s==1:
            atom(J/'proof/first.json',dict(batch=check,actor=digest(self.pi),model=digest(self.ag.model),row=row),True)
        self.k=s
        if self.ema is not None:
            with torch.no_grad():torch._foreach_lerp_(list(self.ema.values()),list(self.pi.parameters()),1-2**(-1/2000))
        row=self.push(row)
        if row is None and (s%16==0 or s%50==0 or s%1000==0 or len(self.pending)>=8):row=self.drain()
        if row is None:continue
        if s==16:assert self.steps['aux_entered']==2 and self.steps['pi_commit']==16
        if s==D_END:
            self.transition()
        if s%1000==0:
            self.report();self.transition();self.bank=None
            freeze_actor(self.pi,s)
        if s<=2 or s in (9,16,17,32,33,1000,1001,1008,1009) or s%50==0 or time.time()-self.note>50:
            self.progress(row);self.note=time.time();self.cfile.flush()
        if s in (1,16,48,64,D_END) or s%1000==0:
            self.checkpoint('stage' if s in BOUND else 'interval')
            self.progress(row)
    self.finish()
def main():
    gate=lock('train')
    assert (J/'proof/zero.json').is_file()
    if (J/'proof/final.json').exists() or (J/'STOP').exists():return
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:(J/'STOP').touch())
    t=Train(*sys.argv[1:])
    try:t.note=time.time();t.run()
    finally:
        try:t.sync()
        finally:t.io.shutdown();t.ep.close();t.cfile.close();t.env.close()
if __name__=='__main__':main()
