from init26 import *
from actor26 import Actor,raw,edge
from value26 import Value
from bridge26 import Bridge
from samples26 import window
from collect26 import policy_actions,MarkedCollector
from planner26 import Planner
from train_optim import check_equal
from clock26 import plan,stage,EVENTS
from ema04 import BETA
from contextlib import nullcontext
import signal,math
BOUND=(0,100000,300000,310000,330000,350000)
def summary(v):
 if torch.is_tensor(v):return hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
 if isinstance(v,dict):return {a:summary(b) for a,b in v.items()}
 if isinstance(v,np.ndarray):return hashlib.sha256(v.tobytes()).hexdigest()
 if isinstance(v,(tuple,list)):return [summary(a) for a in v]
 return v
def fingerprint(v):return hashlib.sha256(repr(summary(v)).encode()).hexdigest()
def expand(r):
 if 'anchor' not in r:return r
 tag,begin=r.pop('anchor');old=get(root/f'restore/{tag}.pt')['replay']
 assert old['total_rows']==begin and 'anchor' not in old
 end=r['total_rows'];cap=r['capacity'];ix=torch.arange(begin,end)%cap
 for key,a in r['fields'].items():
    b=a.new_empty((min(end,cap),*a.shape[1:]));v=old['fields'][key]
    b[:len(v)].copy_(v);b.index_copy_(0,ix,a);r['fields'][key]=b
 return r
class Session:
 def __init__(self,path,logs):
    self.logs=logs;self.path=path
    base.enforce_strict_fp32(1,label=RUN)
    st=get(path);self.k=k=st['gradient_updates']
    assert st['run']==RUN and st['arm']==ARM and st['contract']==sha(HOME/'contract.json')
    self.cfg,self.env,self.ag,self.rep=setup(k)
    ag=self.ag;rep=self.rep
    self.l=l=Actor(ag,self.cfg,OnlineReadout(st['readout'],ag.device))
    ag.load(st);ag.ec.load_state_dict(st['ec']);ag.scale.load_state_dict(st['scale'])
    ag.optim.load_state_dict(st['optimizer']);ag.pi_optim.load_state_dict(st['policy_optimizer'])
    l.load_state_dict(st['learner'])
    assert l.joint_count==st['joint'] and k==l.pid.total['n']==int(ag.model.actor_update_count)==l.online.updates
    assert st['groups']==groups(ag)
    check_equal(st['model'],ag.model.state_dict());check_equal(st['ec'],ag.ec.state_dict())
    check_equal(st['optimizer'],ag.optim.state_dict());check_equal(st['policy_optimizer'],ag.pi_optim.state_dict())
    self.anchor=st['replay'].get('anchor',(path.stem,st['replay']['total_rows']))
    rep.restore(expand(st['replay']))
    self.warm=st['warm'];self.layout=st['layout']
    self.col=col=Collector(self.env) if k<300000 else MarkedCollector(self.env,rep.capacity,rep.total_rows)
    self.env.restore(st['simulator']);col.restore(st['collector'])
    if k>=300000:col.restore_assignment(st['assignment'])
    self.planner=Planner(ag,l.online.read) if k>=300000 else None
    self.vstep=st['vstep'];self.data=st.get('data')
    if self.data is not None:self.data=self.data.to(rep._storage_device)
    assert self.vstep==625+(k+15)//16 and (self.data is None)==(k%16==0)
    self.samples=None
    self.value=Value(l,rep,k,st.get('value'));self.bridge=Bridge(ag,st.get('bridge'))
    self.aux=dict(ema=torch.zeros(2,device=ag.device),Kfirst=0)
    self.ema=None
    if k:
        self.aux.update(ema=st['aux']['ema'].to(ag.device),Kfirst=st['aux']['Kfirst'])
        if k>=330000:self.ema={n:v.to(ag.device) for n,v in st['ema'].items()}
    self.offsets=st['offsets']
    self.history=st.get('history',dict(n=[],rank=0,counts=Counter()))
    self.packet_version=None;self.cold=True
    if k<350000 and (k%1000 or (root/f'packets/{k}.pt').exists()):self.prepare()
    base.restore_rng(st['rng']);check_equal(base.rng_state(),st['rng'],'rng')
    print('RESTORED',k,rep.total_rows,rep.num_eps,l.which,l.h,self.bridge.version,flush=True)
 def prepare(self):
    k=self.k;b=k//1000*1000
    old=self.samples.data if self.samples else None
    self.samples=window(k,cache=old);self.value.packet(self.samples.p,k)
    self.packet_version=b
    if k==b:assert digest(deploy(self.ag))==self.samples.p['sha']
 def collect(self):
    self.vstep+=1;world=self.vstep*16
    env=self.env;ag=self.ag;rep=self.rep;col=self.col
    if self.planner:
        acts,row=col.step(env,ag,self.planner,rep,self.logs['episodes'],world)
        base.write_jsonl(self.logs['collect'],dict(s=self.k+1,**row))
        for r in col.committed:base.write_jsonl(self.logs['marks'],dict(world=world,**r))
    else:
        active=env.active_mask.astype(bool)
        acts=np.zeros((env.size,env.cap,2),'f')
        acts[active]=policy_actions(ag,env.actor_observations()[active])
        assert np.isfinite(acts).all() and abs(acts).max()<=1
        result=env.step_all_agents(acts,np.ones(env.size,bool))
        col.observe_and_commit(env,acts,result,rep,self.logs['episodes'],world)
    if rep.pending:
        self.l.pid.refresh(rep.pending,self.k+1)
        base.write_jsonl(self.logs['feedback'],dict(**self.l.pid.readings))
    self.data=rep.sample_updates(16,world_step=world)
    self.acts=acts
 def tick(self,probe=False):
    k=self.k;s=k+1;j=k%16
    if self.packet_version!=k//1000*1000:self.prepare()
    if j==0:self.collect()
    l=self.l;ag=self.ag;rep=self.rep;v=self.value;bridge=self.bridge
    outcome=rep.pop_outcome(self.vstep*16,16-j)
    obs,act,rew,packed,task=rep._prepare_batch(self.data[j]);assert task is None and obs.shape==(4,256,1126)
    if probe or edge(s) or self.cold:
        self.test_in=dict(batch=fingerprint([obs,act,rew,packed,outcome]),rng=fingerprint(base.rng_state()),sample=fingerprint(self.data['episode'][j]),
            actions=fingerprint(self.acts if j==0 else self.data['action'][j]),sim=fingerprint(self.env.actor_observations()))
        if s==1 and not probe:
            save(root/'proof/input1.pt',dict(obs=obs,act=act,rew=rew,packed=packed,outcome=outcome,actions=self.acts,identity=self.test_in))
    row=dict(s=s,stage=stage(s),policy=self.samples.p['sha'],world=self.vstep*16)
    torch.compiler.cudagraph_mark_step_begin()
    v.before(k)
    if outcome is not None:l.joint_count+=1
    graph=outcome is None and not edge(s) and s%2000!=0
    with torch.no_grad():prev=raw(ag,bridge.watch).tanh()
    if graph:
        _,stats=l._wm_update_captured(obs,act,rew,packed,task)
    else:_,stats=l._update_world_model_only(obs,act,rew,packed,task,outcome,False)
    row.update(graph=int(graph and l._wm_update_captured.graph is not None),mc=int(outcome is not None),wm_loss=float(stats['total_loss']),wm_grad=float(stats['grad_norm']))
    assert int(v.seq)==s and int(ag.optim.state[v.params[0]]['step'])==s and torch.equal(v.buf[0].flatten()[0],v.witness)
    row['value']=v.after(k)
    with torch.no_grad():
        wm_shift=float((raw(ag,bridge.watch).tanh()-prev).abs().max())
        assert wm_shift==0.,(s,wm_shift)
        row['wm_shift']=wm_shift
        z=ag.model.encode(obs,None)
    rdstat=l.online.update(z,act,packed,rew)
    row['readout']={n:float(t) for n,t in rdstat.items()}
    if (s-1)%64==0:
        event=bridge.fit(rep,s,v.exclude,self.col)
        base.write_jsonl(self.logs['bridge'],event);row['bridge_fit']=True
        if s==1:self.test_in.update(bridge=dict(train=event['train'],watch=event['watch'],maps=len(event['maps']),n=event['unique']))
    assert bridge.version==(s-1)//64*64+1
    batches=self.samples.batch(s,ag.device)
    l.actor(obs,z,packed,s,bridge,batches,self.aux,row)
    assert int(ag.model.actor_update_count)==l.online.updates==l.pid.total['n']==s
    assert all(int(ag.pi_optim.state[g['params'][0]]['step'])==s for g in ag.pi_optim.param_groups)
    row['pid']=dict(l.pid.readings)
    if not math.isfinite(row['wm_loss']+row['wm_grad']+sum(row['readout'].values())):raise FloatingPointError(s)
    self.k=s;self.cold=False
    if j==15:self.data=None
    if s==100000:
        assert l.pid.calibration['step']==s and not l.pid.total['active'];l.which=(True,True)
    if s==300000:
        from collect26 import StampRing
        col=MarkedCollector.__new__(MarkedCollector)
        col.__dict__.update(vars(self.col))
        col.flags=np.zeros((self.env.size,self.env.cap,91),np.uint8)
        col.ring=StampRing(rep.capacity,rep.total_rows)
        col.selected=np.zeros(self.env.size,bool);col.occurrence=np.zeros(self.env.size,np.int64);col.committed=[]
        self.col=col;self.planner=Planner(ag,l.online.read)
    if s>=330000:
        live={'_encoder.'+n:p.detach() for n,p in ag.ec.named_parameters() if p.requires_grad}
        live.update({'_pi.'+n:p.detach() for n,p in ag.model._pi.named_parameters() if p.requires_grad})
        if s==330000:
            ag.pi_optim.param_groups[0]['lr']=1.e-4
            self.ema={n:p.clone() for n,p in live.items()}
        else:
            assert list(self.ema)==list(live)
            torch._foreach_lerp_(list(self.ema.values()),list(live.values()),1.-BETA)
    if edge(s) or probe:
        row['proof']=dict(inputs=self.test_in,ec=digest(ag.ec.state_dict()),pi=digest(ag.model._pi.state_dict()),ew=digest(ag.model._encoder.state_dict()),
          optim=fingerprint(ag.pi_optim.state_dict()),rng=fingerprint(base.rng_state()),imag=fingerprint(l.imagination_rng),M=fingerprint(bridge.state()),
          learning=groups(ag),pid=l.pid.calibration,planning=bool(self.planner),ema=max(0,s-330000))
    return row
