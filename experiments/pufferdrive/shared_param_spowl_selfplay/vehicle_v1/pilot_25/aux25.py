"""Pilot25. Original task, RL and sparse retention, separate control rule."""
from torch.func import functional_call
from base25 import policy_state,det,rd,get,sha,HOME,WORK,ARM,root
import rule25
import torch,os,json,time
import numpy as np
from collections import Counter,deque
from pathlib import Path
from torch.nn import functional as F


def load(p):
    return torch.load(p,map_location='cpu',weights_only=False)
def vector(xs):
    return torch.cat([g.detach().flatten() for g in xs])
def norm(xs):
    return torch.stack([t.norm() for t in xs]).norm()
def features(ag,x,real,a,b0):
    with torch.no_grad():
        z=ag.model.encode(real if b0 else x,None)
        if not b0:
            for j in range(3):z=ag.model.next(z,a[:,j],None)
    return z
def values(ag,z,a,label):
    logits=ag.predictions(z,a,'task_values')
    remain=(90*z[:,-1:]).round()
    allowed=(ag.bins<remain)|(ag.bins>=90)
    assert bool(allowed.gather(1,label[:,None]).all()) and bool((remain>0).all())
    logp=logits.masked_fill(~allowed,-torch.inf).log_softmax(-1)
    ce=-logp.gather(2,label[None,:,None].expand(5,-1,1)).mean(0).squeeze(-1)
    tail=(logp.exp().mean(0)[:,:90]*ag.goal_weights).sum(-1)
    return ce,tail
def from_windows(ag,records,b0=False):
    counts=Counter(r[0] for r in records)
    xs=[];rs=[];acts=[];ys=[];ws=[]
    for mid,uid,windows in records:
        for version,x,r,a,label,plan in windows:
            xs.append(x);rs.append(r);acts.append(a);ys.append(label)
            ws.append(1/(len(counts)*counts[mid]*len(windows)))
    x,r,a,y,w=[v.to(ag.device) for v in (torch.stack(xs),torch.stack(rs),torch.stack(acts),torch.tensor(ys),torch.tensor(ws))]
    z=features(ag,x,r,a,b0)
    ce,_=values(ag,z,a[:,3],y)
    return w@ce

import subprocess,hashlib,math
import audit20
from proof import Shadow,checked,cos
def write(path,obj):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(obj,allow_nan=False))
    t.replace(path)
def digest(st):
    h=hashlib.sha256()
    for a in sorted(st):h.update(np.ascontiguousarray(st[a].numpy()).tobytes())
    return h.hexdigest()

def schedule(pairs,k):
    # Place the shorter side at even intervals. The larger side fills all remaining slots first.
    sides=[[p for p in pairs if p['side']==s] for s in ('rescue','break')]
    sides.sort(key=len)
    small,big=sides
    assert len(pairs)>=4 and 1<=len(small)<=len(big)<=4
    ix=[i*16//(4*len(small)) for i in range(4*len(small))]
    other=[i for i in range(16) if i not in ix]
    extra=4*len(big)-len(other)
    other=sorted(other+[ix[i*len(ix)//extra] for i in range(extra)])
    plan=[[] for _ in range(16)]
    for slots,pool in [(ix,small),(other,big)]:
        for j,i in enumerate(slots):plan[i].append(pool[j%len(pool)])
    assert all(plan)
    return plan

def rank(ag,p):
    x=torch.as_tensor(p['x'],device=ag.device)
    with torch.no_grad():
        z=ag.model.encode(x[-1:],None)
        if len(x)==4:
            v=ag.model.encode(x[:1],None)
            for a in torch.as_tensor(p['prefix'][-3:],device=ag.device):
                v=ag.model.next(v,a[None],None)
            z=torch.cat([z,v])
    n=len(z);a=torch.as_tensor(np.stack([p['good'],p['bad']]),device=ag.device)
    z=z.repeat_interleave(2,0)
    logits=ag.predictions(z,a.repeat(n,1),'task_values')
    remain=(90*z[:,-1:]).round()
    assert logits.shape==(5,2*n,93) and bool((remain>p['R1']).all())
    logp=logits.masked_fill(~((ag.bins<remain)|(ag.bins>=90)),-torch.inf).log_softmax(-1)
    goal=torch.logsumexp(logp[:,:,:90],(0,2))
    fail=torch.logsumexp(logp[:,:,90:],(0,2))
    scores=(goal-fail).view(n,2)
    return F.softplus(scores[:,1]-scores[:,0]).mean(),scores.detach()

def actor(ag,x,enc=False):
    with torch.set_grad_enabled(enc):
        z=ag.model.encode(x,None)
    return det(ag.model,z)

def saturation(mu,a,d=None):
    # A nonzero loss with all active coordinates on the FP32 tanh boundary is observable.
    v=mu.detach().requires_grad_(True)
    with torch.enable_grad():
        loss=keep_loss(v,a,d) if d is not None else F.smooth_l1_loss(v,a,beta=.05)
        deriv=torch.autograd.grad(loss,v)[0]
    if not bool((deriv!=0).any()):return 'matched'
    assert bool((v.detach().abs()[deriv!=0]==1).all()),'unexpected zero gradient on nonsaturated action'
    return 'tanh_saturation'

def keep_loss(mu,a,d):
    r=d.norm(dim=1)
    margin=((mu-a)*d).sum(1)/r.clamp_min(1e-6)-.25*r
    drift=((mu-a).abs()-.05).relu().square().mean(1)
    return torch.where(r>0,margin.relu().square(),drift).mean()

class Extra:
    def __init__(self,learner,replay,saved,out):
        self.ag=ag=learner.agent
        self.owner=learner;self.arm=os.environ['ARM'];self.mode=os.getenv('MODE',self.arm)
        self.enabled=self.mode!='Off';self.ranked=self.mode in ('B','C','D')
        self.out=out;self.dest=root
        self.k=saved['gradient_updates'];st=saved['extra20'];assert st['k']==self.k
        self.q=deque(st['q']);self.count=Counter(st.get('count',{}));self.rows=st.get('rows',[])
        self.rng=np.random.default_rng(20261223)
        self.log=self.dest/'data'/'events.jsonl'
        self.last=st['last'];self.packet=None;self.used=Counter(st.get('uses',{}));self.log_n=st.get('bytes',0)
        self.replayed=False
        split=json.loads((root/'split.json').read_text())
        self.exclude=set(range(10000))-set(rd(root/'rosters/legal.json')['train'])
        self.last25=st.get('last25',100000)
        assert self.arm==ARM and self.mode=='D' and self.k>=100000
        if self.k==100000:
            assert st['arm']=='D' and st['last']==99961 and not st['q'] and not st['rows']
            self.log_n=0;self.log.touch(exist_ok=True)
            st=dict(st,arm=self.arm,packet=str(HOME/'history/archive99.pt'))
        assert all(r[0] not in self.exclude for r in self.q)
        if self.k:
            self.rng.bit_generator.state=st['rng']
            self.packet=Path(st['packet']) if self.enabled else None
            if self.k%1000 and self.enabled:self.read_packet()
            if st['arm']!=self.arm:
                assert st['arm']=='D' and self.arm=='C' and not self.count['keep_changed']
            assert self.log.stat().st_size>=self.log_n
            with self.log.open('r+b') as f:
                if self.log.stat().st_size>self.log_n:
                    f.seek(self.log_n)
                    self.log.with_name('rollback-'+str(time.time_ns())+'.jsonl').write_bytes(f.read())
                    f.truncate(self.log_n)
        elif self.enabled:
            init=load(root/'initial.pt')
            for i in self.rng.permutation(len(init['rows'])):
                u=init['rows'][i];T=u['T'];y=u['y']
                assert u['mid'] not in self.exclude
                if T>3:
                    self.q.append((u['mid'],-100000-int(i),[(0,u['x'][0].clone(),u['x'][3].clone(),u['a'][:4].clone(),T-4 if y==0 else y+89,0)]))
            self.count.update(initial=len(self.q),initial_steps=init['steps'])
        if not self.k and self.log.exists():self.log.rename(self.log.with_name('rollback-'+str(time.time_ns())+'.jsonl'))
        self.file=self.log.open('a',buffering=1)
        self.params=list(ag.model.task_values.parameters())
        self.enc=[p for p in ag.model._encoder.parameters() if p.requires_grad]
        self.pi=list(learner.pi_params)
        assert all(a is b for a,b in zip(self.params,ag.optim.param_groups[-1]['params'],strict=True))
        assert all(a is b for a,b in zip(self.pi,ag.pi_optim.param_groups[0]['params'],strict=True))
        self.coef=ag.cfg.value_coef*.1
        self.buf,self.rb,self.base,self.total=[[torch.zeros_like(p) for p in self.params] for _ in range(4)]
        self.eb,self.eorig=[[torch.zeros_like(p) for p in self.enc] for _ in range(2)]
        self.scale=torch.zeros((),device=ag.device)
        self.escale=torch.zeros_like(self.scale)
        self.ema=torch.tensor(float(st.get('ema',0)),device=ag.device)
        self.seq=torch.tensor(self.k,device=ag.device,dtype=torch.long)
        self.witness=torch.zeros_like(self.scale)
        self.clear_ce=self.clear_rank=self.clear_enc=False
        replay.extra=self
        ag.optim.register_step_pre_hook(self.merge)
        if self.mode in ('C','D'):ag.pi_optim.register_step_pre_hook(self.policy)
        rule25.init(self)
        ag.pi_optim.register_step_post_hook(self.commit25)
        print('P25',self.arm,self.mode,out,self.k,dict(self.count),'groups',
              [(len(g['params']),g['lr'],g['capturable'],g['eps']) for g in ag.optim.param_groups],flush=True)

    def state(self):
        self.file.flush()
        return dict(q=list(self.q),rng=self.rng.bit_generator.state,count=dict(self.count),k=self.k,bytes=self.file.tell(),
              arm=self.arm,mode=self.mode,packet=str(self.packet) if self.packet else None,uses=dict(self.used),ema=float(self.ema),
              last25=self.last25,last=self.last,rows=self.rows,cursor=self.k%1000,budget=self.count['runs'],memory='packet.mem',pairs='packet.pairs')

    def read_packet(self):
        p=torch.load(self.packet,map_location='cpu',mmap=True,weights_only=False)
        assert p['k']==self.k//1000*1000 and len({r['m'] for r in p['pairs']})>=4
        assert all(r['m'] not in self.exclude and r['verified'] and r['sha']==p['sha'] for r in p['pairs'])
        self.mem=p['mem'];self.info=p['info'];self.plan=schedule(p['pairs'],self.k)
        self.ce=p['ce']
        assert self.info['ce_branches']==sum(map(len,self.ce))
        meta=self.meta=rd(self.packet.with_suffix('.done.json'))
        seqpath=self.packet.with_suffix('.seq.pt')
        assert p['version25']==meta['version'] and meta['batch_hash']==sha(seqpath)
        self.seqdata=get(seqpath)
        assert not set(self.mem)&self.exclude
        assert all(m not in self.exclude for ids in self.seqdata['plan'] for m in ids)
        assert all(t[0] not in self.exclude for group in self.ce for t in group)
        self.bg=torch.as_tensor(p['bg'],device=self.ag.device)
    def refresh(self):
        k=self.k
        st=policy_state(self.ag.model.state_dict(),True)
        self.packet=root/f'fast/pairs/{k}.pt'
        if not self.packet.with_suffix('.done.json').exists():
            subprocess.run(['bash','cmd25.sh',WORK,'worker25.py',str(k)],cwd=HOME,check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=''),timeout=1800)
        self.read_packet()
        assert self.meta['version']==digest(st)
        self.count.update(runs=self.info['runs'],extra=self.info['extra'],sim_steps=self.info['steps'])
        self.used.clear();assert not self.rows
        print('COLLECT',self.arm,k,self.info['verified'],self.info['rescue'],self.info['seconds'],self.info['sha'][:16],flush=True)

    def enqueue(self,td,row,flags):
        if not self.enabled:return
        mid=int(td['map_id'][0])
        if mid in self.exclude:
            self.count['heldout']+=1;return
        x,a,labels,_,_,uid=row
        n=len(a)-3
        if n<=0:self.count['early']+=1;return
        ticks=td['collection_world_step'];windows=[]
        for chunk in np.array_split(np.arange(n),min(4,n)):
            t=int(self.rng.choice(chunk));v=int(ticks[t+3])-10000
            assert int(ticks[t+4])==v+10016 and v>=0
            if flags is not None and ((flags[t+1:len(a)+1]&8)!=0).any():
                self.count['filtered_plan']+=1;continue
            windows.append((v,x[t].clone(),x[t+3].clone(),a[t:t+4].clone(),int(labels[t+3]),0))
        if windows:
            self.q.append((mid,uid,windows))
            self.count.update(clean=len(windows),trajectories=1)

    @torch.no_grad()
    def merge(self,optim,args,kwargs):
        # All operands have fixed addresses and are device tensors even during graph replay.
        g=[p.grad for p in self.params]
        torch._foreach_copy_(self.base,g)
        b=norm(g);r=norm(self.rb)
        self.ema.copy_(torch.where(self.seq==0,b,.95*self.ema+.05*b))
        self.scale.copy_(torch.where((r>1e-10)&(self.ema>1e-10),(.2*self.ema/r.clamp_min(1e-10)).clamp(max=10),0.))
        torch._foreach_add_(g,self.buf)
        torch._foreach_add_(g,torch._foreach_mul(self.rb,self.scale))
        torch._foreach_copy_(self.total,g)
        if self.mode=='D':
            eg=[p.grad for p in self.enc]
            torch._foreach_copy_(self.eorig,eg)
            self.escale.copy_((.05*norm(eg)/norm(self.eb).clamp_min(1e-10)).clamp(max=1.))
            torch._foreach_add_(eg,torch._foreach_mul(self.eb,self.escale))
        self.witness.copy_(self.buf[0].flatten()[0])
        self.seq.add_(1)
    def ordinary(self,k):
        jobs=[];ages=[];womd=[]
        for _ in range(min(16,len(self.q))):
            mid,uid,w=self.q.popleft()
            good=[r for r in w if k-r[0]<=2000]
            self.count['expired']+=len(w)-len(good)
            if good:jobs.append((mid,uid,good))
        # Each uniform trajectory is used once. Keep map siblings together.
        ix=k%1000
        if ix%8==0:
            for group in self.ce[ix//8::125]:womd.extend(group)
        if jobs or womd:
            allrows=jobs+womd
            ages=[k-r[0] for _,_,ws in allrows for r in ws]
            assert min(ages)>=0 and max(ages)<=2000 and not any(r[-1] for _,_,ws in allrows for r in ws)
            loss=sum(from_windows(self.ag,x) for x in (jobs,womd) if x)
            g=list(torch.autograd.grad(self.coef*loss,self.params))
            gn=norm(g);factor=(self.ag.cfg.grad_clip_norm/(gn+1e-6)).clamp(max=1.)
            torch._foreach_copy_(self.buf,g);torch._foreach_mul_(self.buf,factor)
            self.row.update(ce_g=checked(gn*factor),ce_loss=float(loss.detach()),ce_clip=float(factor),ce_maps=[x[0] for x in allrows],
                min_age=min(ages),max_age=max(ages),planned=0,womd=len(womd),windows=len(ages))
            self.count.update(ce=1,windows=len(ages),womd=len(womd))
            self.clear_ce=True
        elif self.clear_ce:
            torch._foreach_zero_(self.buf);self.clear_ce=False
            self.row.update(empty=True)

    def prepare_rank(self,k):
        pairs=self.plan[(k%1000)//64]
        self.row.update(k=k//1000*1000,ids=[p['id'] for p in pairs],sha=self.info['sha'])
        self.used.update(self.row['ids']);assert max(self.used.values())<=4
        torch._foreach_zero_(self.rb)
        for p in pairs:
            loss,scores=rank(self.ag,p)
            g=list(torch.autograd.grad(loss*.5,self.params))
            d=p['side']
            self.row.update({d+'_loss':float(loss.detach()),d+'_score':scores.tolist(),'g_'+d:checked(norm(g))})
            torch._foreach_add_(self.rb,g)
        self.shadow=Shadow(self.ag.optim,self.params)
        self.clear_rank=True

    def prepare_keep(self,k):
        used=set(self.row.get('ce_maps',[]))
        available=[m for m,r in self.mem.items() if k-r['k']<=8000]
        if not available:return
        ids=[m for m in available if m not in used] or available
        g=np.random.default_rng(2026122500+k)
        ids=g.choice(ids,min(len(ids),4),replace=False).tolist()
        self.keep=tuple(torch.tensor(np.concatenate([self.mem[m][f] for m in ids]),device=self.ag.device) for f in ('x','a','neg'))
        x,a,d=self.keep
        self.row.update(keep_n=len(ids),keep_maps=ids,keep_age=[k-self.mem[m]['k'] for m in ids],directed=int((d.norm(dim=1)>0).sum()))
        # autograd.grad has only encoder leaves here, while the policy Jacobian w.r.t. z stays live.
        mu=actor(self.ag,x,True)
        self.keep_before=mu.detach()
        loss=keep_loss(mu,a,d)
        self.row.update(enc_violate=float(loss.detach()))
        self.count.update(checks=1)
        if self.row['enc_violate']:
            grads=list(torch.autograd.grad(loss,self.enc))
            torch._foreach_copy_(self.eb,grads)
            if float(norm(grads))==0:
                self.row.update(enc_zero=saturation(mu,a,d),enc_applied=0.,enc_effect=0.)
            else:self.eshadow=Shadow(self.ag.optim,self.enc)
            self.clear_enc=True

    def before(self,k,batch):
        assert self.k==k
        self.row=dict(step=k+1)
        self.keep=self.rescue=self.shadow=self.eshadow=self.pshadow=None
        if not k:
            self.entry=vector(self.params)
            self.original=[v.detach().cpu().clone() for v in batch if torch.is_tensor(v)]
        if not self.enabled:return
        if k%1000==0:self.refresh()
        self.ordinary(k)
        if self.ranked and k%1000%64==0:self.prepare_rank(k)
        elif self.clear_rank:torch._foreach_zero_(self.rb);self.clear_rank=False
        if self.clear_enc:torch._foreach_zero_(self.eb);self.clear_enc=False
        if self.mode=='D' and k%16==0:self.prepare_keep(k)
        if k==100000:
            from train_optim import check_equal
            pre=get(HOME/'history/Fpre.pt')
            sample=dict(step=k+1,batch=[v.detach().cpu().clone() for v in batch if torch.is_tensor(v)],task=self.shadow.p,tm=self.shadow.state,imagine=self.owner.imagination_rng.clone(),rng=torch.cuda.get_rng_state(),pid=dict(self.owner.pid.readings))
            for field,v in sample.items():check_equal(v,pre[field],field)
            self.row.update(F_input=list(sample))
        if k%16==0:
            self.row.update(slot25=True)
            rule25.prepare(self,k)
        if self.b or k%16==0:
            with torch.no_grad():
                self.z=rule25.encode(self)
                self.pre=rule25.view(self,vector(self.pi))
        self.old=vector(self.pi)
        self.done25=False
        self.witness.fill_(float('nan'))

    @torch.enable_grad()
    def policy(self,optim,args,kwargs):
        k=self.k
        if k%16:return
        g=[p.grad for p in self.pi]
        assert not any(t is None for t in g)
        sh=self.sh=Shadow(optim,self.pi)
        b=norm(g);r=self.row
        r.update(pi_base=float(b),seq_version=self.meta['version'])
        if k==100000:
            from train_optim import check_equal
            pre=get(HOME/'history/Fpre.pt')
            check_equal(sh.p[:10],pre['pi'],'pi')
            check_equal(sh.state[:10],pre['pm'],'pm')
            assert not any(sh.state[10:])
            assert self.row['ids']==pre['row']['ids'] and self.row['sha']==pre['row']['sha']
            for key,v in dict(base=self.base,rk=torch._foreach_mul(self.rb,self.scale),full=self.total,ce=self.buf,task_after=vector(self.params)).items():
                if torch.equal(vector(v if isinstance(v,(tuple,list)) else [v]).cpu(),vector(pre[key] if isinstance(pre[key],(tuple,list)) else [pre[key]]).cpu()):r['match_'+key]=True
                else:r['match_'+key]=False
            r['base_pi_delta']=float((vector(g[:10]).cpu()-vector(pre['pg'])).norm())
            assert (self.out/'logs/samples.jsonl').read_text().splitlines()[0]==(root/'evidence/Fsamples.jsonl').read_text().splitlines()[0]
        self.baseg=[a.clone() for a in g]
        self.kg=None
        if self.keep is not None:
            x,a,d=self.keep;mu=actor(self.ag,x)
            self.keep_mid=mu.detach()
            loss=keep_loss(mu,a,d)
            r.update(pi_violate=float(loss.detach()))
            if r['pi_violate']:
                h=list(torch.autograd.grad(loss,self.pi))
                self.kg=torch._foreach_mul(h,(.05*b/norm(h).clamp_min(1e-10)).clamp(max=1.))
                r['pi_applied']=float(norm(self.kg))
                torch._foreach_add_(g,self.kg)
        off=self.off25=[a.clone() for a in g]
        self.z=rule25.encode(self)
        if not self.b:rule25.ordinary(self,b)
        self.full25=[a.clone() for a in g]
    @torch.no_grad()
    def commit25(self,optim,args,kwargs):
        assert not self.done25
        if self.b and self.k%16:self.z=rule25.encode(self)
        rule25.tick(self,optim)
        self.done25=True
    def effects(self,k):
        r=self.row
        if self.eshadow:
            v=torch._foreach_mul(self.eb,self.escale)
            r.update(enc_applied=checked(norm(v)),enc_base=checked(norm(self.eorig)))
            effect,noise,move=self.eshadow.measure(torch._foreach_add(self.eorig,v),self.eorig,k+1,allow_noop=True)
            r.update(enc_effect=effect,enc_noise=noise,enc_move=move)
            if not effect:r["enc_zero"]="fp32_no_displacement"
        if self.keep is not None:
            mu=actor(self.ag,self.keep[0])
            r.update(encoder_shift=float((self.keep_mid-self.keep_before).norm()),pi_shift=float((mu-self.keep_mid).norm()))
            if r.get('enc_effect',0)>0 or r.get('pi_effect',0)>0:
                if not self.count['keep_changed']:self.count['keep_first']=k+1
                self.count.update(keep_changed=1)
        if self.shadow:
            rk=torch._foreach_mul(self.rb,self.scale)
            off=torch._foreach_add(self.base,self.buf)
            assert all(torch.equal(x,y) for x,y in zip(self.total,torch._foreach_add(off,rk)))
            effect,noise,move=self.shadow.measure(self.total,off,k+1)
            g=checked(norm(rk));ema=checked(self.ema)
            r.update(raw_rank=checked(norm(self.rb)),applied=g,base=checked(norm(self.base)),ema=ema,ratio=g/ema,
                scale=float(self.scale),total=checked(norm(self.total)),cos=cos(self.base,rk),impact=effect,noise=noise,adam_move=move,
                adam=int(self.ag.optim.state[self.params[0]]['step']),pi_adam=int(self.ag.pi_optim.state[self.pi[0]]['step']),
                stage=self.out.name,lr=self.ag.optim.param_groups[-1]['lr'],pi_lr=self.ag.pi_optim.param_groups[0]['lr'],
                pid=float(self.owner.pid.readings['lambda_eff']))
            for side in ('rescue','break'):
                if 'g_'+side in r:r['g_'+side]*=float(self.scale)
            audit20.accepted(r,{p['id']:p for p in self.info['pairs']})
            assert self.last is None or k+1-self.last<=128
            self.last=k+1;self.count.update(ranking=1)
            if not k:self.off=vector(self.shadow.calc(off)[0])
    def commit(self,k):
        start=k-1000;path=self.dest/'data'/f'{start}.json'
        c=audit20.cycle(start,self.rows,self.info,'B')
        plan=[r for r in self.rows if 'slot25' in r]
        assert [r['step'] for r in plan]==list(range(start+1+(-start)%16,k+1,16))
        eff=[r for r in plan if r['effective']]
        c.update(plan=len(plan),effective=len(eff),actions=sum(r['act_effective'] for r in plan),guard=sum(r['guard'] for r in self.rows),plan_maps=len(set(m for r in plan for m in r['teacher'])),zero=sum(r['alpha']==0 for r in self.rows),assist=sum(r['assist']>0 for r in plan))
        assert len(self.rows)==1000 and c['guard']==1000*int(self.b)
        reasons=[]
        if c['zero']>200:reasons.append('guard rejected over 20pct')
        if len(eff)*2<len(plan):reasons.append('low independent change')
        if c['assist']==0:reasons.append('no assistance')
        if max(r['gap'] for r in plan)>=64:reasons.append('gap')
        c['review']=reasons
        print('P25',k,'slots/effect/actions/maps',c['plan'],c['effective'],c['actions'],c['plan_maps'],flush=True)
        if self.mode!='A' and c['last']!=self.last:raise ValueError('progress desynchronized')
        result=dict(packet=str(self.packet.relative_to(root)),audit=c,rows=self.rows,count=dict(self.count))
        if path.exists() and path.read_text()!=json.dumps(result,allow_nan=False):
            path.rename(path.with_name('rollback-'+str(time.time_ns())+'.json'))
        write(path,result)
        self.rows=[]
        print('AUDIT',self.arm,k,len(c['steps']),c['actor'],c['checks'],c['keep_enc'],c['keep_pi'],c['graph'],flush=True)
        if k%10000==0:
            group=[json.loads((self.dest/'data'/f'{q}.json').read_text())['audit'] for q in range(k-10000,k,1000)]
            metrics=audit20.summary(group)
            write(self.dest/'data'/f'summary{k}.json',metrics)
            print('SUMMARY',metrics,flush=True)

    @torch.no_grad()
    def after(self,k,stats):
        self.k=k+1;r=self.row
        assert self.done25 and r['adam_step']==k+1 and r['guard']==int(self.b)
        if k+1-self.last25==64:print('CHECK_GAP',k+1,flush=True)
        if self.enabled and len(r)>1:
            assert int(self.seq)==k+1 and torch.equal(self.witness,self.buf[0].flatten()[0]),'missed merge'
            r.update(merge=int(self.seq),graph=self.owner._wm_update_captured.graph is not None and self.owner.task_diag is None,
                     original=float(stats['grad_norm']),clip=min(1.,self.ag.cfg.grad_clip_norm/(1e-6+float(stats['grad_norm']))))
            if r.get('empty'):
                assert not bool(norm(self.buf)) and (self.shadow or all(torch.equal(a,b) for a,b in zip(self.base,self.total)))
            self.effects(k)
            for channel in ('pi','enc','rescue'):
                if channel+'_zero' in r:self.count[channel+'_zero_'+r[channel+'_zero']]+=1
            if k==100000:
                write(root/'evidence/first.json',r)
                print('100001',r['aux_dp'],r['aux_da'],r['alpha'],flush=True)
            self.rows.append(r)
            self.file.write(json.dumps(r,allow_nan=False)+'\n')
        if not k:
            opt=self.ag.optim.state
            s=dict(entry=self.entry,batch=self.original,raw=vector(self.base),total=vector(self.total),after=vector(self.params),
                   m=vector([opt[p]['exp_avg'] for p in self.params]),v=vector([opt[p]['exp_avg_sq'] for p in self.params]),
                   grad=vector(self.buf),rank=vector(self.rb)*self.scale,reference=getattr(self,'off',None),
                   diag=r,rng=torch.cuda.get_rng_state(),imagine=self.owner.imagination_rng,model=self.ag.model.state_dict())
            torch.save(s,self.dest/'update1.pt')
            del self.entry,self.original
            print('FIRST',self.arm,r,flush=True)
        if self.enabled and not self.k%1000:self.commit(self.k)
