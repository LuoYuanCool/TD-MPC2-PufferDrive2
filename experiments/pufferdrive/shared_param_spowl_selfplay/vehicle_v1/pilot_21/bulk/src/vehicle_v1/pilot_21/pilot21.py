"""Pilot21 mid-stage hooks. Never update an optimizer twice."""
import os,json,math,subprocess
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from extra20 import Extra as Base,root,norm,vector,digest,Shadow,write,cos
from joint_readout import joint,logits
import audit20
def ischeck(k):
    i=k%1000
    return i%64==0 or (k%16==0 and not (k//1000%2 and i%64==8))
def act(net,x):
    z=net.encode(x,None)
    h=net._pi[1](net._pi[0](z))
    raw=net._pi[2](h)[:,:2]
    return torch.cat((h,torch.ones_like(h[:,:1])),1),raw,raw.tanh()
def npv(t):return t.detach().cpu().numpy().copy()

class Extra(Base):
    def __init__(self,learner,replay,saved,out):
        name=os.environ['ARM']
        self.full=name in ('D','Split','Twin','Dcheck','Formal')
        if saved['gradient_updates']==100000 and name!='Formal':
            assert saved['extra20']['arm']=='D' and saved['extra20']['last']==99961
            saved['extra20']=dict(saved['extra20'],arm=name,bytes=0,packet=str(root/'bulk/D20/pairs/99000.pt'))
        super().__init__(learner,replay,saved,out)
        assert self.mode=='D' and self.ranked
        self.start=0 if name=='Formal' else 100000
        self.actema=saved['extra20'].get('actema')
        self.pending=saved['extra20'].get('pending21')
        self.trace_start=None
        if not self.full:return
        self.mode='C'  # base keeps the rank path; both Pilot20 actor auxiliaries are replaced below
        self.net=self.ag.model;self.lastlayer=self.net._pi[2]
        assert self.lastlayer.weight.shape==(4,512) and self.lastlayer.bias.shape==(4,)
        assert all(x is y for x,y in zip(self.pi[-2:],self.lastlayer.parameters(),strict=True))
        self.hidden=self.pi[:-2]
        self.ag.pi_optim.register_step_post_hook(self.post)
        f=learner.objectives
        def tapped(*args,**kwargs):
            result=f(*args,**kwargs)
            if self.check:
                a=result[3][1]
                def capture(g):
                    self.actiongrad=g.detach().reshape(-1,2).norm(dim=0)
                a.register_hook(capture)
            return result
        learner.objectives=tapped

    def state(self):
        return dict(super().state(),actema=self.actema,pending21=self.pending)
    def read_packet(self):
        super().read_packet()
        if self.full:
            q=torch.load(self.packet,map_location='cpu',weights_only=False,mmap=True)
            self.seg=q['segments'];self.guards=q['guards'];self.bg=q['bg']
            assert all(g['k']==self.k//1000*1000 and g['sha']==q['sha'] and g['autonomous'] and g['verified'] for g in self.guards)
            assert {p['m'] for p in q['pairs'] if p['side']=='rescue'}==set(self.seg)
    def refresh(self):
        k=self.k
        st={a:b.detach().cpu() for a,b in self.ag.model.state_dict().items() if a.startswith(('_encoder.','_pi.'))}
        if self.arm in ('Acheck','Twin','Split','Dcheck'):
            source='Old' if self.arm=='Acheck' else 'D'
            self.packet=root/f'bulk/{source}/pairs/{k}.pt'
        else:
            if k:
                assert self.packet and self.packet.exists()
                prevsha=json.loads(self.packet.with_suffix('.json').read_text())['sha']
                torch.save(dict(arm=self.arm,k=k,model=st,prev=str(self.packet),prevsha=prevsha),self.dest/'current.pt')
                subprocess.run(['bash','run.sh','worker21.py',self.arm,str(k)],cwd=root,check=True,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=''),timeout=1800)
            self.packet=root/'bulk'/(self.arm if k else 'zero')/'pairs'/f'{k}.pt'
        self.read_packet()
        assert self.info['sha']==digest(st)
        self.count.update(runs=self.info['runs'],extra=self.info['extra'],sim_steps=self.info['steps'])
        self.used.clear();assert not self.rows
        print('COLLECT',self.arm,k,self.info['verified'],self.info['rescue'],len(self.info.get('guards',[])),self.info['sha'][:16],flush=True)

    def before(self,k,batch):
        self.check=self.full and ischeck(k)
        self.segment=None;self.actiongrad=None
        super().before(k,batch)
        if self.full:
            if self.check:
                self.select(k)
                self.witness.fill_(float('nan'))
            if self.pending is not None:
                assert self.pending['step']==k
                self.row.update(after_joint=k)
                self.witness.fill_(float('nan'))

    @torch.no_grad()
    def select(self,k):
        if 'g_rescue' in self.row:
            p=next(p for p in self.plan[(k%1000)//64] if p['side']=='rescue')
            self.segment=self.seg[p['m']]
            assert self.segment['id']==p['id'] and self.segment['verified']
            self.rescue=None
        rng=np.random.default_rng(2026122600+k)
        g=[self.guards[j] for j in rng.permutation(len(self.guards))[:64]]
        b=self.bg[rng.choice(len(self.bg),16,replace=False)]
        self.gg=g
        x=([self.segment['x'][0]] if self.segment else [])+[r['x'] for r in g]+list(b)
        self.x=torch.as_tensor(np.stack(x),device=self.ag.device)
        self.m0=act(self.net,self.x)[2]
        self.row.update(joint=True,guards=len(g),guard_ids=[i['m'] for i in g],entries=int(self.segment is not None),
            raw_sha=__import__('hashlib').sha256(self.x.cpu().numpy().tobytes()).hexdigest())

    @torch.enable_grad()
    def policy(self,optim,args,kwargs):
        if not self.full:return super().policy(optim,args,kwargs)
        if not self.check:return
        r=self.row
        with torch.no_grad():
            self.m1=act(self.net,self.x)[2]
            assert self.actiongrad is not None
            self.actema=npv(self.actiongrad) if self.actema is None else .95*self.actema+.05*npv(self.actiongrad)
        if not self.segment:return
        s=self.segment
        x=torch.as_tensor(s['x'],device=self.ag.device);target=torch.as_tensor(s['a'],device=self.ag.device)
        with torch.no_grad():z=self.net.encode(x,None)
        h=self.net._pi[1](self.net._pi[0](z))
        mu=F.linear(h,self.lastlayer.weight[:2].detach(),self.lastlayer.bias[:2].detach()).tanh()
        weights=torch.full((len(x),1),.5/max(1,len(x)-1),device=x.device)
        weights[0]=1. if len(x)==1 else .5
        coeff=1. if s['first']==0 else .25
        loss=(F.smooth_l1_loss(mu,target,beta=.05,reduction='none')*weights).sum()*(coeff/2)
        deriv=torch.autograd.grad(loss,mu)[0]
        ref=torch.as_tensor(self.actema,device=x.device)
        ratio=(.1*ref/deriv.norm(dim=0).clamp_min(1e-10)).clamp(max=1.)
        parts=[torch.autograd.grad(mu[:,i],self.hidden,deriv[:,i]*ratio[i],retain_graph=i==0) for i in range(2)]
        aux=torch._foreach_add(*parts)
        original=[p.grad.detach().clone() for p in self.hidden]
        cap=(.10*norm(original)/norm(aux).clamp_min(1e-10)).clamp(max=1.)
        aux=torch._foreach_mul(aux,cap)
        r.update(segment=s['id'],mid=s['m'],entry=s['l'],exit=s['r'],frames=len(x),independent=s['first']==0,
            seg_weight=coeff,seg_loss=float(loss.detach()),axis_base=ref.tolist(),axis_raw=deriv.norm(dim=0).tolist(),
            axis_applied=(deriv.norm(dim=0)*ratio*cap).tolist(),axis_cos=cos(*parts),hidden_base=float(norm(original)),
            rescue_applied=float(norm(aux)),saturated=int((mu.detach().abs()==1).sum()))
        self.hshadow=Shadow(optim,self.hidden)
        self.orig=original
        with torch.no_grad():torch._foreach_add_([p.grad for p in self.hidden],aux)
        self.hfull=[p.grad.detach().clone() for p in self.hidden]
    @torch.no_grad()
    def post(self,optim,args,kwargs):
        k=self.k+1;r=self.row
        if self.pending is not None:
            w=self.weights()
            d=self.pending
            delta=d['dw'].to(w.device)
            r['retained']=float(1+((w-d['end'].to(w.device))*delta).sum()/delta.square().sum())
            self.pending=None
        if not self.check:return
        if self.segment:
            eff,noise,move=self.hshadow.measure(self.hfull,self.orig,k,allow_noop=True)
            r.update(rescue_effect=eff,rescue_noise=noise,hidden_move=move)
            if not eff:r['rescue_zero']='fp32_no_displacement' if r['rescue_applied'] else 'tanh_saturation'
            self.count.update(rescue_used=int(eff>0),rescue_checks=1)
            off=self.hshadow.calc(self.orig)[0]
            params=dict(zip([n for n,_ in self.net._pi.named_parameters()][:-2],off,strict=True))
            z=self.net.encode(self.x,None)
            alt=torch.func.functional_call(self.net._pi,params,(z,))[:,:2].tanh()
            r['hidden_action_diff']=float((alt-act(self.net,self.x)[2]).norm())
        self.solve(k)

    def weights(self):
        return torch.cat([self.lastlayer.weight[:2],self.lastlayer.bias[:2,None]],1).detach().clone()
    @torch.no_grad()
    def solve(self,k):
        r=self.row;seg=self.segment
        h,u,c=act(self.net,self.x)
        W=self.weights()
        H,U,W0=map(npv,(h,u,W))
        n=int(bool(seg))
        gg=self.gg
        g=np.array([p['good'] for p in gg]).reshape(-1,2)
        bad=np.array([p['bad'] for p in gg]).reshape(-1,2)
        dist=logits(bad)-logits(g);sizes=np.linalg.norm(dist,axis=1)
        valid=np.flatnonzero(sizes>1.e-6)
        direction=dist/np.maximum(sizes[:,None],1.e-6)
        def errors(raw):
            return ((raw[n:n+len(g)]-logits(g))*direction).sum(1)-.25*sizes
        est=errors(U)
        order=valid[np.argsort(-est[valid])]
        pick=order[:16].tolist()
        if len(order)>16:pick+=np.random.default_rng(20260700+k).permutation(order[16:])[:8].tolist()
        idx=np.array(pick,dtype=int)
        bg=np.arange(n+len(g),len(H))
        target=np.empty((0,2));entry=[];invalid=np.zeros(2,bool)
        if n:
            target=seg['a'][:1].copy();entry=[0]
            invalid=((logits(target[0])-U[0])*(target[0]-npv(c[0]))<0)|(np.abs(U[0])>9)
            if invalid.all():entry=[];target=target[:0]
        args=(H,W0,entry,target,n+idx,g[idx],bad[idx],bg)
        coeff=r.get('seg_weight',1.)
        if k==self.start+1 or not (self.dest/'data/first_guard.npz').exists() and len(idx):
            fn='first_guard' if len(idx) else 'first_readout'
            np.savez(self.dest/f'data/{fn}.npz',**dict(zip('HWitpgvb',args)),coeff=coeff,invalid=invalid)
        kwargs=dict(entry_weight=coeff,skip=invalid)
        if not len(entry) and not np.any(est[idx]>0):
            new=off=W0
            m=dict(norm=0.,before=0.,after=0.,guard_max=0.,violations=0,scale=max(1.,float(np.median(np.linalg.norm(H,axis=1)))))
        else:
            new,m=joint(*args,**kwargs)
            off=joint(*args,**kwargs,old_weight=0.)[0] if len(idx) else new
        w=torch.as_tensor(new,dtype=W.dtype,device=W.device)
        delta=w-W
        assert torch.isfinite(w).all() and m['after']<=m['before']+1e-8 and float(delta.norm())*m['scale']<.25001
        scale_rows=self.lastlayer.weight[2:].clone();bias_rows=self.lastlayer.bias[2:].clone()
        if float(delta.norm())>0 and m['after']<m['before']:
            self.lastlayer.weight[:2].copy_(w[:,:-1]);self.lastlayer.bias[:2].copy_(w[:,-1])
        assert torch.equal(self.lastlayer.weight[2:],scale_rows) and torch.equal(self.lastlayer.bias[2:],bias_rows)
        _,raw,f=act(self.net,self.x)
        after=self.weights()
        diff=after-W
        dw=float(diff.norm());da=float((f-c).norm())
        accepted=bool(dw>1.e-9 and da>1.e-8)
        if accepted:self.pending=dict(step=k,dw=diff.cpu(),end=after.cpu())
        raw0=H.astype(float)@np.asarray(off,dtype=np.float32).T
        before=errors(raw0)[idx];final=errors(npv(raw))[idx]
        guard_eff=float(np.linalg.norm(npv(after)-off.astype('f')))
        imp=float(np.maximum(0,before).sum()-np.maximum(0,final).sum())
        r.update(adam_pi=int(self.ag.pi_optim.state[self.lastlayer.weight]['step']),stage=self.out.name,
             selected=pick,old_violations=int((est[idx]>0).sum()),off_violations=int((before>1.e-5).sum()),
             pre_residual=float(np.maximum(est[idx],0).sum()),post_residual=float(np.maximum(final,0).sum()),
             protection_effect=guard_eff,protect_action=float(np.linalg.norm(np.tanh(raw0[n+idx])-np.tanh(H[n+idx].astype(float)@npv(after).T))),
             relief=imp,protect_effective=bool(guard_eff>1e-9 and imp>1e-7),accepted=accepted,readout_change=dw,action_change=da,
             cause='corrected' if accepted else ('saturated' if n and not entry else 'no_active_constraint' if not n and not np.any(est[idx]>0) else 'zero_move'),
             invalid_axes=invalid.tolist(),guard_drift=float((f[-16:]-c[-16:]).abs().max()),solve=m,
             actions=[npv(v).tolist() for v in (self.m0,self.m1,c,f)])
        if n:
            a=torch.as_tensor(seg['a'][0],device=c.device)
            diff0=float((c[0]-a).norm());diff1=float((f[0]-a).norm())
            r.update(distance0=diff0,distance1=diff1,closer=bool(accepted and diff0-diff1>1e-8))
        self.count.update(joint_checks=1,corrections=int(accepted),protected=int(r['protect_effective']))
        if k==self.start+1:
            assert r.get('closer') and r['rescue_effect']>0 and r['hidden_action_diff']>0

    def effects(self,k):
        super().effects(k)
        if self.shadow and k==self.start:
            off=torch._foreach_add(self.base,torch._foreach_mul(self.rb,self.scale))
            self.row['ce_effect']=self.shadow.measure(self.total,off,k+1)[0]
            print('FIRST_EFFECT',self.arm,k+1,{m:self.row.get(m) for m in ('ce_effect','impact','rescue_effect','action_change','distance0','distance1','ids')},flush=True)
    def commit(self,k):
        if self.full:
            from check21 import joint_cycle
            joint_cycle(k-1000,self.rows,self.info,self.start)
        super().commit(k)
        if k%10000==0 and self.full:
            from check21 import decade
            decade([json.loads((self.dest/'data'/f'{i}.json').read_text()) for i in range(k-10000,k,1000)],root)
