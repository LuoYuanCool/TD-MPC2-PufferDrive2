"""Pilot22. D20 base with isolated actor-axis and representation interventions."""
from extra20 import *
from torch.func import functional_call
def host(x):return x.detach().cpu().tolist()
def axis_loss(mu,y):
    return F.binary_cross_entropy_with_logits(2*mu,(y+1)*.5,reduction='none')
def derivative():
    u=torch.tensor([-50.,-10.,0.,10.,50.],device='cuda',requires_grad=True)
    y=torch.tensor([.83,-.47,.29,.91,-.2],device='cuda')
    l=axis_loss(u,y)
    d=torch.autograd.grad(l.sum(),u)[0]
    assert torch.isfinite(l).all() and torch.allclose(d,u.tanh()-y,atol=2e-7)
    return dict(u=host(u),target=host(y),d=host(d),loss=host(l))
def delta(a,b):return float((vector(a)-vector(b)).norm())

class Extra(Extra):
    def __init__(self,learner,replay,saved,out):
        name=os.environ['ARM']
        assert os.environ['MODE']=='D'
        self.id=name.replace('check','') if name not in ('Twin','Split') else 'UE'
        self.u=self.id in ('U','UE')
        self.e=self.id in ('E','UE')
        self.test=name not in ('F','E','U','UE')
        assert self.id in ('Old','F','U','E','UE')
        if saved['gradient_updates']==100000:
            st=saved['extra20'];assert st['arm']=='D' and st['last']==99961 and not st['q'] and not st['rows']
            saved['extra20']=dict(st,arm=name,bytes=0,packet=str(root/'bulk/D20/pairs/99000.pt'))
        super().__init__(learner,replay,saved,out)
        self.net=self.ag.model
        self.encmod=self.net._encoder['state']
        self.names=[n for n,p in self.encmod.named_parameters() if p.requires_grad]
        assert all(a is b for a,b in zip(self.enc,[v for v in self.encmod.parameters() if v.requires_grad],strict=True))
        assert self.pi[-2].shape==(4,512)
        if name!='Old':self.exclude.update(json.loads((root/'split.json').read_text())['initial'])
        self.pending=saved['extra20'].get('pending22',[])
        self.tracefile=self.dest/'data/steps.bin'
        self.steps=self.tracefile.open('ab+')
        n=(self.k-100000)*32
        assert self.steps.tell()>=n
        if self.steps.tell()>n:
            self.steps.seek(n);self.tracefile.with_suffix(f'.rollback{time.time_ns()}').write_bytes(self.steps.read());self.steps.truncate(n)
        self.captured=learner._wm_update_captured
        self.live=False
        print('P22',self.id,self.u,self.e,derivative(),flush=True)

    def state(self):
        self.steps.flush()
        return dict(super().state(),pending22=self.pending)
    def read_packet(self):
        super().read_packet()
        v=torch.load(self.packet,mmap=True,map_location='cpu',weights_only=False)
        if self.e:
            self.guards=v['guards']
            assert all(p['verified'] and p['k']==v['k'] and p['sha']==v['sha'] and p['m'] not in self.exclude for p in self.guards)
            t=lambda a:torch.as_tensor(a,device=self.ag.device)
            self.ex=t(np.concatenate([g['x'] for g in self.guards]+[v['bg']]))
            if self.guards:
                self.ey,self.ed=[t(np.concatenate([g[n] for g in self.guards])) for n in ('a','neg')]
                self.weight=t(np.concatenate([np.full(g['L'],1./(len(self.guards)*g['L']),'f') for g in self.guards]))
            assert len(self.ex)==16+sum(g['L'] for g in self.guards)
        if self.k==100000:
            assert any(p['side']=='rescue' and abs(float(p['teach'][0]-p['bad'][0]))>1e-6 for p in self.plan[0])
    def refresh(self):
        k=self.k
        st={a:b.detach().cpu() for a,b in self.ag.model.state_dict().items() if a.startswith(('_encoder.','_pi.'))}
        if k==100000:
            self.packet=(root/'../pilot_20/bulk/D/pairs/100000.pt' if self.id=='Old' else root/'bulk/Common/pairs/100000.pt')
        else:
            prevsha=json.loads(self.packet.with_suffix('.json').read_text())['sha']
            torch.save(dict(arm=self.arm,k=k,model=st,prev=str(self.packet),prevsha=prevsha),self.dest/'current.pt')
            subprocess.run(['bash','run.sh','worker22.py',self.arm,str(k)],cwd=root,check=True,
                  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=''),timeout=3600)
            self.packet=root/'bulk'/self.arm/'pairs'/f'{k}.pt'
        self.read_packet()
        assert self.info['sha']==digest(st)
        self.count.update(runs=self.info['runs'],extra=self.info['extra'],sim_steps=self.info['steps'])
        self.used.clear();assert not self.rows
        print('COLLECT',self.arm,k,self.info['verified'],self.info['rescue'],self.info['seconds'],self.info['sha'][:16],flush=True)
    def prepare_keep(self,k):
        super().prepare_keep(k)
        if self.e:
            self.row['old_enc_removed']=self.row.pop('enc_violate',0.)
            for key in ['enc_zero','enc_applied','enc_effect']:self.row.pop(key,None)
            self.eshadow=None
            torch._foreach_zero_(self.eb);self.clear_enc=False
            self.ecopy=Shadow(self.ag.optim,self.enc)
            self.owner._wm_update_captured=self.direct
            self.live=True
    def direct(self,*args):
        return self.owner._update_world_model_only(*args,None,False)
    def before(self,k,batch):
        self.live=False
        self.sample=None
        super().before(k,batch)
        if k%1000==0:
            assert self.shadow and float(norm(self.buf))>0
            self.sample=dict(step=k+1,batch=[v.detach().cpu().clone() for v in batch if torch.is_tensor(v)],task=self.shadow.p,tm=self.shadow.state,imagine=self.owner.imagination_rng.clone(),rng=torch.cuda.get_rng_state(),pid=dict(self.owner.pid.readings))
        if len(self.row)>1:self.row.update(experiment_id=self.id,enable_u=self.u,enable_e=self.e,mode=self.mode)
    def merge(self,optim,args,kwargs):
        # Dynamic protection is only executed on an ordinary FP32 update. All other steps use the inherited graph.
        if self.live:self.preview(optim)
        super().merge(optim,args,kwargs)

    def readenc(self,p):
        # Match the trainable leaf attributes in FP32 even under no_grad. Only candidate clones enter here.
        values=[v if v.requires_grad else v.detach().requires_grad_(True) for v in p]
        z=functional_call(self.encmod,dict(zip(self.names,values,strict=True)),(self.ex,))
        return self.net._pi(z)[:,:2]
    def real(self):return self.net._pi(self.net.encode(self.ex,None))[:,:2].tanh()
    @torch.no_grad()
    def preview(self,optim):
        assert not torch.cuda.is_current_stream_capturing()
        assert not float(norm(self.eb))
        g=[p.grad for p in self.enc]
        q=self.ecopy
        a0=self.real()
        p=q.calc(g)[0]
        no=self.readenc(p).tanh()
        self.enone=p
        self.eexpected=no
        self.a0=a0;self.an=no
        r=self.row['protect']=dict(n=len(no)-16,a0=host(a0),no=host(no),g=float(norm(g)),active=0,prop=0,take=0.,reason='no_evidence',maps=[p['m'] for p in self.guards],tests=[])
        bg=(no[-16:]-a0[-16:]).abs().mean(0);r['bg']=host(bg)
        if not self.guards:return
        orig=(a0[:-16]-self.ey).abs()
        error=(no[:-16]-self.ey).abs()
        mask=(error>.05)&(error>orig+1e-6)
        self.mask=mask
        r.update(active=int(mask.sum()),reason='safe',axes=host(mask),target=host(self.ey),d=host(self.ed),lengths=[p['L'] for p in self.guards])
        if not bool(mask.any()):return
        self.ew=self.weight[:,None]*mask.float()
        self.ew=self.ew/self.ew.sum()
        score=float((error*self.ew).sum())
        r.update(before=score,reason='zero')
        with torch.enable_grad():
            v=[a.detach().requires_grad_() for a in p]
            u,s=self.readenc(v)[:-16].unbind(1)
            loss=torch.stack([axis_loss(u,self.ey[:,0]),F.smooth_l1_loss(s.tanh(),self.ey[:,1],reduction='none',beta=.05)],1)
            h=list(torch.autograd.grad((loss*self.ew).sum(),v))
        r.update(h=float(norm(h)))
        if not r['h']:return
        r.update(prop=1,reason='rejected')
        for scale in [1.,.5]:
            h0=torch._foreach_mul(h,scale)
            scale0=(.05*norm(g)/norm(h).clamp_min(1e-10)).clamp(max=1.)
            capped=torch._foreach_mul(h0,scale0)
            # Mirror the inherited prehook down to the final FP32 rounding at the cap.
            merged=(.05*norm(g)/norm(capped).clamp_min(1e-10)).clamp(max=1.)
            if self.k==102016:
                oldp=q.calc(torch._foreach_add(g,capped))[0]
                olda=self.readenc(oldp).tanh()
            p1=q.calc(torch._foreach_add(g,torch._foreach_mul(capped,merged)))[0]
            a=self.readenc(p1).tanh()
            if self.k==102016:
                print('RECHECK22',self.k+1,scale,float(merged),float((a-olda).abs().max()),flush=True)
            new=float(((a[:-16]-self.ey).abs()*self.ew).sum())
            nb=(a[-16:]-a0[-16:]).abs().mean(0)
            ok=bool(torch.isfinite(a).all() and new<score-1e-6 and (nb<=bg*1.05+1.e-6).all())
            r['tests'].append(dict(scale=scale,score=new,bg=host(nb),accept=ok))
            if ok:
                # Base merge caps once. For half strength halve the already limited gradient.
                torch._foreach_copy_(self.eb,capped)
                self.clear_enc=True;self.eexpected=a
                r.update(take=scale,reason='accepted',limiter=float(scale0))
                break
    @torch.no_grad()
    def finish_e(self,k):
        r=self.row['protect'];q=self.ecopy
        v=torch._foreach_mul(self.eb,self.escale)
        eff,noise,move=q.measure(torch._foreach_add(self.eorig,v),self.eorig,k+1,allow_noop=True)
        a=self.real()
        r.update(wm=host(self.wm),actor=host(a),impact=eff,noise=noise,move=move,applied=float(norm(v)),maxdiff=float((self.wm-self.eexpected).abs().max()))
        if k==102016 or r['maxdiff']>2e-6:
            print('CHECK22',k+1,r['maxdiff'],float(self.escale),r['applied'],r['g'],flush=True)
        assert r['maxdiff']<=2e-6 and r['applied']<=.05001*r['g']+1e-9, (k+1,r['maxdiff'],r['applied'],r['g'])
        if not r['take']:assert eff==0
        if r['active']:
            def score(x):return float(((x[:-16]-self.ey).abs()*self.ew).sum())
            r.update(post=score(self.wm),end=score(a))
            if r['take']:assert r['post']<r['before'] and eff>0
        if r['take']:
            self.row['enc_effect']=eff
        if self.sample is not None:self.sample.update(encoder=q.p,em=q.state,eg=self.eorig,ev=v,ex=self.ex,pi0=self.pi0)
        self.ecopy=None
    @torch.enable_grad()
    def policy(self,optim,args,kwargs):
        self.basepi=norm([p.grad for p in self.pi]).detach()
        if self.live:
            with torch.no_grad():self.wm=self.real()
            if self.sample is not None:self.pi0=[a.detach().clone() for a in self.pi]
        if self.keep is None and self.rescue is None:return
        g=[p.grad for p in self.pi]
        self.pg=[v.detach().clone() for v in g]
        b=norm(g);parts={}
        if self.rescue is not None:
            x,target=self.rescue
            with torch.no_grad():self.z=self.net.encode(x,None)
            raw=self.net._pi(self.z)
            self.raw=raw.detach()
            mu=raw[:,:2].tanh()
            self.rescue_before=mu.detach()
            errs=F.smooth_l1_loss(mu,target,beta=.05,reduction='none')
            ux=axis_loss(raw[:,0],target[:,0]).mean()
            uy=errs[:,1].mean()
            old=errs[:,0].mean()
            loss=.5*(ux+uy) if self.u else F.smooth_l1_loss(mu,target,beta=.05)
            def split(l):
                v=torch.autograd.grad(l,[raw]+self.pi,retain_graph=True)
                return host(v[0][0]),[t*.5 for t in v[1:]]
            dx,gx=split(ux);dy,gy=split(uy);do,go=split(old)
            assert all(not bool(v[-2][2:].any() or v[-1][2:].any()) for v in [gx,gy,go])
            assert abs(dx[0]-float(self.rescue_before[0,0]-target[0,0]))<=2.e-7
            self.sep=(gx,gy,go)
            parts['rescue']=(loss,.10)
            p=next(p for p in self.plan[self.k%1000//64] if p['side']=='rescue')
            self.row['axis']=dict(m=p['m'],id=p['id'],first=self.used[p['id']]==1,conditional=p['t']>p['entry'],raw=host(raw[0]),a=host(mu[0]),target=host(target[0]),du=dx[0],ds=dy[1],old=do[0],
                gx=float(norm(gx)),gy=float(norm(gy)),go=float(norm(go)),hx=float(norm(gx[:-2])),hy=float(norm(gy[:-2])),cos=cos(gx,gy),hcos=cos(gx[:-2],gy[:-2]))
            self.row.update(rescue_loss=float(loss.detach()),teacher_dist=float((mu.detach()-target).norm()))
        if self.keep is not None:
            x,a,d=self.keep;mu=actor(self.ag,x)
            self.keep_mid=mu.detach()
            loss=keep_loss(mu,a,d)
            self.row.update(pi_violate=float(loss.detach()))
            if self.row['pi_violate']:parts['pi']=(loss,.05)
        if not parts:return
        self.pshadow=Shadow(optim,self.pi)
        self.parts={}
        with torch.no_grad():self.row.update(pi_base=checked(b))
        for side,(loss,ratio) in parts.items():
            h=list(torch.autograd.grad(loss,self.pi))
            if side=='rescue' and self.u:
                combined=torch._foreach_add(gx,gy)
                assert delta(combined,h)<=2e-5*max(1.,float(norm(h)))
                h=combined
            factor=(ratio*b/norm(h).clamp_min(1e-10)).clamp(max=1.)
            applied=torch._foreach_mul(h,factor)
            if side=='rescue':self.uf=factor
            if not float(norm(applied)):
                why=saturation(self.rescue_before,self.rescue[1]) if side=='rescue' else saturation(self.keep_mid,a,d)
                self.row.update({side+'_zero':why,side+'_applied':0.,side+'_effect':0.})
                continue
            self.parts[side]=applied
            self.row[side+'_applied']=checked(norm(applied))
            with torch.no_grad():torch._foreach_add_(g,applied)
        self.pfull=[v.detach().clone() for v in g]

    @torch.no_grad()
    def audit_u(self,k):
        r=self.row['axis'];q=self.pshadow;gx,gy,go=self.sep
        z=self.z
        def predict(params):
            return functional_call(self.net._pi,dict(zip((n for n,_ in self.net._pi.named_parameters()),params,strict=True)),(z,))[0]
        now=self.net._pi(z)[0];actual=now[:2].tanh()
        r.update(factor=float(self.uf),raw_after=host(now),after=host(actual),
            m0=float(norm([x['exp_avg'] for x in q.state])),m1=float(norm([q.optim.state[p]['exp_avg'] for p in q.params])))
        def ablate(js,fixed,tag):
            f=self.uf if fixed else (.1*norm(self.pg)/norm(js).clamp_min(1.e-10)).clamp(max=1.)
            h=torch._foreach_add(self.pg,torch._foreach_mul(js,f))
            if 'pi' in self.parts:torch._foreach_add_(h,self.parts['pi'])
            v,mm,vv=q.calc(h)
            u=predict(v);a=u[:2].tanh()
            eff,noise,move=q.measure(self.pfull,h,k+1,allow_noop=True)
            r[tag]=dict(impact=eff,noise=noise,move=move,grad=delta(self.pfull,h),m=delta([q.optim.state[p]['exp_avg'] for p in q.params],mm),
                      raw=host(u),a=host(a),scale=float(f))
        for f,t in [(True,'fixed'),(False,'recap')]:
            ablate(gy,f,t)
            ablate(torch._foreach_add(go,gy),f,'old_'+t)
        if self.u and abs(r['du'])>.1 and not r['old']:assert r['fixed']['impact']>0 and r['gx']>0
        if self.u and k==100000:assert abs(r['du'])>1e-6 and r['fixed']['impact'] and r['old_fixed']['impact']
        self.pending.append((k+1,r['id'],self.rescue[0].cpu(),r['target']))
        if self.sample is not None:self.sample.update(pi=q.p,pm=q.state,pg=self.pg,pfull=self.pfull,sep=self.sep,z=z,target=self.rescue[1])
    @torch.no_grad()
    def effects(self,k):
        if self.live:self.finish_e(k)
        super().effects(k)
        if self.rescue is not None:self.audit_u(k)
        if self.shadow and 'ce_g' in self.row:
            off=torch._foreach_add(self.base,torch._foreach_mul(self.rb,self.scale))
            eff,n,_=self.shadow.measure(self.total,off,k+1)
            self.row.update(ce_effect=eff,ce_noise=n)
        if self.sample is not None:
            self.sample.update(base=self.base,ce=self.buf,rk=torch._foreach_mul(self.rb,self.scale),full=self.total,task_after=vector(self.params),row=self.row)
            d=root/'bulk'/self.arm/'replay22';d.mkdir(exist_ok=True,parents=True)
            torch.save(self.sample,d/f'{k+1}.pt')
            self.sample=None
            print('FIRST_CYCLE',k+1,self.row['ce_effect'],self.row['impact'],self.row.get('axis',{}).get('fixed',{}).get('impact'),self.row.get('protect',{}).get('reason'),flush=True)
    @torch.no_grad()
    def after(self,k,stats):
        import struct
        if self.live:self.owner._wm_update_captured=self.captured
        due=[q for q in self.pending if k+1-q[0] in (64,1000)]
        if due:
            out=[]
            for t,sid,x,y in due:
                v=self.net._pi(self.net.encode(x.to(self.ag.device),None))[0]
                out.append(dict(start=t,id=sid,lag=k+1-t,target=y,raw=host(v),a=host(v[:2].tanh())))
            self.row['follow']=out
            self.pending=[q for q in self.pending if k+1-q[0]<1000]
            self.row.update(experiment_id=self.id,enable_u=self.u,enable_e=self.e,mode=self.mode)
        if len(self.row)>1:
            self.row.update(eager_e=self.live,wm_lr=self.ag.optim.param_groups[0]['lr'])
        ag=self.ag
        self.steps.write(struct.pack('<IIIIffff',k+1,int(ag.optim.state[self.params[0]]['step']),int(ag.pi_optim.state[self.pi[0]]['step']),int(self.seq),
            ag.optim.param_groups[0]['lr'],ag.pi_optim.param_groups[0]['lr'],float(stats['grad_norm']),float(self.basepi)))
        super().after(k,stats)

    def commit(self,k):
        from audit22 import slot,axisok
        rs=self.rows
        slot(k-1000,self.id,rs)
        if self.u:assert any(axisok(r['axis']) for r in rs if 'axis' in r)
        if self.e:
            if (k-1000)>100000:
                last=json.loads((self.dest/'data'/f'{k-2000}.json').read_text())['rows']
                check=[r['protect'] for r in rs+last if 'protect' in r]
                if not any(p['take'] for p in check):
                    print('REVIEW2',k,len(check),Counter(p['reason'] for p in check),sum(p['active'] for p in check),max(p['maxdiff'] for p in check),max(max(p['bg']) for p in check),flush=True)
        super().commit(k)
        if k%10000==0:
            records=[r for j in range(k-10000,k,1000) for r in json.loads((self.dest/'data'/f'{j}.json').read_text())['rows']]
            if self.u:
                u=[r['axis'] for r in records if 'axis' in r and axisok(r['axis'])]
                assert len(u)>=40 and len({a['m'] for a in u})>=5
                assert any(abs(a['a'][0]-a['target'][0])>abs(a['after'][0]-a['target'][0])+1.e-6 for a in u)
            if self.e:
                q=[r['protect'] for r in records if 'protect' in r]
                assert len(q)==625
                if any(p['active'] for p in q):assert any(p['impact'] and p['post']<p['before'] for p in q)
