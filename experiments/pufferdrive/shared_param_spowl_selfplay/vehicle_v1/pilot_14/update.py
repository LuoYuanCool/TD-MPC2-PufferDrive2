"""14.2 / 14.3. Run inside pilot_14 with original training modules read-only."""
import argparse, csv, json, os, time
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as vec, clip_grad_norm_
os.environ['P11_WOMD']='0'
import model13, learner12, learner13
from model11 import cv4, cv12_model
from C_v11.readout import OnlineReadout
from learner12 import masked_mean, integrate12

p=argparse.ArgumentParser()
p.add_argument('model',choices=['C300','D300'])
p.add_argument('phase',choices=['smoke','grad','update','F','score'])
p.add_argument('--reps',type=int,nargs='+',default=range(4))
args=p.parse_args()
c=args.model=='C300'
smoke=args.phase=='smoke'
dest=(Path(__file__).resolve().parent/'out')/args.model
if smoke: dest=dest/'smoke'
dest.mkdir(parents=True,exist_ok=True)
base=model13.ROOT/('runs/s1/C' if c else '../pilot_12/runs/s1/D')/'checkpoints'
torch.cuda.set_per_process_memory_fraction(.065)
ag,s=model13.load_model(base/'resume.pt')
dev=ag.device
mdl=ag.model
spec=s['spec']
lib=learner13 if c else learner12
learn=(learner13.Learner13 if c else learner12.Learner12)(ag,s['calibration'],spec,OnlineReadout(s['readout'],dev))
learn.load_state_dict(s['learner'])
lam=learn.pid.readings['lambda_eff']
d_k=learn.pid.readings['d_k']
assert lam==s['pid_readings']['lambda_eff'] and s['gradient_updates']==learn.pid.total['n']==300000
assert torch.equal(learn.imagination_rng,s['learner']['imagination_rng'])
opt=ag.pi_optim
params=learn.pi_params
actor=mdl._pi
initial={k[4:]:v for k,v in s['model'].items() if k.startswith('_pi.')}
assert set(initial)==set(actor.state_dict())
assert [id(x) for x in params]==[id(x) for x in actor.parameters()]
# Only the Actor optimizer steps. Keep train-mode head sampling active.
def train_mode():
    mdl.train()
    mdl.target_task_values.eval()
    mdl.target_cost_values.eval()
def reset():
    actor.load_state_dict(initial)
    opt.load_state_dict(s['policy_optimizer'])
    opt.zero_grad(set_to_none=True)
    for i,param in enumerate(params):
        st=opt.state[param]
        assert int(st['step'])==300000
        for k in ('exp_avg','exp_avg_sq'):
            assert torch.equal(st[k],s['policy_optimizer']['state'][i][k].to(dev))
    assert float(ag.scale.value)==float(s['scale']['value']) and learn.pid.readings['lambda_eff']==lam
    train_mode()
reset()
theta0=vec(params).detach()
rep=(model13.Replay if c else cv12_model.Replay)(ag.cfg,200000,90,'fixed_length',device='cpu')
rep.restore(s['replay'])
cv4.base.restore_rng(s['rng'])
assert rep.latest_world_step<=310000 and rep.total_rows==s['replay']['total_rows']
meta=dict(model=args.model,actor_size=len(theta0),step=s['gradient_updates'],pid=s['pid_readings'],
          scale=float(ag.scale.value),risk_scale=learn.pid.scale,adam=s['policy_optimizer']['param_groups'],
          replay_rows=rep.total_rows,world=s['total_world_steps'],rho=ag.cfg.rho,entropy=ag.cfg.entropy_coef,
          clip=ag.cfg.grad_clip_norm,discount=ag.discount,torch=torch.__version__,gpu=torch.cuda.get_device_name())
print(meta)
if args.phase in ('grad','smoke'):
    (dest/'config.json').write_text(json.dumps(meta,indent=2))
def append(file, rows):
    path=dest/(file+'.csv')
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        if f.tell()==0:w.writeheader()
        w.writerows(rows)
def vgrad(y):
    return vec(torch.autograd.grad(y,params,retain_graph=True)).detach()
def cosine(x,y):
    return (x@y/(x.norm()*y.norm())).clamp(-1,1)
def angle(x,y):
    return torch.rad2deg(torch.acos(cosine(x,y)))
def formal(z,pk):
    (r,p),_,values,local,_=learn.objectives(z,pk,update_scale=False)
    l=learn._lam_buf.fill_(lam).detach().clone()
    d=learn._d_buf.fill_(d_k).detach().clone()
    return -(r+l*(p-d))/(1.+l),values,local
def compute(z,pk,rng,arm):
    # Intercept the native integration exactly once, after evaluating the same stochastic heads.
    pieces={}
    def intervene(steps,start,clean,tail,group):
        steps=list(steps)
        q,g,p=tail()
        u=start.float()
        near=torch.zeros_like(u)
        for h,(r,event,alive) in enumerate(steps):
            near=near+.95**h*u*r
            u=u*(event[...,:1]+event[...,2:3])*alive
        end=.95**3*u*q
        pieces.update(near=near,end=end,qonly=.95**3*u.detach()*q,clean=clean)
        d,t,risk=integrate12(steps,start,clean,lambda:(
            q.detach() if arm=='C1' else q,g.detach() if arm=='E' else g,p),group)
        assert torch.equal(near+end,d)
        if arm=='C2':d=near+end.detach()
        if arm=='D':d=d.detach()
        return d,t,risk
    torch.cuda.set_rng_state(rng,dev)
    with patch.object(lib,'integrate12',intervene):
        score,(d,t,risk),local=formal(z,pk)
    valid,a,info=local[:3]
    def decomposed(sub):
        # Partition the original denominators, never reweight short windows.
        def term(x):
            return (masked_mean(x*sub,valid,(1,2))*learn._rho_pi).mean()/(1+lam)
        return dict(near=term(ag.scale(pieces['near'])),q=term(ag.scale(pieces['end'])),
                    qonly=term(ag.scale(pieces['qonly'])),goal=term(ag.scale(pk[:1,:,6:7]*t)),
                    risk=-lam*masked_mean(risk*sub,valid)/learn.pid.scale/(1+lam),
                    entropy=term(ag.cfg.entropy_coef*info['scaled_entropy']))
    return score,valid,pieces['clean'],decomposed

@torch.no_grad()
def batches(repeat,n):
    # Recreate the same native prefetch size (16 updates per tick).
    reset()
    mdl.eval()
    rng=learn.imagination_rng
    rep.rng.bit_generator.state=s['replay']['rng']
    if repeat:
        seed=1400300+repeat
        rep.rng=np.random.default_rng(seed)
        rng=torch.Generator(device=dev).manual_seed(seed).get_state()
    raw=[]; starts=[]
    original=rep._sample_starts
    def capture(*a):
        v=original(*a)
        starts.append(v.copy())
        return v
    with patch.object(rep,'_sample_starts',capture):
        for _ in range((n+15)//16):
            for td in rep.sample_updates(16,world_step=310000):
                if len(raw)==n:break
                obs,_,_,pk,_=rep._prepare_batch(td)
                z=mdl.encode(obs.to(dev),None)
                raw.append((z,pk.to(dev)))
    ix=np.concatenate([np.concatenate(starts[i:i+2],1) for i in range(0,len(starts),2)])[:n]
    train_mode()
    seq=[]
    # Save RNG states before each complete objective, including local Q, dropout and head draws.
    torch.cuda.set_rng_state(rng,dev)
    for z,pk in raw:
        rng=torch.cuda.get_rng_state(dev)
        with torch.enable_grad():before=formal(z,pk)[0].detach()
        seq.append((z,pk,rng,before))
    tape=dict(indices=ix,rng=torch.stack([a[2] for a in seq]).numpy())
    path=dest/f'stream{repeat}.npz'
    if path.exists():
        with np.load(path) as prior:
            for k,v in tape.items():assert np.array_equal(v,prior[k])
    else:np.savez(path,**tape)
    return seq
def diagnose(i,data):
    z,pk,rng,before=data
    y,v,clean,decomp=compute(z,pk,rng,'B')
    assert torch.equal(y,before)
    total=vgrad(y)
    torch.cuda.set_rng_state(rng,dev)
    ref=formal(z,pk)[0]
    assert torch.equal(y,ref)
    torch.testing.assert_close(vgrad(ref),total,rtol=0,atol=0)
    full={k:vgrad(x) for k,x in decomp(torch.ones_like(clean)).items()}
    post={k:vgrad(x) for k,x in decomp(1-clean).items()}
    assert not post['goal'].count_nonzero() and not post['risk'].count_nonzero()
    pre={k:full[k]-post[k] for k in full}
    opt.zero_grad(set_to_none=True)
    (-y).backward()
    clip_grad_norm_(params,ag.cfg.grad_clip_norm,error_if_nonfinite=True)
    opt.step()
    delta=vec(params).detach()-theta0
    rows=[]; pairs=[]
    for tag,g,sub in [('all',full,v),('pre',pre,v & clean.bool()),('post',post,v & ~clean.bool())]:
        g.update(survival=g['q']-g['qonly'],drive=g['near']+g['q'],task=g['goal']+g['risk'])
        combined=g['drive']+g['task']+g['entropy']
        g['total']=total if tag=='all' else combined
        err=(combined-g['total']).norm()/total.norm()
        assert err<2e-5
        count=int(sub.sum())
        for name,a in g.items():
            rows.append(dict(batch=i,subset=tag,n=count,component=name,norm=float(a.norm()),
                share=float(a.norm()/total.norm()),proj_total=float((a@total)/total.square().sum()),
                cos_adam=float(cosine(a,delta)),dot_adam=float(a@delta),error=float(err)))
        for (k,a),(j,b) in combinations(g.items(),2):
            pairs.append(dict(batch=i,subset=tag,x=k,y=j,dot=float(a@b),cos=float(cosine(a,b)),deg=float(angle(a,b))))
    append('components',rows);append('pairs',pairs)
    reset()
    if i==0:
        for arm in ('C1','C2','D','E'):
            y1=compute(z,pk,rng,arm)[0]
            assert torch.equal(y,y1)
            cut=total-vgrad(y1)
            if arm!='E':
                expected=full[dict(C1='qonly',C2='q',D='drive')[arm]]
                assert (cut-expected).norm()/total.norm()<2e-5
            print('verified',arm,float(cut.norm()))
    print('batch',i,'relative residual',rows[0]['error'],'post',rows[-1]['n'])

def load_heads(state):
    for name in ('task_values','cost_values'):
        getattr(mdl,name).load_state_dict(state[name])
def update(repeat,seq,arm):
    reset()
    if arm=='F':
        corrected=torch.load(dest/'heads.pt',weights_only=True,map_location='cpu')
        original={k:{n:s['model'][k+'.'+n] for n in getattr(mdl,k).state_dict()} for k in corrected}
    # Parameter deltas are kept in fp32 on the server. B directions are shared across comparisons.
    arr=np.lib.format.open_memmap(dest/f'{repeat}_{arm}.npy','w+',dtype='float32',shape=(len(seq),len(theta0)))
    base_delta=np.load(dest/f'{repeat}_B.npy',mmap_mode='r') if arm!='B' else None
    for i,(z,pk,rng,baseline) in enumerate(seq):
        opt.zero_grad(set_to_none=True)
        before=vec(params).detach()
        if arm=='F':load_heads(corrected)
        y,v,_,decomp=compute(z,pk,rng,arm)
        if arm not in ('E','F'):
            parts=decomp(1.)
            task=vgrad(parts['goal']+parts['risk'])
        (-y).backward()
        if arm=='M':
            for x in params:x.grad.zero_()
        pre=clip_grad_norm_(params,ag.cfg.grad_clip_norm,error_if_nonfinite=True)
        g=-vec([x.grad for x in params])
        # Compare the same-step Adam momentum-only direction at the actual pre-update state.
        b1,b2=opt.param_groups[0]['betas']
        eps=opt.param_groups[0]['eps']
        with torch.no_grad():
            hist=vec([-b1*opt.state[x]['exp_avg']/((b2*opt.state[x]['exp_avg_sq']).sqrt()+eps) for x in params])
            a0=actor(z)[...,:2].tanh()
            if arm=='F':load_heads(original)
            torch.cuda.set_rng_state(rng,dev)
            with torch.enable_grad():
                if arm in ('E','F'):
                    score,_,_,reference=compute(z,pk,rng,'B')
                    parts=reference(1.)
                    task=vgrad(parts['goal']+parts['risk'])
                    raw=score.detach()
                else:
                    raw=formal(z,pk)[0].detach()
            if arm!='F':assert torch.equal(y,raw),(i,float(y),float(raw),float(y-raw))
            if i==0:assert torch.equal(raw,baseline)
            opt.step()
            after=vec(params)
            delta=after-before
            arr[i]=delta.cpu().numpy()
            b=delta if arm=='B' else torch.tensor(base_delta[i],device=dev)
            a1=actor(z)[...,:2].tanh()
            torch.cuda.set_rng_state(rng,dev)
            with torch.enable_grad():new=formal(z,pk)[0].detach()
            row=dict(rep=repeat,arm=arm,step=i+1,pre=pre,post=g.norm(),change=delta.norm(),radius=(after-theta0).norm(),
                 angle_B=angle(delta,b),angle_task=angle(delta,task),angle_grad=angle(delta,g),angle_mom=angle(delta,hist),
                 gtask=task.norm(),dot_task=task@delta,action=masked_mean((a1-a0).norm(dim=-1,keepdim=True),v),
                 sat_before=masked_mean((a0.abs()>.95).float().mean(-1,keepdim=True),v),
                 sat=masked_mean((a1.abs()>.95).float().mean(-1,keepdim=True),v),
                 score=raw,newscore=new,improve=new-raw,forward=y,initial=baseline)
            append(f'update_{repeat}_{arm}',[{k:float(x) if torch.is_tensor(x) else x for k,x in row.items()}])
            if i+1 in [1,32]:torch.save(actor.state_dict(),dest/f'{repeat}_{arm}_{i+1}.pt')
    arr.flush()
    assert int(opt.state[params[0]]['step'])==300000+len(seq)
    print('finished',repeat,arm,'radius',float(row['radius']),'elapsed',round(time.monotonic()-start,2))

@torch.no_grad()
def rescore(seq):
    # Fixed 14.2 probes. Restore original uncorrected heads even for F by running in a fresh process.
    a0=[actor(z)[...,:2].tanh() for z,*_ in seq]
    for step in (1,32):
        for repno in args.reps:
            for arm in ('B','C1','C2','D','E','M','F'):
                actor.load_state_dict(torch.load(dest/f'{repno}_{arm}_{step}.pt',weights_only=True,map_location='cpu'))
                rows=[]
                for i,(z,pk,rng,initial_score) in enumerate(seq):
                    torch.cuda.set_rng_state(rng,dev)
                    with torch.enable_grad():
                        value,(_,goal,risk),local=formal(z,pk)
                    v=local[0]
                    a=actor(z)[...,:2].tanh()
                    rows.append(dict(rep=repno,arm=arm,step=step,batch=i,base=float(initial_score),
                          updated=float(value.detach()),gain=float(value.detach()-initial_score),
                          goal=float(masked_mean(goal,v)),risk=float(masked_mean(risk,v)),
                          action=float(masked_mean((a-a0[i]).norm(dim=-1,keepdim=True),v)),
                          sat=float(masked_mean((a.abs()>.95).float().mean(-1,keepdim=True),v))))
                append('fixed_scores',rows)
            print('scored',step,repno)

start=time.monotonic()
for repeat in ([0] if args.phase in ['grad','smoke','score'] else args.reps):
    seq=batches(repeat,2 if smoke else 32)
    if args.phase=='score':
        rescore(seq)
        break
    if args.phase in ['grad','smoke']:
        for i,data in enumerate(seq):diagnose(i,data)
    if args.phase!='grad':
        for arm in (['F'] if args.phase=='F' else ['B','C1','C2','D','E','M']):
            update(repeat,seq,arm)
print('done',args.phase,'seconds',time.monotonic()-start,'peak MB',torch.cuda.max_memory_allocated()/1e6)
