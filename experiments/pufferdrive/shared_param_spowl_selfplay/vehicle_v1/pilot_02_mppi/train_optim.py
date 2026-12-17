"""Audit the three inherited Adam schedules. All telemetry is read-only."""
import math
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


def optimizers(agent, online):
    return {'model': agent.optim, 'actor': agent.pi_optim, 'readout': online.opt}


def check_equal(left, right, path='state'):
    if isinstance(left, dict):
        assert left.keys() == right.keys(), (path, left.keys()^right.keys())
        for k, x in left.items():
            check_equal(x, right[k], f'{path}.{k}')
    elif isinstance(left, (list,tuple)):
        assert len(left) == len(right), path
        for k, (x,y) in enumerate(zip(left, right)):
            check_equal(x,y,f'{path}.{k}')
    elif torch.is_tensor(left):
        assert left.shape==right.shape and left.dtype==right.dtype and left.is_meta==right.is_meta, path
        if not left.is_meta:
            torch.testing.assert_close(left.detach().cpu(), right.detach().cpu(), rtol=0,atol=0,equal_nan=True,
                                       msg=lambda m:f'{path} {m}')
    elif isinstance(left, np.ndarray):
        np.testing.assert_equal(left, right, err_msg=path)
    else:
        assert left==right, path


def digest(adam, updates, offline):
    out = {}
    for name, state in adam.items():
        for k, group in enumerate(state['param_groups']):
            ids = group['params']
            values = [state['state'][i] for i in ids]
            lr = float(group['lr'])
            step = updates + (offline if name=='readout' else 0)
            expected = {'readout':1e-3,'actor':3e-4,'model':9e-5 if k==0 else 3e-4}[name]
            assert math.isclose(lr, expected,rel_tol=1e-7), (name,k,lr)
            assert all(int(v['step'])==step for v in values)
            row = dict(lr=lr, tensors=len(ids), elements=sum(v['exp_avg'].numel() for v in values),
                       step=step if ids else None)
            for key in ('exp_avg','exp_avg_sq'):
                norms = [torch.linalg.vector_norm(v[key].detach().cpu().double()).item() for v in values]
                row[key+'_norm'] = math.hypot(*norms)
                assert math.isfinite(row[key+'_norm']) and (not ids or row[key+'_norm']>0)
            out[f'{name}.{k}'] = row
    return out


def audit_restore(agent, online, saved):
    before=dict(model=saved['optimizer'],actor=saved['policy_optimizer'],readout=saved['readout']['optimizer'])
    opts=optimizers(agent,online)
    after={k:v.state_dict() for k,v in opts.items()}
    check_equal(before,after,'Adam')
    check_equal(saved['model'],agent.model.state_dict(),'model/target')
    check_equal(saved['scale'],agent.scale.state_dict(),'scale')
    check_equal(saved['readout'],online.state_dict(),'readout')
    names={id(p):k for modules in (agent.model,online.read) for k,p in modules.named_parameters()}
    params={}
    for kind,opt in opts.items():
        for k,group in enumerate(opt.param_groups):
            params[f'{kind}.{k}']=[names[id(x)] for x in group['params']]
            for x in group['params']:
                assert opt.state[x]['exp_avg'].shape == x.shape == opt.state[x]['exp_avg_sq'].shape
    kw = dict(updates=saved['gradient_updates'], offline=online.info['offline_updates'])
    return dict(parameters=params, before=digest(before,**kw), after=digest(after,**kw),
                scheduler=None, moments_and_counts_exact=True, scale=float(agent.scale.value))


def norm(tensors):
    return torch.stack([x.detach().norm() for x in tensors]).norm() if tensors else None


class Monitor:
    """Capture preclip actor grad norm; the world update already returns its actual norm."""
    def __init__(self,agent,online,history=()):
        self.agent=agent
        self.online=online
        self.opts=optimizers(agent,online)
        self.groups={f'{kind}.{k}':g['params'] for kind,opt in self.opts.items()
                     for k,g in enumerate(opt.param_groups)}
        self.history=list(history)
        self.pending=[]
        self.cut=agent.cfg.grad_clip_norm
        self.first=True
        self.marks={}
        self.before={}

    def flush(self):
        if self.pending:
            self.history.extend(torch.stack(self.pending).cpu().tolist())
            self.pending=[]

    @contextmanager
    def capture(self,record):
        self.actor=None
        self.reader=None
        self.marks={}
        self.before={}
        if record:
            self.before={k:[p.detach().clone() for p in v] for k,v in self.groups.items()}
        original=nn.utils.clip_grad_norm_

        def observe(params,*args,**kwargs):
            actor=isinstance(params,(list,tuple)) and len(params) and params[0] is self.groups['actor.0'][0]
            if record:
                kind='actor.' if actor else 'model.'
                for k,group in self.groups.items():
                    if k.startswith(kind):
                        n=norm([p.grad for p in group if p.grad is not None])
                        self.marks[k]=n
            n=original(params,*args,**kwargs)
            # Last clip call always belongs to pi in the inherited update.
            self.actor=n.detach()
            return n

        def observe_readout(opt,*args):
            ps=[p.grad for g in opt.param_groups for p in g['params'] if p.grad is not None]
            self.reader=norm(ps)
            if record:
                self.marks['readout.0']=self.reader

        h=self.online.opt.register_step_pre_hook(observe_readout)
        try:
            with patch.object(nn.utils,'clip_grad_norm_',observe):
                yield
        finally:
            h.remove()

    def record(self,stats,step,checkpoint):
        row=torch.stack([stats['grad_norm'].detach().reshape(()),self.actor.reshape(()),self.reader.reshape(())])
        self.pending.append(row.clone())
        if len(self.pending)>=256:
            self.flush()
        if not checkpoint:
            return None
        self.flush()
        g=np.asarray(self.history)
        assert np.isfinite(g).all(), 'Non-finite gradient'
        summary = {}
        for i,k in enumerate(('model','actor','readout')):
            summary[k]=dict(n=len(g), grad_norm=float(g[-1,i]), mean=float(g[:,i].mean()),
                p95=float(np.quantile(g[:,i],.95)), maximum=float(g[:,i].max()),
                clipped=int((g[:,i]>self.cut).sum()) if i<2 else None,
                clip_rate=float((g[:,i]>self.cut).mean()) if i<2 else None)
        groups=digest({k:v.state_dict() for k,v in self.opts.items()},step,self.online.info['offline_updates'])
        for k,ps in self.groups.items():
            prev=self.before[k]
            if ps:
                den=norm(prev)
                delta=norm([p.detach()-x for p,x in zip(ps,prev)])
                groups[k]['relative_update']=float(delta/(den+1e-12))
                groups[k]['update_norm']=float(delta)
                groups[k]['preclip_grad_norm']=float(self.marks[k]) if self.marks.get(k) is not None else None
        self.before={}
        if step%10000==0:
            self.history=[]
        return dict(step=step, norm=summary, groups=groups, scale=float(self.agent.scale.value))
