from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
RAW=ROOT/"raw"
OLD=BASE/"diagnostics_tdmpc2_10m"
sys.path.insert(0,str(OLD))
from diagnostic_io import (IDS, SEED, GROUP, DDR, PPO, PPO_WEIGHT, TD_WEIGHT, make_agent, load, np, torch,
                           atomic_json, atomic_csv, read_group, array, ppo, scene_table, flags, clean)
from planner_observer import PlannerObserver
from common import math as tdmath
from torch._inductor.codecache import PyCodeCache


def read(path):
    return json.loads(path.read_text())


def block_inputs(d,t):
    obs=torch.as_tensor(d["obs"][:,t].copy(),device="cuda")
    if t:
        old=d["warm_after"][:,t-1].transpose(1,0,2).copy()
    else:
        old=np.zeros((3,GROUP,2),np.float32)
    return obs,torch.full((GROUP,),t==0,device="cuda"),torch.as_tensor(old,device="cuda"),True


class FinalRound(PlannerObserver):
    def __init__(self,agent,full=False):
        super().__init__(agent)
        self.full=full

    def install(self,inputs):
        super().install(inputs)
        kernels=[v for m in PyCodeCache.modules for k,v in vars(m).items()
                 if k.startswith("triton_poi_fused_clamp_") and k.rsplit("_",1)[1].isdigit()
                 and any("nan_to_num" in key and "sigmoid" in key for key in vars(m))]
        if len(kernels)!=1:raise ValueError("Expected one pinned MPPI kernel")
        kernel=kernels[0];previous=kernel.run
        def observe(*args,**kwargs):
            result=previous(*args,**kwargs)
            if self.active:
                local,elites,bank=args[:3]
                lanes=torch.arange(self.cfg.drive_envs,device=local.device)
                idx=elites[lanes,local]
                p=self.term_logits.sigmoid()
                self.selected_p=p[:,lanes,idx].T.contiguous()
                if self.full:
                    self.bank=bank.permute(1,2,0,3).clone()
                    self.chosen_idx=idx
                    self.all_alive=(p<=.5).all(dim=0)
                    self.terminal_boot=self.gamma**3*self.all_alive*tdmath.symexp(self.q_symlog).mean(0)
            return result
        kernel.run=observe


def binary_metrics(labels,score):
    """Tie-grouped empirical average precision, trapezoidal PR/ROC area and maximum F1."""
    y=np.asarray(labels,dtype=bool)
    s=np.asarray(score,dtype=np.float64)
    n=len(y);p=int(y.sum())
    out=dict(n=n,positives=p,prevalence=p/n if n else None,pr_auc=None,roc_auc=None,
             pr_trapezoid=None,max_f1=None,recall_at_max_f1=None,threshold_at_max_f1=None)
    if p==0 or p==n:return out
    order=np.argsort(-s,kind="stable")
    sy=y[order];ss=s[order]
    end=np.r_[ss[1:]!=ss[:-1],True]
    tp=np.cumsum(sy)[end]
    predicted=np.arange(1,n+1)[end]
    rec=np.r_[0.,tp/p];pre=np.r_[1.,tp/predicted]
    fp=np.r_[0.,(predicted-tp)/(n-p)]
    f1=2*tp/(p+predicted)
    best=np.flatnonzero(f1==f1.max())[-1]
    out.update(pr_auc=float(np.sum(np.diff(rec)*pre[1:])),
        pr_trapezoid=float(np.sum(np.diff(rec)*(pre[:-1]+pre[1:])*.5)),
        roc_auc=float(np.sum(np.diff(fp)*(rec[:-1]+rec[1:])*.5)),
        max_f1=float(f1[best]),recall_at_max_f1=float(rec[best+1]),threshold_at_max_f1=float(ss[end][best]))
    return out
