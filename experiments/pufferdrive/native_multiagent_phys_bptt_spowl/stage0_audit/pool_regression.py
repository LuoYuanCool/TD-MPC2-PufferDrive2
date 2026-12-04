"""Winner routing and independent zero-control Classic numerical regression."""
from collections import defaultdict
import inspect
import numpy as np
import torch
from common_audit import PHYS
from probe_data import probe_data, rate, valid_steps


class PoolRoutes:
    def __init__(self, encoder):
        self.encoder=encoder["state"]
        self.groups=defaultdict(dict)
        self.architecture=dict(module=str(self.encoder.partner_encoder),
                               loaded_forward_file=inspect.getsourcefile(self.encoder.encode_observations),
                               loaded_forward_line=inspect.getsourcelines(self.encoder.encode_observations)[1],
                               channels=None,pool_dim=1,
                               activation_order="partner Linear / LayerNorm / Linear; slot max; concat, GELU, shared Linear, ReLU")

    def route(self,observation):
        slots=observation[...,8:225].unflatten(-1,(31,7))
        x=self.encoder.partner_encoder(slots)
        self.architecture["channels"]=x.shape[-1]
        mx,idx=x.max(dim=-2)
        valid=(slots!=0).any(-1).gather(-1,idx)
        ties=(x==mx.unsqueeze(-2)).sum(-2)>1
        return idx,valid,ties

    def compare(self,key,forecast,truth,forecast_ids=None,truth_ids=None):
        p,pvalid,pt=self.route(forecast)
        t,tvalid,tt=self.route(truth)
        flags=dict(p_valid=pvalid,t_valid=tvalid,p_empty=~pvalid,t_empty=~tvalid,p_tie=pt,t_tie=tt,
                   slot_flip=p!=t,slot_flip_untied=(p!=t)&~(pt|tt),either_tied=pt|tt)
        if forecast_ids is not None:
            f=forecast_ids.gather(-1,p).masked_fill(~pvalid,-1)
            g=truth_ids.gather(-1,t).masked_fill(~tvalid,-1)
            assert ((f>=0)==pvalid).all() and ((g>=0)==tvalid).all()
            both=(f>=0)&(g>=0)
            flags.update(both_valid=both,true_entity_flip=f!=g,true_entity_flip_both_valid=(f!=g)&both,
                         pure_slot_reorder=both&(f==g)&(p!=t),true_entity_flip_untied=(f!=g)&~(pt|tt))
        flags["den"]=torch.ones_like(pvalid)
        s=self.groups[key]
        counts=torch.stack(tuple(flags.values())).sum(dim=1).cpu().numpy()
        for k,n in zip(flags,counts,strict=True):
            s[k]=s.get(k,0)+n

    def replay(self,phys,obs,actions,trace):
        matched=obs[0]
        for k in range(3):
            self.compare(f"replay_actor_rollout_h{k+1}",trace[k]["post"],obs[k+1])
            matched=phys.step(matched,actions[k])[0]
            self.compare(f"replay_executed_action_h{k+1}",matched,obs[k+1])

    def probe(self,phys):
        ds=probe_data()
        next(ds)
        device=next(self.encoder.parameters()).device
        for row,d in ds:
            valid=valid_steps(d)
            x=torch.tensor(d["obs"],device=device)
            a=torch.tensor(d["action"],device=device)
            ids=torch.tensor(d["slot"],device=device,dtype=torch.int64)
            i=np.flatnonzero(valid)
            if len(i):
                self.compare("probe_true_to_true_h1",x[i],x[i+1],ids[i],ids[i+1])
            for k in (1,2,3):
                if len(valid)<k:
                    continue
                ii=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid,k).all(-1))
                if len(ii)==0:
                    continue
                post=x[ii]
                for j in range(k):
                    post=phys.step(post,a[ii+j])[0]
                self.compare(f"probe_executed_action_h{k}",post,x[ii+k],ids[ii],ids[ii+k])

    def report(self):
        ans={}
        for name,values in sorted(self.groups.items()):
            den=values["den"]
            out={"observations":int(den[0]),"channel_comparisons":int(den.sum()),"per_channel":{}}
            for key,count in values.items():
                if key in ("den","both_valid"):
                    continue
                eligible=(den-values["either_tied"] if key.endswith("_untied")
                          else values["both_valid"] if key.endswith("_both_valid") else den)
                out[key]=rate(count.sum(),eligible.sum())
                out["per_channel"][key]=[rate(n,d) for n,d in zip(count,eligible,strict=True)]
            ans[name]=out
        return dict(architecture=self.architecture,by_dataset_and_horizon=ans)


def local_rotate(v,yaw):
    co,si=yaw.cos(),yaw.sin()
    return torch.stack((co*v[...,0]+si*v[...,1],co*v[...,1]-si*v[...,0]),-1)


def zero_neighbor_classic(partner, dt):
    """Classical integration in metres and m/s. Both partner commands are zero."""
    position=partner[...,:2]*50.
    width_length=partner[...,2:4]
    heading=partner[...,4:6]
    speed=partner[...,6]*100.
    controls=torch.zeros_like(partner[...,:2])
    v=speed+dt*4.*controls[...,0]
    tan_delta=controls[...,1].tan()
    beta=(.5*tan_delta).tanh()
    dpsi=dt*v*beta.cos()*tan_delta/(30.*width_length[...,1]).clamp_min(1e-4)
    move=(v[...,None]*local_rotate(heading,-beta))*dt
    return position+move,local_rotate(heading,-dpsi),v


def independent_step(model,obs,action):
    ego,partner,road=model.split(obs)
    visible,road_valid,_,is_edge=model.masks(partner,road)
    dt=.1
    speed=(ego[...,2]*100.+.4*action[...,0]).clamp(-100.,100.)
    steering=action[...,1].tan()
    slip=(.5*steering).tanh()
    dpsi=dt*speed*slip.cos()*steering/(ego[...,4]*30.).clamp_min(1e-4)
    dp=(dt*speed)[...,None]*torch.stack((slip.cos(),slip.sin()),dim=-1)
    goal=local_rotate(ego[...,:2]*200.-dp,dpsi)*.005
    global_position,global_heading,v=zero_neighbor_classic(partner,dt)
    relative=local_rotate(global_position-dp.unsqueeze(-2),dpsi.unsqueeze(-1))
    inside=relative.square().sum(-1)<=2500.
    # Zero acceleration leaves the stored normalized speed unchanged.
    assert torch.equal(v,partner[...,6]*100.)
    next_partner=torch.cat((relative*.02,partner[...,2:4],local_rotate(global_heading,dpsi.unsqueeze(-1)),
                            partner[...,6:7]),-1)
    next_partner=torch.where((visible&inside)[...,None],next_partner,0.)
    edge_position=local_rotate(road[...,:2]*50.-dp.unsqueeze(-2),dpsi.unsqueeze(-1))*.02
    edge_heading=local_rotate(road[...,4:6],dpsi.unsqueeze(-1))
    next_road=torch.cat((edge_position,road[...,2:4],edge_heading,road[...,6:7]),-1)
    next_road=torch.where(road_valid[...,None],next_road,0.)
    hit=model.event(ego,next_partner,next_road,visible&inside,is_edge)
    next_ego=torch.cat((goal,speed[...,None]*.01,ego[...,3:5],hit[...,None].to(ego.dtype),ego[...,6:8]),-1)
    post=torch.cat((next_ego,next_partner.flatten(-2),next_road.flatten(-2)),-1)
    angle=slip-dpsi
    velocity=speed[...,None]*torch.stack((angle.cos(),angle.sin()),-1)
    return post,velocity


class ZeroClassicRegression:
    def __init__(self,model):
        self.models=(model,model.__class__(model.ddr,model.params,radius=model.radius,goal_speed=model.goal_speed)
                     .to(device=model.corners.device,dtype=torch.float64))
        self.results={}
        self.threshold=1e-6

    def add(self,key,obs,action,previous=None,history=None,history_sensor=False):
        if history_sensor:
            previous=torch.cat((torch.zeros_like(action[:256]),action[:-256]))
            history=torch.arange(len(action),device=action.device)>=256
        if previous is None:
            previous=torch.zeros_like(action)
        if history is None:
            history=torch.zeros(len(obs),device=obs.device,dtype=torch.bool)
        for model,label in zip(self.models,("float32","float64"),strict=True):
            obs1,act1,prev1=(x.to(model.corners.dtype) for x in (obs,action,previous))
            ref,rv,_=model.step(obs1,act1)
            alt,av=independent_step(model,obs1,act1)
            eo,pa,rd=model.split(alt)
            er,pr,rr=model.split(ref)
            co=model.costs(obs1,alt,act1,prev1,history,av,with_comfort=True)
            cr=model.costs(obs1,ref,act1,prev1,history,rv,with_comfort=True)
            parts=dict(ego=(eo,er),partner_position=(pa[...,:2],pr[...,:2]),
                       partner_heading=(pa[...,4:6],pr[...,4:6]),partner_velocity=(pa[...,6],pr[...,6]),
                       road_relative_position=(rd[...,:2],rr[...,:2]),road_all=(rd,rr),
                       reward=(co[0],cr[0]),risk=(co[1],cr[1]),comfort=(co[2],cr[2]))
            rec=self.results.setdefault(key,{}).setdefault(label,dict(samples=0,max_abs_error={},worst={}))
            prior_n=rec["samples"]
            rec["samples"]+=len(obs)
            for field,(x,y) in parts.items():
                assert torch.isfinite(x).all() and torch.isfinite(y).all()
                d=(x-y).abs()
                m=float(d.max())
                if m>rec["max_abs_error"].get(field,-1):
                    rec["max_abs_error"][field]=m
                    idx=int(d.reshape(-1).argmax())
                    rec["worst"][field]=dict(row=prior_n+idx//d[0].numel(),
                                             reference=float(y.reshape(-1)[idx]),classic=float(x.reshape(-1)[idx]))

    def calibration(self):
        with np.load(PHYS/"results/calibration_states.npz") as data:
            x,a,p,h=(torch.tensor(data[k],device=self.models[0].corners.device)
                     for k in ("pre","action","previous","history"))
        for i in range(0,len(x),256):
            self.add("original_calibration",x[i:i+256],a[i:i+256],p[i:i+256],h[i:i+256])

    def report(self):
        maximum=max(r for ds in self.results.values() for dtype in ds.values() for r in dtype["max_abs_error"].values())
        return dict(status="PASS" if maximum<self.threshold else "FAIL",
                    threshold=self.threshold,target="strictly below",maximum=maximum,
                    samples=self.results,
                    rounding_order="P0 uses (normalized_speed*10)*heading; Classic C order uses ((normalized_speed*100)*heading)*dt. Both keep the original stored normalized speed and strict 50m mask.")
