"""Static-shape gray-box partner encoder. The learnable step never receives ego action."""
import torch
from torch import nn
from stage1_paths import MODES
from graybox import local,classic,history_next,assemble


def masked_pool(layer,rows,distance2,valid,radius):
    weight=torch.exp(-distance2/(radius*radius))
    values=layer(rows)*weight.unsqueeze(-1)
    return (values*(valid&(distance2<=radius*radius)).unsqueeze(-1)).amax(-2)


class PartnerDynamicsNet(nn.Module):
    def __init__(self,tau,rmax,ymax,mode):
        super().__init__()
        self.tau=float(tau)
        self.rmax=float(rmax)
        self.ymax=float(ymax)
        self.mode=mode
        self.use_history=mode!="P1_nohist"
        self.rate=MODES[mode]
        self.road=nn.Sequential(nn.Linear(7,16),nn.SiLU(),nn.Linear(16,16),nn.ReLU())
        self.traffic=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,16),nn.ReLU())
        self.trunk=nn.Sequential(nn.Linear(7+6+5+32,64),nn.LayerNorm(64),nn.SiLU(),
                                 nn.Linear(64,48),nn.SiLU())
        self.control=nn.Linear(48,2)
        self.position=nn.Linear(48,2)
        self.yaw=nn.Linear(48,1)
        for head in (self.control,self.position,self.yaw):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("same_slot",torch.eye(31,32,dtype=torch.bool),persistent=False)

    def world_features(self,partner,road,ego):
        p=partner[...,:2]*50.
        h=partner[...,4:6]
        delta=road[...,None,:,:2]*50.-p.unsqueeze(-2)
        dist=delta.square().sum(-1)
        near_roads=torch.cat((local(delta,h.unsqueeze(-2))/35.,
                            road[...,None,:,2:4].expand(-1,31,-1,-1),
                            local(road[...,None,:,4:6],h.unsqueeze(-2)),
                            road[...,None,:,6:7].expand(-1,31,-1,-1)/6.),-1)
        road_feats=masked_pool(self.road,near_roads,dist,road[...,None,:,2]>1e-6,35.)
        z=torch.zeros_like(ego[...,2])
        ego_entity=torch.stack((z,z,ego[...,3],ego[...,4],torch.ones_like(z),z,ego[...,2]),-1)
        others=torch.cat((partner,ego_entity[:,None]),-2)
        delta=others[:,None,:,:2]*50.-p.unsqueeze(-2)
        dist=delta.square().sum(-1)
        is_ego=torch.cat((torch.zeros_like(partner[...,6]),torch.ones_like(z[:,None])),-1)
        traffic_feats=torch.cat((local(delta,h.unsqueeze(-2))/35.,
            others[:,None,:,2:4].expand(-1,31,-1,-1),local(others[:,None,:,4:6],h.unsqueeze(-2)),
            others[:,None,:,6:7].expand(-1,31,-1,-1)*5.,is_ego[:,None,:,None].expand(-1,31,-1,-1)),-1)
        traffic=masked_pool(self.traffic,traffic_feats,dist,
                            (others[:,None,:,3]>1e-6)&~self.same_slot[None],35.)
        return road_feats,traffic

    def forward(self,ego,partner,road,history,h_eff,mover):
        """Step A in the current neighbor frame. Tensors are B x 31 throughout."""
        z=partner[...,6]
        speed=z*100.
        valid=partner[...,3]>1e-6
        equivalent=torch.stack((speed/20.,partner[...,2]*3.,partner[...,3]*6.,
                                 partner[...,:2].square().sum(-1).clamp_min(1e-12).sqrt(),
                                 valid.to(z.dtype),(speed.abs()<1e-4).to(z.dtype)),-1)
        normalized=torch.stack((history[...,0],history[...,1],history[...,2],history[...,3]/4.),-1)
        embedded=torch.cat((h_eff.unsqueeze(-1).to(z.dtype),
                           torch.where(h_eff.unsqueeze(-1),normalized,0.)),-1)
        act=self.trunk(torch.cat((partner,equivalent,embedded,*self.world_features(partner,road,ego)),-1))
        commands=self.control(act).tanh()
        res_pos=self.position(act).tanh()
        res_yaw=self.yaw(act).squeeze(-1).tanh()
        direct,yaw,z_new=classic(z,partner[...,3]*30.,commands)
        moved=history[...,:2]+self.rmax*res_pos
        delta=history[...,2]+self.ymax*res_yaw
        return (torch.where(mover.unsqueeze(-1),moved,direct),torch.where(mover,delta,yaw),
                torch.where(mover,0.,z_new),commands,res_pos,res_yaw)

    def initial(self,obs,history,has,drop):
        partner=obs[:,8:225].unflatten(-1,(31,7))
        eff=has&~drop if self.use_history else torch.zeros_like(has)
        past=torch.where(eff.unsqueeze(-1),history,0.)
        move=(eff & (partner[...,6].abs()*100.<1e-4) & (past[...,:2].square().sum(-1)>self.tau**2)).detach()
        return past,eff,move

    def advance(self,phys,obs,action,history,eff,mover):
        ego,partner,road=phys.split(obs)
        step=self(ego,partner,road,history,eff,mover)
        body,yaw,speed=step[:3]
        post,velocity,_=assemble(phys,obs,action,body,yaw,speed)
        past=history_next(body,yaw,speed,partner[...,6])
        return post,velocity,past,step


def trajectory_dropout(ids,seed,ratio):
    # The seed is sampled once per sequence. Stable Hungarian trajectory
    # keys survive permutations of native neighbor slots.
    state=(ids.long()*6826266761+seed.long()*1103515245+12345)&0xffffffff
    state=(state^(state>>16))*2246822519&0xffffffff
    state=(state^(state>>13))*3266489917&0xffffffff
    state=(state^(state>>16))&0xffffffff
    return (state<int(ratio*2**32)) & (ids>=0)
