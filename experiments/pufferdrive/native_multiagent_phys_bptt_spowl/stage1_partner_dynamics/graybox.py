"""Stage 1 Classic motion, observable history geometry, and exact P0 assembly."""
import sys
import torch
from torch import nn
from stage1_paths import PHYS
sys.path.insert(0,str(PHYS))
from phys_world_model import PhysWorldModel, rotated


def classic(zv,length,cmd):
    acc,steer=cmd.unbind(-1)
    old=zv*100.
    raw=old+.4*acc
    velocity=raw.clamp(-100.,100.)
    tan=steer.tan()
    beta=(.5*tan).tanh()
    yaw=.1*velocity*beta.cos()*tan/length.clamp_min(1e-4)
    # Algebraically velocity/100, but zero controls preserve the incoming
    # representation and the speed Jacobian rather than round-tripping it.
    z_next=zv+(velocity-old)*.01
    step_dist=zv*10.+.04*acc+.1*(velocity-raw)
    body=step_dist.unsqueeze(-1)*torch.stack((beta.cos(),beta.sin()),-1)
    return body,yaw,z_next


def local(v,heading):
    c,s=heading.unbind(-1)
    x,y=v.unbind(-1)
    return torch.stack((c*x+s*y,c*y-s*x),-1)


def global_body(v,heading):
    c,s=heading.unbind(-1)
    x,y=v.unbind(-1)
    return torch.stack((c*x-s*y,s*x+c*y),-1)


def wrap_angle(a):
    return torch.atan2(a.sin(),a.cos())


def body_history(prev_partner,cur_partner,ego_movement_prev,ego_yaw_prev):
    current_frame_previous=rotated(prev_partner[...,:2]*50.-ego_movement_prev,ego_yaw_prev)
    current_heading_previous=rotated(prev_partner[...,4:6],ego_yaw_prev)
    heading=cur_partner[...,4:6]
    v=local(cur_partner[...,:2]*50.-current_frame_previous,heading)
    proj=local(heading,current_heading_previous)
    yaw=torch.atan2(proj[...,1],proj[...,0])
    dv=(cur_partner[...,6]-prev_partner[...,6])*100.
    return torch.cat((v,yaw.unsqueeze(-1),dv.unsqueeze(-1)),-1)


def history_next(body,yaw,z_next,z_prev):
    return torch.cat((rotated(body,yaw),yaw.unsqueeze(-1),((z_next-z_prev)*100.).unsqueeze(-1)),-1)


def assemble(phys,obs,ego_action,body,neighbor_yaw,neighbor_speed):
    ego,partner,road=phys.split(obs)
    valid_vehicle,valid_road,_,is_edge=phys.masks(partner,road)
    # Identical self state and geometry path to P0.
    speed=(ego[...,2]*100.+.4*ego_action[...,0]).clamp(-100.,100.)
    tan=ego_action[...,1].tan()
    beta=(.5*tan).tanh()
    yaw=.1*speed*beta.cos()*tan/(ego[...,4]*30.).clamp_min(1e-4)
    movement=(.1*speed)[...,None]*torch.stack((beta.cos(),beta.sin()),-1)
    goal=rotated(ego[...,0:2]*200.-movement,yaw)*.005
    position=partner[...,:2]*50.+global_body(body,partner[...,4:6])
    pos=rotated(position-movement.unsqueeze(-2),yaw.unsqueeze(-1))
    inside=(pos.square().sum(-1)<=2500.).detach()
    new_partner=torch.cat((pos*.02,partner[...,2:4],rotated(partner[...,4:6],yaw.unsqueeze(-1)-neighbor_yaw),
                           neighbor_speed.unsqueeze(-1)),-1)
    new_partner=torch.where((valid_vehicle&inside).unsqueeze(-1),new_partner,0.)
    new_road=torch.cat((rotated(road[...,:2]*50.-movement.unsqueeze(-2),yaw.unsqueeze(-1))*.02,
                        road[...,2:4],rotated(road[...,4:6],yaw.unsqueeze(-1)),road[...,6:7]),-1)
    new_road=torch.where(valid_road.unsqueeze(-1),new_road,0.)
    hit=phys.event(ego,new_partner,new_road,valid_vehicle&inside,is_edge)
    new_ego=torch.cat((goal,speed[...,None]*.01,ego[...,3:5],hit[...,None].to(ego.dtype),ego[...,6:8]),-1)
    new=torch.cat((new_ego,new_partner.flatten(-2),new_road.flatten(-2)),-1)
    slip=beta-yaw
    velocity=speed[...,None]*torch.stack((slip.cos(),slip.sin()),-1)
    return new,velocity,torch.cat((speed[...,None],movement,yaw[...,None]),-1)


def zero_classic(phys,obs,action):
    _,p,_=phys.split(obs)
    body,yaw,zv=classic(p[...,6],p[...,3]*30.,torch.zeros_like(p[...,:2]))
    return assemble(phys,obs,action,body,yaw,zv)
