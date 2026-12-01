"""Short-horizon Classic motion and auxiliary geometry in native observation coordinates."""
from dataclasses import dataclass
import torch
from torch import nn


@dataclass(frozen=True)
class SmoothParams:
    sat_temperature_m: float
    edge_temperature_m: float
    lane_temperature_m: float
    w_geo: float
    delta: float


def norm(x, dim=-1):
    return (x.square().sum(dim) + 1e-12).sqrt()


def perp(x):
    return torch.stack((-x[..., 1], x[..., 0]), -1)


def rotated(x, w):
    c, s = w.cos(), w.sin()
    return torch.stack((c*x[..., 0] + s*x[..., 1], c*x[..., 1] - s*x[..., 0]), -1)


def smooth_abs(x):
    return (x.square() + 1e-8).sqrt()


def saturate(x, lo=0., hi=1., tau=.025):
    # Smooth approximation to clip, symmetric when the interval is symmetric.
    return lo + tau*(torch.nn.functional.softplus((x-lo)/tau)
                    - torch.nn.functional.softplus((x-hi)/tau))


class PhysWorldModel(nn.Module):
    def __init__(self, ddr, params, *, radius=2., goal_speed=100.):
        super().__init__()
        assert len(ddr) == 29
        self.ddr, self.params = ddr, params
        self.radius, self.goal_speed = radius, goal_speed
        self.register_buffer("corners", torch.tensor([[1.,1.],[1.,-1.],[-1.,-1.],[-1.,1.]]))
        self.register_buffer("ttc_times", torch.linspace(0.,ddr["ttc_horizon_s"],7))

    @staticmethod
    def split(obs):
        return (obs[...,:8], obs[...,8:225].unflatten(-1,(31,7)),
                obs[...,225:].unflatten(-1,(128,7)))

    @staticmethod
    def masks(partner, road):
        valid_vehicle = partner[...,3]>1e-6
        valid_road = road[...,2]>1e-6
        return (valid_vehicle, valid_road, valid_road & (road[...,6].abs()<1e-4),
                valid_road & ((road[...,6]-2.).abs()<1e-4))

    @staticmethod
    def vehicle_axes(ego, partner):
        direction = partner[...,4:6]
        cx, sx = direction[...,0],direction[...,1]
        # Axis order is ego x / y, partner x / y.
        elong = ego[...,4,None]*15.
        elat = ego[...,3,None]*7.5
        pl = partner[...,3]*15.
        pw = partner[...,2]*7.5
        hx = torch.stack((torch.ones_like(cx),torch.zeros_like(cx),cx,-sx),-1)
        hy = torch.stack((torch.zeros_like(cx),torch.ones_like(cx),sx,cx),-1)
        radius = (elong.unsqueeze(-1)*hx.abs() + elat.unsqueeze(-1)*hy.abs() +
                  pl.unsqueeze(-1)*(cx.unsqueeze(-1)*hx+sx.unsqueeze(-1)*hy).abs() +
                  pw.unsqueeze(-1)*(cx.unsqueeze(-1)*hy-sx.unsqueeze(-1)*hx).abs())
        return hx,hy,radius

    @staticmethod
    def geom_segments(ego, road, corners):
        center=road[...,0:2]*50.
        tangent=road[...,4:6]
        length=road[...,2]*100.
        dims=torch.stack((ego[...,4]*15.,ego[...,3]*7.5),-1)
        box=dims[...,None,:]*corners
        return center,tangent,length,box

    def event(self, ego, partner, road, valid_vehicle, is_edge):
        hx, hy, radius = self.vehicle_axes(ego,partner)
        pos = partner[...,0:2]*50.
        projected = pos[...,0,None]*hx + pos[...,1,None]*hy
        collision = ((projected.abs() <= radius+1e-6).all(-1) & valid_vehicle).any(-1)
        center,tangent,length,box = self.geom_segments(ego,road,self.corners)
        start = center-tangent*length[...,None]
        segment = 2*tangent*length[...,None]
        a = box.unsqueeze(-3)
        direction = (box.roll(-1,dims=-2)-box).unsqueeze(-3)
        b = segment.unsqueeze(-2)
        displacement = start.unsqueeze(-2)-a

        def cross(x,y):
            return x[...,0]*y[...,1]-x[...,1]*y[...,0]

        det = cross(direction,b)
        safe = torch.where(det.abs()>1e-9,det,1.)
        t, u = cross(displacement,b)/safe, cross(displacement,direction)/safe
        offroad = (((det.abs()>1e-9) & (t>=0.) & (t<=1.) & (u>=0.) & (u<=1.)).any(-1) & is_edge).any(-1)
        return ((collision | offroad) & (ego[...,7]*3.-2.).abs().gt(1e-4)).detach()

    def step(self, obs, action):
        ego, partner, road = self.split(obs)
        valid_vehicle,valid_road,_,is_edge = self.masks(partner,road)
        speed = (ego[...,2]*100. + .4*action[...,0]).clamp(-100.,100.)
        tan = action[...,1].tan()
        beta = (.5*tan).tanh()
        yaw = .1*speed*beta.cos()*tan/(ego[...,4]*30.).clamp_min(1e-4)
        movement = (.1*speed)[...,None]*torch.stack((beta.cos(),beta.sin()),-1)
        goal = rotated(ego[...,0:2]*200.-movement,yaw)*.005

        direction = partner[...,4:6]
        position = partner[...,0:2]*50. + partner[...,6,None]*10.*direction
        pos = rotated(position-movement.unsqueeze(-2),yaw.unsqueeze(-1))
        inside = (pos.square().sum(-1)<=2500.).detach()
        next_partner = torch.cat((pos*.02,partner[...,2:4],
                                  rotated(direction,yaw.unsqueeze(-1)),partner[...,6:7]),-1)
        next_partner = torch.where((valid_vehicle & inside).unsqueeze(-1),next_partner,0.)
        next_road = torch.cat((rotated(road[...,0:2]*50.-movement.unsqueeze(-2),yaw.unsqueeze(-1))*.02,
                               road[...,2:4],rotated(road[...,4:6],yaw.unsqueeze(-1)),road[...,6:7]),-1)
        next_road = torch.where(valid_road.unsqueeze(-1),next_road,0.)
        hit = self.event(ego,next_partner,next_road,valid_vehicle & inside,is_edge)
        next_ego = torch.cat((goal,speed[...,None]*.01,ego[...,3:5],hit[...,None].to(ego.dtype),ego[...,6:8]),-1)
        new = torch.cat((next_ego,next_partner.flatten(-2),next_road.flatten(-2)),-1)
        slip = beta-yaw
        velocity = speed[...,None]*torch.stack((slip.cos(),slip.sin()),-1)
        return new, velocity, torch.cat((speed[...,None],movement,yaw[...,None]),-1)

    def active(self, obs):
        # Existing incidents preserve the ability to recover. Invalid placeholder
        # length and respawn observations do not define a physically movable vehicle.
        already_reached=(norm(obs[...,0:2])*200.<self.radius) & (obs[...,2].abs()*100.<=self.goal_speed)
        return ((obs[...,6]==0) & (obs[...,4]>1e-6) & ~already_reached).detach()

    def goal(self, obs):
        return ((norm(obs[...,0:2])*200.<self.radius) &
                (obs[...,2].abs()*100.<=self.goal_speed)).detach()

    def costs(self, pre, post, action, previous, history, velocity, *, with_comfort=False):
        p, cfg = self.ddr,self.params
        ego,partner,road=self.split(post)
        valid_vehicle,_,lane,edge=self.masks(partner,road)
        center,tangent,length,box=self.geom_segments(ego,road,self.corners)
        along = (center*tangent).sum(-1)
        foot = center - along.clamp(-length,length)[...,None]*tangent
        distance = norm(foot)
        lane &= distance.detach()<p["lane_match_radius_m"]
        axis_score = tangent[...,0].clamp(-1.,1.)
        match = distance+p["lane_direction_penalty_m"]*(1-axis_score)
        priority = (-match/cfg.lane_temperature_m).masked_fill(~lane,-1e4).softmax(-1)*lane
        lateral_score = (-torch.square(distance/p["lateral_scale_m"])).exp() * axis_score.clamp_min(0.)
        road_score = p["road_floor"] + (1-p["road_floor"])*(priority*lateral_score).sum(-1)
        lane_dir = (priority[...,None]*tangent).sum(-2)
        default = torch.stack((torch.ones_like(ego[...,2]),torch.zeros_like(ego[...,2])),-1)
        lane_dir = torch.where((lane_dir.square().sum(-1,keepdim=True)>1e-10),lane_dir/norm(lane_dir)[...,None],default)

        # Approximate curve preview from only the visible centerline segments.
        # The native lane ID and its hysteresis are absent from these 1121 features.
        cosine = (tangent*lane_dir.unsqueeze(-2)).sum(-1).clamp(-1.,1.)
        cross = (tangent*perp(lane_dir).unsqueeze(-2)).sum(-1)
        turn = smooth_abs(torch.atan2(cross,torch.where(lane,cosine,torch.ones_like(cosine))))
        ahead = (center*lane_dir.unsqueeze(-2)).sum(-1)
        preview = ((p["curve_preview_m"]-ahead)/1.).sigmoid()*((ahead+.5)/.6).sigmoid()
        curvature = torch.where(lane,preview*turn/ahead.abs().clamp_min(1.),0.).amax(-1)
        v_curve = (p["comfort_lateral_accel_mps2"]/curvature.clamp_min(1e-5)).sqrt().clamp_max(p["free_speed_mps"])

        pos = partner[...,0:2]*50.
        other_heading = partner[...,4:6]
        ov = other_heading*partner[...,6,None]*100.
        hx,hy,radius = self.vehicle_axes(ego,partner)
        axes = torch.stack((hx,hy),-1)
        dv = ov-velocity.unsqueeze(-2)
        slow_pos = pos.unsqueeze(-2)+dv.unsqueeze(-2)*self.ttc_times[:,None]
        projection = (slow_pos.unsqueeze(-2)*axes.unsqueeze(-3)).sum(-1)
        gap = (smooth_abs(projection)-radius.unsqueeze(-2)).amax(-1)
        # Swept SAT over seven times. Temporal weighting gives early risk more weight.
        proximity = (-gap/cfg.sat_temperature_m).sigmoid()
        urgency = (1-self.ttc_times/p["ttc_horizon_s"]).square()
        ttc_risk = torch.where(valid_vehicle[...,None],proximity*urgency,0.).amax(dim=(-1,-2))
        present_car_risk = torch.where(valid_vehicle,proximity[...,0],0.).amax(-1)

        off = box.unsqueeze(-3)-center.unsqueeze(-2)
        along_corner = (off*tangent.unsqueeze(-2)).sum(-1)
        nearest = off-tangent.unsqueeze(-2)*along_corner.clamp(-length[...,None],length[...,None])[...,None]
        min_edge = norm(nearest).amin(-1)
        edge_risk = torch.where(edge,((.20-min_edge)/cfg.edge_temperature_m).sigmoid(),0.).amax(-1)
        geo = 1-(1-ttc_risk)*(1-present_car_risk)*(1-edge_risk)

        ahead_car = (pos*lane_dir.unsqueeze(-2)).sum(-1)
        side = perp(lane_dir).unsqueeze(-2)
        alignment = (other_heading*lane_dir.unsqueeze(-2)).sum(-1)
        lateral = smooth_abs((pos*side).sum(-1))
        half_ego= ego[...,3,None]*7.5
        half_other=partner[...,2]*7.5
        lead_gate = (ahead_car/.4).sigmoid()*((alignment-p["lead_min_heading_cos"])/.07).sigmoid()
        lead_gate = lead_gate * ((half_ego+half_other+p["lead_lateral_margin_m"]-lateral)/.25).sigmoid()*valid_vehicle
        lead_gap = (ahead_car-(ego[...,4,None]+partner[...,3])*15.).clamp_min(0.)
        ego_forward = (velocity*lane_dir).sum(-1).clamp_min(0.)
        front_speed = (ov*lane_dir.unsqueeze(-2)).sum(-1)
        lead_limit = front_speed+(lead_gap-p["standstill_gap_m"])/p["headway_s"]-ego_forward[...,None]
        free = p["free_speed_mps"]
        lead = (free-lead_gate*(free-lead_limit.clamp(0.,free))).amin(-1)
        reference = torch.minimum(v_curve,lead)
        speed=norm(velocity)
        overspeed = saturate((speed-reference)/p["overspeed_scale_mps"]).square()
        dv_ref=(speed-reference)/(p["speed_tolerance_mps"]+p["speed_tolerance_ratio"]*reference)
        speed_score = (-dv_ref.square()).exp()
        progress = saturate((norm(pre[...,0:2])-norm(ego[...,0:2]))*200./p["progress_scale_m"],-1.,1.)
        jerk = (action[...,0]-previous[...,0])*40.
        angle_change=action[...,1]-previous[...,1]
        comfort = p["jerk_share"]*saturate(smooth_abs(jerk)/p["jerk_scale_mps3"]).square()
        comfort = comfort+(1-p["jerk_share"])*saturate(smooth_abs(angle_change)/p["steering_change_scale_rad"]).square()
        comfort = torch.where(history,comfort,0.)
        driving = p["drive_weight"]*progress*road_score*(1-ttc_risk)*(p["speed_factor_floor"]+(1-p["speed_factor_floor"])*speed_score)
        reward = driving-p["risk_weight"]*ttc_risk-p["speed_weight"]*overspeed-p["comfort_weight"]*comfort
        return (reward,geo,comfort) if with_comfort else (reward,geo)

    def rollout(self, obs, horizon, *, gamma, actions=None, actor=None, previous=None,
                history=None, detach_dynamics=False, trace=None):
        alive = self.active(obs)
        has = torch.zeros_like(alive) if history is None else history
        previous = torch.zeros_like(obs[...,0:2]) if previous is None else previous
        reward = torch.zeros_like(obs[...,0])
        risk = torch.zeros_like(reward)
        for k in range(horizon):
            action = actions[k] if actions is not None else actor(obs)
            post, velocity, _ = self.step(obs,action)
            if trace is None:
                r,c = self.costs(obs,post,action,previous,has,velocity)
            else:
                r,c,comfort = self.costs(obs,post,action,previous,has,velocity,with_comfort=True)
                trace.append(dict(pre=obs,post=post,action=action,previous=previous,velocity=velocity,
                                  alive=alive,history=has,reward=r,risk=c,comfort=comfort))
            reward = reward + gamma**k * torch.where(alive,r,0.)
            risk = risk + gamma**k * torch.where(alive,c,0.)
            alive = (alive & ~self.goal(post)).detach()
            # The next step's speed and encoder input both come from the
            # reconstructed observation. Comfort uses only the previous action.
            obs = post.detach() if detach_dynamics else post
            previous = action.detach() if detach_dynamics else action
            has = torch.ones_like(has)
        return reward/horizon,risk/horizon
