import torch,math

def kinematics(p, a, dt=.1):
    # Valid moving-vehicle rows only. No resets, stops or contact handled here.
    gx,gy,v,length=p.unbind(-1)
    accel,steer=a.unbind(-1)
    v=(v+4.*dt*accel).clamp(-100.,100.)
    tangent=steer.tan()
    beta=(.5*tangent).tanh()
    yaw=dt*v*beta.cos()*tangent/length.clamp_min(.05)
    x=gx-dt*v*beta.cos()
    y=gy-dt*v*beta.sin()
    c,s=yaw.cos(),yaw.sin()
    return torch.stack((c*x+s*y,c*y-s*x,v,length),-1)

def features(p):
    gx,gy,v,L=p.unbind(-1)
    r=(gx.square()+gy.square()+1.).sqrt()
    return torch.stack((gx/r,gy/r,torch.log1p(r)/math.log(201),v/30.,L/6.),-1)

