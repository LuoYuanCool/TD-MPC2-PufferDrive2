"""Pilot30 数学验收参考。无模型读写、无数据访问、无优化器。仅作对拍。"""
from math import tanh, isfinite


def clip01(x):
    return min(1., max(0., x))


def gate30(pairs):
    """输入已按根去重、已通过终局/对称性/噪声检查的同轴行 (map_key, real, physics, full)。
    real 的单位为该轴动作变化一单位导致的段损失改变。不是动作响应差。
    """
    d = list(pairs)
    if len(d) < 8 or len({x[0] for x in d}) < 4:
        return 0.
    if not all(isfinite(v) for row in d for v in row[1:]):
        raise ValueError("nonfinite audit statistic")
    scale = sum(abs(y) for _,y,p,f in d)
    if scale <= 1e-12:
        return 0.
    ep = sum(abs(p-y) for _,y,p,f in d) / scale
    ef = sum(abs(f-y) for _,y,p,f in d) / scale
    agree = sum(y*f>0 for _,y,p,f in d) / len(d)
    if ef >= 1 or ef > ep+.05 or agree <= .5:
        return 0.
    return clip01(1.-ef) * clip01((agree-.50)/.25)


def toy(u0, frozen=None):
    """第一帧动作 u0 为独立变量，后两帧由反馈函数决策。v 为车速，z 为隐状态。
    frozen 为主值点 z1,z2 的常量带，仅用于模拟切断学习隐状态导数的数值差分。
    """
    v,z,dv,dz = 2.,0.,0.,0.
    trajectory=[]
    for j in range(3):
        a = u0 if j==0 else tanh(.1+.2*v+.5*z)
        da = 1. if j==0 else (1.-a*a)*(.2*dv+.5*dz)
        v,dv=v+.4*a,dv+.4*da
        z,dz=.5*z+.3*a,.5*dz+.3*da
        if frozen is not None and j<2:
            z,dz=frozen[j],0.
        trajectory.append(z)
    return .5*(v-3.)**2, (v-3.)*dv, trajectory


def reference():
    u0=.25
    full,gf,tape=toy(u0)
    cut,gp,_=toy(u0,tape)
    assert abs(full-cut)<1e-14 and abs(gf-gp)>1e-5 and abs(gp)>1e-5
    for frozen,d in [(None,gf),(tape,gp)]:
        eps=1.e-5
        numeric=(toy(u0+eps,frozen)[0]-toy(u0-eps,frozen)[0])/(2*eps)
        assert abs(numeric-d)<1e-8
    print("SYNTHETIC ONLY. terminal loss",full,"g_full",gf,"g_physics",gp)
    for r in [0.,.25,1.]:
        print("gate",r,"dJ/du0",(1-r)*gp+r*gf)
    assert gate30([])==0.
    assert gate30([(0,1,1,1)]*16)==0.
    for pred,expect in [(1.,1.),(-1.,0.),(.75,.75),(0.,0.)]:
        a=gate30([(i,1.,.7,pred) for i in range(8)])
        assert abs(a-expect)<1e-10
    assert gate30([(i,1.,1.,.75) for i in range(8)])==0.
    print("PASS analytic derivatives, separate finite differences and gate rules")


if __name__ == "__main__":
    reference()
