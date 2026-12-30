"""Ancillary kinematics unavailable in the saved observations. No additional action decisions."""
from sim15 import *
for p in ['I909','I910','I911']:
    path=OUT/p
    r=read(path/'chosen.csv')
    ref=np.load(path/'ref.npz')
    tape=ref['a']
    crc=ref['crc']
    end=ref['end']
    n=len(r)
    before=time.monotonic()
    motion=np.zeros((n,91))
    threat=np.zeros((n,90),bool)
    env=environment(r,directory)
    try:
        motion[:,0]=env.motion()[:,4]
        for t in range(end.max()):
            live=t<end
            x=env.actor_observations()[live,0]
            assert np.array_equal(crc[live,t],[zlib.crc32(u) for u in x])
            ctrl=np.zeros((n,env.cap,2),'f')
            ctrl[live,0]=tape[live,t]
            out=env.step_all_agents(ctrl,live)
            assert not (out['events'][live,0]>0).any()
            assert np.array_equal(out['reached'][live,0].astype(bool),end[live]==t+1)
            motion[live,t+1]=out['motion'][live,4]
            threat[live,t]=env.components[live,0,env.ix['threat']]>0
    finally:env.close()
    print(p,n,end.sum(),time.monotonic()-before)
    meta=[]
    jmap={v['map_id']:j for j,v in enumerate(r)}
    for w in read(path/'windows.csv'):
        i=jmap[w['map_id']]
        s=int(w['start'])
        a,b=int(w['a'])+s,int(w['b'])+s
        yaw=np.abs(np.diff(np.unwrap(motion[i,:end[i]+1])))
        c=yaw.cumsum()
        q=c[(a+b-1)//2]/c[-1] if c[-1]>0 else 0
        phase='low_yaw' if np.degrees(c[-1])<25 else 'entry' if q<.1 else 'turning' if q<.9 else 'exit'
        meta.append(dict(parent=p,map_id=w['map_id'],width=w['width'],a=w['a'],phase=phase,
                         yaw_deg=np.degrees(c[-1]),frac=q,threat=int(threat[i,a:b].any()),positive=int(w['at']!='0')))
    write(path/'phase.csv',meta)
