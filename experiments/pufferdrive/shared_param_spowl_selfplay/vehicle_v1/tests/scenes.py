"""Compact binary fixtures with the actual installed map layout and straight lane geometry."""
from pathlib import Path
import struct
import numpy as np
N=91
t=np.arange(N)
def series(x,dtype='<f4'):
    return np.broadcast_to(np.asarray(x,dtype=dtype),(N,)).tobytes()
def actor(id,x,y,goal,vx=0.,typ=1,valid=1,expert=0,h=0.):
    length,width=(4.,2.) if typ==1 else (.6,.6)
    return (struct.pack('<4i',0,typ,id,N)+b''.join(series(v) for v in [x,y,0.,vx,0.,0.,h])+
            series(valid,'<i4')+struct.pack('<6fi',width,length,1.,goal,y if np.ndim(y)==0 else y[0],0.,expert))
def road(id,y):
    x=np.arange(-80,181,2,dtype='<f4')
    return (struct.pack('<4i',0,4,id,x.size)+x.tobytes()+np.full_like(x,y).tobytes()+np.zeros_like(x).tobytes()+struct.pack('<6fi',*([0]*7)))
def generate(root):
    root=Path(root)
    root.mkdir(exist_ok=True)
    def write(j,objs):
        with (root/f'map_{j:03}.bin').open('wb') as f:
            f.write(struct.pack('<16s4i',f'vehicle_case_{j:03}'.encode(),0,0,len(objs),3))
            for o in objs: f.write(o)
            for k,y in enumerate([-10.,0.,10.375]): f.write(road(201+k,y))
    car=actor(101,0,0,70)
    nxt=actor(102,0,10,80)
    bg=actor(103,8.+.5*t,0,8.5,5.)
    ped=actor(104,-5.+.1*t,10,25,1.,2)
    bike=actor(105,-7.-.2*t,-10,35,-2.,3)
    rest=[ped,bike,actor(106,20.,-10,20.),actor(107,15+.02*t,10,15,.2),
          actor(108,-12-.4*t,10,-12,-4.),actor(109,25+.3*t,-10,25.,0.)]
    write(0,[car,nxt,bg]+rest)
    write(1,[car,bg,nxt]+rest)
    # Reset accident only. The first real step reaches with no event.
    fast=actor(101,0.,0.,2.5,10.)
    write(2,[fast,actor(104,np.where(t==0,0.,20.),0.,18.,typ=2)])
    # Clean reset, first real step simultaneous arrival and pedestrian collision.
    write(3,[fast,actor(104,np.where(t==0,15.,1.),0.,18.,typ=2)])
    # Missing frame and physical overlap on re-entry, then reverse.
    gap=((t<2)|(t>=5)).astype(int)
    write(4,[car,actor(103,np.where(t<5,8.+.5*t,-.4*(t-5)),0,8.5,-4.,valid=gap)])
    write(5,[car,actor(105,np.where(t==0,15.,.5),0.,18.,typ=3)])
    return root
