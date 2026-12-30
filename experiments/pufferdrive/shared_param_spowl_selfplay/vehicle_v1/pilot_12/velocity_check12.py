"""Check observed signed speed against native Classic kinematics on complete replay lives."""
import csv
from pathlib import Path
import numpy as np
import torch
import sys

root=Path(__file__).resolve().parent/'runs'
folder=root/'scene_study/speed'


def check(arm):
    path=root/f's1/{arm}/checkpoints/resume.pt'
    data=torch.load(path,map_location='cpu',weights_only=False,mmap=True)['replay']
    f={k:v.numpy() for k,v in data['fields'].items()}
    n=len(f['obs'])
    # The oldest index can span already overwritten rows. Only use fully retained lives.
    spans=[(i,c) for i,c in data['spans'] if i>=data['total_rows']-n]
    start=np.array([i for i,c in spans])%n
    v=np.zeros(n,bool)
    for i,c in spans:
        j=i%n
        v[j:min(j+c-1,n)]=True
        if j+c-1>n:v[:j+c-1-n]=True
    assert v.sum()==sum(c-1 for _,c in spans)
    assert np.array_equal(f['episode'][v],np.roll(f['episode'],-1)[v])
    # Incoming actions are stored beside the next observation.
    speed=f['obs'][:,2].astype(float)*100
    length=f['obs'][:,4].astype(float)*30
    ix=np.flatnonzero(v)
    nxt=(ix+1)%n
    act=f['action'][nxt].astype(float)
    current=speed[ix]
    advanced=(current+.4*act[:,0]).clip(-100,100)
    post=speed[nxt]
    terminal=f['terminated'][nxt].astype(bool)
    beta=np.tanh(.5*np.tan(act[:,1]))
    yaw=.1*advanced*np.cos(beta)*np.tan(act[:,1])/length[ix]
    projected=advanced*np.sign(np.cos(beta-yaw))
    live=~terminal
    err=np.abs(projected-post)
    inverted=(advanced*post<0)&live
    wrong=live&(err>.001)
    record=dict(group=arm,lives=len(start),start_zero=sum(speed[start]==0),start_negative=sum(speed[start]<0),
                nonarrival=int(live.sum()),stopped=int(sum(live&(post==0))),negative=int(sum(live&(post<0))),
                normal_cross=int(sum(live&(current*advanced<0))),inverted=int(inverted.sum()),
                maps_inverted=len(np.unique(f['map_id'][nxt[inverted]])),unexplained=int(sum(wrong)),
                max_error=float(err[live].max()),arrival=int(terminal.sum()),arrival_zero=int(sum(terminal&(post==0))))
    print(record)
    with (folder/f'replay_{arm}.csv').open('x',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=record);w.writeheader();w.writerow(record)
    selected=np.flatnonzero(inverted|wrong)
    if len(selected):
        print('examples',np.column_stack([f['map_id'][nxt],f['episode'][nxt],length[ix],advanced,post,yaw,err])[selected[:3]])


if __name__=='__main__':
    for arm in sys.argv[1:]:check(arm)
