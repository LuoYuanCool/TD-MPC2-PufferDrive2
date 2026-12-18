"""WOMD case videos. Render only saved first-life motion and the logged participants, on CPU."""
import argparse
import csv
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
W, H = 1280, 720
NAVY, BG, EGO, GOAL, ALERT = '#112b43','#657d90','#00778a','#16824e','#c53b2c'
CASES = {'safe':('无事故到达','safe'),'collision':('首次碰撞','first_col'),
         'offroad':('首次出界','first_off'),'timeout':('无事故超时','dnf')}
Z = 2
REGULAR = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD = REGULAR.replace('Regular','Bold')
FONTS = {n:ImageFont.truetype(BOLD if n>=22 else REGULAR,n*Z,index=2) for n in (16,18,20,22,26,30)}
def label(d,x,y,txt,n=18,c=NAVY,align='lm'):
    d.text((Z*x,Z*y),txt,font=FONTS[n],fill=c,anchor=align)


def geometry(r):
    folder = Path(json.loads((ROOT.parent/'manifests'/f"{r['cohort']}.json").read_text())['map_dir'])
    origin = np.array([r['origin_x'],r['origin_y']],np.float32)
    agents, roads = {}, []
    roster = [int(k) for k in r['roster'].split()]
    with (folder/f"map_{int(r['map_id']):03d}.bin").open('rb') as f:
        name,sdc,n = struct.unpack('<16sii',f.read(24))
        assert name.rstrip(b'\0').decode()==r['scenario_id'] and sdc==roster[0]==int(r['entity_index'])
        f.seek(n*4,1)
        m,p = struct.unpack('<ii',f.read(8))
        for j in range(m+p):
            _,typ,track,n = struct.unpack('<4i',f.read(16))
            v = np.frombuffer(f.read(n*(7 if j<m else 3)*4),'<f4').reshape(-1,n)
            if j<m:
                valid = np.frombuffer(f.read(n*4),'<i4')
            width,length,_,gx,gy,_,_=struct.unpack('<6fi',f.read(28))
            xy = v[:2].T-origin
            if j==sdc:
                assert track==int(r['track_id'])
                goal = np.array([gx,gy],np.float32)-origin
            if j in roster:
                agents[j]=(typ,width,length,xy,v[6],valid)
            elif j>=m and n>1 and typ in (4,5,6):
                roads.append((typ,xy))
    assert set(agents)==set(roster)
    np.testing.assert_allclose(goal,[float(r['goal_x']),float(r['goal_y'])],atol=1.e-4)
    return agents,sdc,goal,roads


def stack(r):
    with np.load(r['folder']/'samples.npz') as q:
        idx = q['vehicle_idx']==r['index']
        assert np.array_equal(q['tick'][idx],np.arange(int(r['steps'])))
        motion = np.vstack((q['pre'][idx][0],q['post'][idx]))
        return motion, np.r_[0,q['event'][idx]]


def render(path, r, title, model, preview):
    agents,sdc,goal,roads = geometry(r)
    motion,event = stack(r)
    np.testing.assert_allclose(motion[0,:2],agents[sdc][3][0],atol=1.e-4)
    axis = goal-motion[0,:2]
    axis /= np.linalg.norm(axis)
    rotation = np.stack([axis, [axis[1],-axis[0]]]).T
    trace = np.vstack([motion[:,:2],goal])@rotation
    center = (trace.min(0)+trace.max(0))/2
    scale = Z*min(14., 1090./(np.ptp(trace[:,0])+13), 415./(np.ptp(trace[:,1])+13))
    def to_px(x):
        return (x@rotation-center)*scale+np.array([W*.5,350])*Z
    def points(arr):return list(map(tuple,arr))
    def circle(p,rad):return tuple(np.r_[p-rad,p+rad])

    field = Image.new('RGB',(W*Z,H*Z),'#e3ebe9')
    d = ImageDraw.Draw(field)
    lines = []
    for typ,x in roads:
        xy=to_px(x)
        if np.any(xy.max(0)<0) or np.any(xy.min(0)>np.array(field.size)):continue
        lines.append((typ,points(xy)))
    # Road boundaries and markings use the actual WOMD map. The pale
    # center-line underlay serves only to improve contrast, not collision detection.
    for typ,col,width in [(4,'#fafcfc',3.7*scale),(4,'#e4ecee',Z),(5,'#bdcad2',1.4*Z),(6,'#77919a',2.2*Z)]:
        for t,xy in lines:
            if t==typ:d.line(xy,fill=col,width=int(width),joint='curve')
    g=to_px(goal)
    d.ellipse(circle(g,2*scale),outline=GOAL,width=Z*3)
    d.ellipse(circle(g,Z*4),fill=GOAL)
    label(d,g[0]/Z,g[1]/Z-2*scale/Z-16,'目标',18,GOAL,'mm')
    start=to_px(motion[0,:2])
    d.ellipse(circle(start,Z*5),outline=EGO,width=2*Z)
    label(d,start[0]/Z,start[1]/Z-33,'起点',18,EGO,'mm')

    def vehicle(idx,xy,h,color):
        p=to_px(xy)
        if np.any(p < -120) or np.any(p > np.array(field.size)+120):return
        kind,w,l,*_=agents[idx]
        if kind==2:
            d.ellipse(circle(p,max(Z*3,w/2*scale)),fill=color,outline='white',width=Z)
            return
        forward = np.array([np.cos(h),np.sin(h)])@rotation
        side = np.array([-forward[1],forward[0]])
        a,b=forward*l*.5*scale,side*w*.5*scale
        d.polygon(points([p+a+b,p+a-b,p-a-b,p-a+b]),fill=color,outline='white',width=Z)
        if idx==sdc:
            d.polygon(points([p+a*.68,p-a*.42+b*.58,p-a*.16,p-a*.42-b*.58]),fill='white')
        elif kind==1:d.line(points([p+a*.45+b*.81,p+a*.45-b*.81]),fill='#bfd0dc',width=2*Z)

    first=int(r['first_incident_tick'])+1
    if first>0:assert event[first]==int(r['first_event'])
    tmp=path.with_suffix('.part.mp4')
    cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','10','-i','-','-an','-c:v','libx264','-threads','2','-preset','veryfast',
         '-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for t,(x,y,vx,vy,h) in enumerate(motion):
            frame=field.copy()
            d=ImageDraw.Draw(frame)
            for idx,(_,_,_,xy,heading,valid) in agents.items():
                if idx!=sdc and valid[t]:vehicle(idx,xy[t],heading[t],BG)
            pos = np.array([x,y])
            if t:d.line(points(to_px(motion[:t+1,:2])),EGO,3*Z,joint='curve')
            vehicle(sdc,pos,h,ALERT if event[t] else EGO)
            if event[t]:
                d.ellipse(circle(to_px(pos),max(26*Z,scale*3.3)),outline=ALERT,width=Z*3)

            d.rectangle([0,0,W*Z,80*Z],fill=NAVY)
            label(d,30,37,title,30,'white')
            label(d,245,38,f'WOMD    /    {r["cohort"]}    /    地图 {r["map_id"]}    /    SDC {r["track_id"]}',20,'#c5d7e3')
            label(d,W-30,37,model,22,'white','rm')
            d.rectangle([0,Z*616,W*Z,H*Z],fill='white')
            d.rectangle([0,Z*616,W*Z*t/(len(motion)-1),Z*620],fill=EGO)
            label(d,30,666,f'{t/10:.1f} s',26)
            label(d,158,666,f'车速  {np.hypot(vx,vy):.1f} m/s',22)
            label(d,406,666,f'距目标  {np.linalg.norm(goal-pos):.1f} m',22)
            if first and t>=first:
                label(d,681,666,f'{title}  {first/10:.1f} s',22,ALERT)
            else:
                label(d,681,666,'目标半径  2 m',20,GOAL)
            for i,(text,col) in enumerate([('自车',EGO),('日志回放',BG)]):
                u=930+i*100
                d.rounded_rectangle([Z*u,Z*658,Z*(u+23),Z*672],Z*3,col)
                label(d,u+30,665,text,18)
            width=5*scale
            d.line([(1248*Z-width,674*Z),(1248*Z,674*Z)],NAVY,2*Z)
            label(d,1248-width/(2*Z),653,'5 m',16,NAVY,'mm')
            small=frame.resize((W,H),Image.Resampling.LANCZOS)
            if preview and t==(first or len(motion)//2):small.save(path.with_suffix('.png'))
            proc.stdin.write(small.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError(path)
    tmp.replace(path)


def main(preview):
    target = ROOT/('build/preview' if preview else 'videos')
    target.mkdir(exist_ok=True,parents=True)
    model='R0' if preview else json.loads((ROOT/'tables/selection.json').read_text())['recommended'][0]
    step,variant,label = {'R0':(330000,'raw','R0 330K'),'raw350':(350000,'raw','R0-LR 350K raw'),
                          'ema350':(350000,'ema','R0-LR 350K EMA')}[model]
    bank=[]
    for group in ('fixed','independent','fresh'):
        path=ROOT/'eval/ego'/str(step)/group/variant
        with (path/'vehicles.csv').open() as f:
            bank.extend(dict(r,folder=path,index=i) for i,r in enumerate(csv.DictReader(f))
                        if r['starts_inside_goal_radius']=='False')
    picked={}
    for name,(title,col) in CASES.items():
        pool=[r for r in bank if r[col]=='True']
        if not pool:continue
        # Pick clear examples of sufficient duration without altering aggregate scores.
        def key(r):
            n=int(r['steps'])
            where=int(r['first_incident_tick'])
            return (not (n>=45 and (where<0 or 14<=where<n-6)),abs(float(r['start_goal_distance'])-68),
                    r['scenario_id'])
        r=min(pool,key=key)
        file=target/(name+'.mp4')
        render(file,r,title,label,preview)
        picked[name]=dict(file=file.name,model=model,description=title,**{k:r[k] for k in
                          ('cohort','scenario_id','map_id','track_id','steps','first_incident_tick','out')})
        print('rendered',file,flush=True)
    (target/'index.json').write_text(json.dumps(picked,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    main(parser.parse_args().preview)
