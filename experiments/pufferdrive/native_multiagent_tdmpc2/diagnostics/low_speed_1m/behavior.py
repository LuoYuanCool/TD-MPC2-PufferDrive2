"""Frame-level evidence, scene-level comparisons and the five requested time-series plots."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
OUT=Path(__file__).resolve().parent;RAW=OUT/'raw';RUN=OUT.parents[1]
def array(file):
    d=np.load(RAW/file)
    return pd.DataFrame(d['values'],columns=d['names'].tolist())
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x
def write(name,data):
    (RAW/name).write_text(json.dumps(clean(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def run_lengths(x):
    x=np.r_[False,np.asarray(x,bool),False];switch=np.where(x[1:]!=x[:-1])[0]
    return switch[1::2]-switch[::2],switch[::2]
def vstats(x):
    return {'n':len(x),'mean':np.mean(x),'p50':np.median(x),'p95':np.quantile(x,.95)} if len(x) else {'n':0}

def speed_behavior(g):
    before=g.signed_before.abs();nontrivial=before>.5
    slow=before<1.; safe=(g.lead_gap>=10)&(g.near_dist>=5)&(g.event==0)
    return dict(n=len(g),neg_long=(g.a_long<-.05).mean(),pos_long=(g.a_long>.05).mean(),
        zero_long=(g.a_long.abs()<=.05).mean(),long_mean=g.a_long.mean(),std_long=g.a_long.std(),
        long_quantiles=g.a_long.quantile([.1,.5,.9]).tolist(),steer_mean=g.steer.mean(),
        steer_quantiles=g.steer.quantile([.1,.5,.9]).tolist(),steer_std=g.steer.std(),
        reverse=(g.signed_after<-.1).mean(),physical_braking=((g.signed_before*g.a_long<0)&(g.a_long.abs()>.05))[nontrivial].mean(),
        brake_command_forward=(g.a_long<-.05)[g.signed_before>.5].mean(),
        speed_increase=(g.signed_after.abs()>g.signed_before.abs()+.02).mean(),
        low_speed=slow.mean(), nearly_still=(before<.1).mean(),slow_clear=safe[slow].mean(),
        slow_stopped_lead=((g.lead_gap<8)&(g.lead_speed.abs()<1))[slow].mean(),
        standstill_flag=g.stopped.mean(),model_acc_error=vstats(abs(g.measured_accel-4*g.a_long)),
        match_max=max(abs(g.executed_long-g.a_long).max(),abs(g.executed_steer-g.steer).max()),
        max_speed=g.signed_after.abs().max())
def run():
    frames=array('ego.npz'); rs=pd.read_csv(RAW/'td_fixed-scenes.csv').set_index('map_id')
    archived=pd.read_csv(RUN/'evaluations/step-01000000.csv').set_index('map_id')
    cols=['success','collision_rate','offroad_rate','timeout_rate','episode_reward','route_completion','average_speed']
    parity={k:(rs[k].astype(float)-archived[k].astype(float)).abs().max() for k in cols}
    frames['jerk_cost']=.0002*frames.vector_accel
    # First-life goal overwrites the complete step reward, including simultaneous events.
    expected=np.where(frames.reached>0,1.,-.5*(frames.event>0).astype(float)-frames.jerk_cost)
    ordinary=(frames.event==0)&(frames.reached==0)
    full=frames.groupby('map_id').filter(lambda g:len(g)==90)
    episode_smooth=full.groupby('map_id').jerk_cost.sum()
    outside=frames[frames.start_distance>=2]
    grouped={}
    rows=[]
    for m,g in frames.groupby('map_id',sort=False):
        r=rs.loc[int(m)]
        long=g.a_long.to_numpy(); speed=g.signed_before.to_numpy();steer=g.steer.to_numpy()
        braking=(long*np.sign(speed)<-.05)&(abs(speed)>.5)
        lb,ib=run_lengths(braking);lz,iz=run_lengths(abs(long)<=.05)
        low,il=run_lengths(abs(speed)<1)
        c,_=run_lengths(g.event==1);o,_=run_lengths(g.event==2)
        xy_span=np.hypot(g.x1-g.x0.iloc[0],g.y1-g.y0.iloc[0]).max()
        flips=(steer[1:]*steer[:-1]<0)&(abs(steer[1:])>.25)&(abs(steer[:-1])>.25)
        strong_brake=ib[lb>=3]
        vals=dict(map_id=int(m),scenario_id=r.scenario_id,outside=r.start_goal_distance>=2,start_distance=r.start_goal_distance,
            end_distance=g.distance.iloc[-1],speed=r.average_speed,start_speed=abs(speed[0]),max_displacement=xy_span,
            success=r.success,collision=r.collision_rate,offroad=r.offroad_rate,timeout=r.timeout_rate,
            length=len(g),longest_brake=max(lb,default=0),first_braking_time=float(strong_brake[0])*.1 if len(strong_brake) else None,
            longest_neutral=max(lz,default=0),longest_slow=max(low,default=0),steering_reversals=flips.sum(),
            steering_opportunities=max(0,len(steer)-1),max_contact=max(c,default=0),max_offroad=max(o,default=0),
            slow_clear_steps=int(((g.signed_before.abs()<1)&(g.event==0)&(g.lead_gap>=10)&(g.near_dist>=5)).sum()),
            slow_frames=int((g.signed_before.abs()<1).sum()),abs_steer_mean=abs(steer).mean(),
            event_start_t=(int(g.loc[g.event>0,'t'].iloc[0]) if (g.event>0).any() else None))
        rows.append(vals)
    cases=pd.DataFrame(rows).set_index('map_id'); cases.to_csv(RAW/'episode-behavior.csv')
    o=cases[cases.outside]
    grouped['ego']=speed_behavior(frames);grouped['outside']=speed_behavior(outside)
    grouped['episodes']=dict(tot=len(o),braking_5=(o.longest_brake>=5).sum(),neutral_5=(o.longest_neutral>=5).sum(),
        low_30=(o.longest_slow>=30).sum(),small_displacement_1m=(o.max_displacement<1).sum(),
        reversals_per_pair=o.steering_reversals.sum()/o.steering_opportunities.sum(),
        brake_onset_median=o.first_braking_time.median(),contact_10=(cases.max_contact>=10).sum(),
        offroad_10=(cases.max_offroad>=10).sum(),goal_steps=cases[cases.success].length.tolist(),
        driven_goal_steps=o[o.success].length.tolist(),driven_goal_maps=o[o.success].index.tolist(),
        per_phase_speed=[outside[(outside.t>=t)&(outside.t<t+15)].signed_after.abs().mean() for t in range(0,90,15)])
    nonmoving=(frames.a_long.abs()<.05)&(frames.native_speed<.5)&ordinary
    grouped['reward']=dict(closure_max=np.max(abs(expected-frames.reward)),total=len(frames),
       pos=int((frames.reward>0).sum()),zero=int((frames.reward==0).sum()),neg=int((frames.reward<0).sum()),
       normal_jerk=vstats(frames.loc[ordinary,'jerk_cost']),full90=vstats(episode_smooth),
       contact_reward=vstats(frames.loc[(frames.event==1)&(frames.reached==0),'reward']),
       offroad_reward=vstats(frames.loc[(frames.event==2)&(frames.reached==0),'reward']),
       normal_near_park_steps=int(nonmoving.sum()),normal_near_park_pos=int((frames.loc[nonmoving,'reward']>0).sum()),
       positive_outside=int(((frames.reward>0)&(frames.start_distance>=2)).sum()))
    grouped['parity']=parity;grouped['bg']={}
    for mode in ('td_fixed','td_sampled_background','ppo_fixed'):
        b=array(mode+'-background.npz');vehicles=b[b.entity_type==1]
        z={}
        for name,base in [('all',b),('vehicles',vehicles)]:
            park=base.groupby(['map_id','slot']).speed.apply(lambda x:max(run_lengths(x.values<.5)[0],default=0))
            z[name]=dict(n=len(base),speed=vstats(base.speed),park_fraction=(base.speed<.5).mean(),
                tracks=len(park),park20=(park>=20).sum(),hard_negative=(base.long<-.8).mean(),hard_steer=(base.steer.abs()>.8).mean(),
                collision_per_step=(base.event==1).mean(),offroad_per_step=(base.event==2).mean())
        grouped['bg'][mode]=z
    selected={}; used=set()
    def pick(key, subset, sort=None):
        subset=subset.drop(index=list(used),errors='ignore')
        if not len(subset):return
        m=int(subset.sort_values(sort).index[0] if sort else subset.iloc[(subset.speed-subset.speed.median()).abs().argsort()].index[0])
        used.add(m);selected[key]=m
    clean_out=o[(~o.collision)&(~o.offroad)]
    pick('目标外无事故到达',clean_out[clean_out.success].assign(neg_length=-clean_out.length),'neg_length')
    pick('近原地停滞',clean_out[clean_out.timeout],'max_displacement')
    pick('持续低速',clean_out[(clean_out.timeout)&(clean_out.longest_slow>=30)&(clean_out.max_displacement>=1)])
    pick('发生碰撞',o[o.collision&~o.offroad&~o.success])
    pick('发生出界',o[o.offroad&~o.collision&~o.success])
    grouped['examples']={k:dict(map_id=m,**cases.loc[m].to_dict()) for k,m in selected.items()}
    name='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    if Path(name).exists():
        font_manager.fontManager.addfont(name);plt.rcParams['font.family']=font_manager.FontProperties(fname=name).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(len(selected),3,figsize=(12,2.05*len(selected)),constrained_layout=True)
    for axrow,(k,m) in zip(axes,selected.items()):
        q=frames[frames.map_id==m]; ts=(q.t+1)*.1
        axrow[0].plot(ts,q.signed_after,color='#146686',lw=1.6)
        axrow[1].plot(ts,4*q.a_long,color='#4a4a9c',lw=2.5,alpha=.50,label='下发')
        axrow[1].plot(ts,q.measured_accel,color='#b05435',lw=1,ls='--',label='实测')
        axrow[2].plot(ts,q.steer,color='#448052',lw=1.3)
        for ax in axrow:
            ax.axhline(0,color='.75',lw=.6)
            for code,color in ((1,'#c4403d'),(2,'#e5aa47')):
                for l,i in zip(*run_lengths(q.event==code)):
                    ax.axvspan(i*.1,(i+l)*.1,color=color,alpha=.14)
            ax.grid(axis='y',alpha=.18);ax.set_xlim(0,9)
        axrow[0].set_ylabel(f'{k}\n地图 {m}');axrow[2].set_ylim(-1.05,1.05)
    for ax,label in zip(axes[0],['纵向有符号速度（m/s）','纵向加速度（m/s²）','实际转向命令（rad）']): ax.set_title(label)
    axes[0,1].legend(loc='best',fontsize=7,ncol=2)
    for ax in axes[-1]:ax.set_xlabel('时间（秒）')
    fig.suptitle('1M 目标车行程   红色为碰撞步，橙色为出界步')
    fig.savefig(OUT/'figures/behavior.png',dpi=170);plt.close(fig)
    frames[frames.map_id.isin(selected.values())].to_csv(RAW/'example-frames.csv',index=False)
    write('behavior.json',grouped)
if __name__=='__main__':run()
