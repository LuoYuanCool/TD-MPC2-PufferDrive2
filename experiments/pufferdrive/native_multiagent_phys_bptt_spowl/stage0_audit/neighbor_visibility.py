"""Native cohort motion inversion and visibility-event accounting."""
from collections import Counter, defaultdict
import numpy as np

from common_audit import RESULTS,dump
from probe_data import group, partner, probe_data, quant, rate, seen, valid_steps, worlds

CLASSES=("all","vehicle","pedestrian","cyclist","expert_static","static")
HORIZONS=(1,3,5)


def speed(rows):
    return np.copysign(np.linalg.norm(rows[:,12:14],axis=1),(rows[:,12:14]*rows[:,16:18]).sum(1))


def inverse(x,y,dt,amin):
    first,second=speed(x),speed(y)
    delta=y[:,9:11]-x[:,9:11]
    yaw=(y[:,11]-x[:,11]+np.pi)%(2*np.pi)-np.pi
    dx=(delta*x[:,16:18]).sum(1)
    dy=(delta*np.column_stack((-x[:,17],x[:,16]))).sum(1)
    acc=(second-first)/(4.*dt)
    identifiable=(abs(second)>=amin)&(x[:,15]>0.)
    z=yaw[identifiable]*x[identifiable,15]/(dt*second[identifiable])
    # The principal steering branch is unique: u cos(tanh(u/2)) is
    # strictly increasing for u=tan(delta) on the real line.
    lo,hi=np.zeros(len(z)),abs(z)/np.cos(1.)+1e-10
    for _ in range(55):
        midpoint=(lo+hi)*.5
        r=midpoint*np.cos(np.tanh(.5*midpoint))<abs(z)
        lo=np.where(r,midpoint,lo)
        hi=np.where(r,hi,midpoint)
    u=np.copysign((lo+hi)*.5,z)
    steering=np.arctan(u)
    beta=np.tanh(.5*u)
    vv=second[identifiable]
    yaw_hat=dt*vv*np.cos(beta)*u/x[identifiable,15]
    local_pred=(dt*vv)[:,None]*np.column_stack((np.cos(beta),np.sin(beta)))
    residual=np.linalg.norm(local_pred-np.column_stack((dx[identifiable],dy[identifiable])),axis=1)
    return dict(speed=first, dv=second-first,yaw=yaw,dx=dx,dy=dy,acc=acc,steering=steering,
                identifiable=identifiable,residual=residual,yaw_resid=abs(yaw_hat-yaw[identifiable]),
                longitudinal_resid=abs(local_pred[:,0]-dx[identifiable]),lateral_resid=abs(local_pred[:,1]-dy[identifiable]),
                at_speed_clip=abs(second)>=100.-1e-5)


def dynamics(pairs,counts,speeds,frames,dt):
    data={}
    for c in CLASSES:
        ab=pairs[c]
        x,y=(np.asarray(ab).reshape(-1,2,21).transpose(1,0,2))
        a=inverse(x,y,dt,.25)
        sub={}
        for v in (.1,.25,.5,1.):
            z=a if v==.25 else inverse(x,y,dt,v)
            m=z["identifiable"]
            steering=abs(z["steering"])<=1.+1e-5
            ac=abs(z["acc"][m])<=1.+1e-5
            sub[str(v)]=dict(identifiable=int(m.sum()),nonidentifiable=int((~m).sum()),
                acceleration_in_domain=rate(ac.sum(),len(ac)),steering_in_domain=rate(steering.sum(),len(steering)),
                joint_in_domain=rate((ac&steering).sum(),len(ac)))
        q={name:quant(abs(a[key])) for name,key in (("abs_dv_mps","dv"),("abs_yaw_rad","yaw"),
                  ("abs_parallel_m","dx"),("abs_perpendicular_m","dy"),("abs_equivalent_acceleration","acc"),
                  ("abs_equivalent_steer_rad","steering"),("position_residual_m","residual"),
                  ("heading_residual_rad","yaw_resid"),("longitudinal_residual_m","longitudinal_resid"),
                  ("lateral_residual_m","lateral_resid"))}
        q.update({name:quant(a[key]) for name,key in (("dv_mps","dv"),("yaw_rad","yaw"),("parallel_m","dx"),("perpendicular_m","dy"))})
        q["abs_speed_mps"]=quant(np.abs(speeds[c]))
        q["signed_speed_mps"]=quant(speeds[c])
        low=~a["identifiable"]
        displacement=np.hypot(a["dx"][low],a["dy"][low])
        stopped_prediction_error=np.hypot(a["dx"][low]-dt*(a["speed"]+a["dv"])[low],a["dy"][low])
        data[c]=dict(near_zero_speed_displacement_m=quant(displacement),
                     near_zero_speed_position_residual_m=quant(stopped_prediction_error),
                     near_zero_speed_movement_gt_1cm=rate((displacement>.01).sum(),len(displacement)),
                     visible_slots=counts[c],visible_share=rate(counts[c],counts["all"]),
                     visible_per_frame=counts[c]/frames,continuously_visible_pairs=len(x),
                     speed_clipped_pairs=int(a["at_speed_clip"].sum()),quantiles=q,
                     full_speed_acceleration_in_domain=rate((abs(a["acc"])<=1.+1e-5).sum(),len(x)),
                     threshold_sensitivity=sub)
    return data


def visibility(d,h):
    valid=valid_steps(d)
    visible=[seen(d,t) for t in range(len(d["obs"]))]
    states=[worlds(d,t) for t in range(len(d["obs"]))]
    vs=[set(x) for x in visible]
    n=Counter()
    entries,delays=[],[]
    for t in range(len(vs)-h):
        if not valid[t:t+h].all():
            continue
        n["windows"]+=1
        initial=vs[t]
        paths=vs[t:t+h+1]
        n["initial_visible"]+=len(initial)
        n["continuous_initial"]+=len(set.intersection(*paths))
        departed={i for i in initial if any(i not in cur for cur in paths[1:])}
        n["initial_lost_from_observation"]+=len(departed)
        out=set()
        for j in range(1,h+1):
            k=t+j
            ego=d["world"][k,0]
            for i in initial:
                other=states[k].get(i)
                if other is not None and other[4] and other[7]==-1 and np.linalg.norm(other[9:11]-ego[9:11])>50.:
                    out.add(i)
        n["initial_left_50m"]+=len(out)
        n["all_visible_entity_window"]+=len(set.union(*paths))
        new=set.union(*paths)-initial
        first={i:next(j for j in range(1,h+1) if i in paths[j]) for i in new}
        initial_ego=d["world"][t,0]
        inside0=states[t]
        from_outside={i for i in new if i in inside0 and inside0[i][4] and inside0[i][7]==-1 and
                      np.linalg.norm(inside0[i][9:11]-initial_ego[9:11])>50.}
        entries.append(len(new))
        n["new_observed"]+=len(new)
        n["new_from_known_outside_50m"]+=len(from_outside)
        n["windows_with_entry"]+=bool(new)
        past=set(initial)
        for j in range(1,h+1):
            current,previous=paths[j],paths[j-1]
            n["frames"]+=1
            n["frames_with_reappearance"]+=bool((past-previous)&current)
            n["frames_with_slot_shift"]+=any(visible[t+j][i]!=visible[t+j-1][i] for i in current&previous)
            past|=current
        collisions=np.flatnonzero(d["event"][t:t+h]==1)+1
        events_after=[int(j) for j in collisions if first and j>=min(first.values())]
        n["windows_after_entry_with_collision"]+=bool(events_after)
        if events_after:
            delays.append(events_after[0]-min(first.values()))
        n["collision_events"]+=len(collisions)
        for j in collisions:
            ident,overlaps=d["contact"][t+j-1]
            n["native_contact_captured"]+=ident>=0
            n["unique_overlap_collisions"]+=overlaps==1
            qualifies=ident in from_outside and first[ident]<=j
            n["native_selected_from_outside"]+=qualifies
            n["unique_overlap_from_outside"]+=bool(qualifies and overlaps==1)
    return dict(counts=dict(n),entries=entries,delays=delays)


def ratios(n):
    specs=(("persist_initial","continuous_initial","initial_visible"),("initial_left_50m","initial_left_50m","initial_visible"),
           ("initial_missing_from_observation","initial_lost_from_observation","initial_visible"),
           ("newly_observed_fraction","new_observed","all_visible_entity_window"),
           ("physical_entrants_fraction","new_from_known_outside_50m","all_visible_entity_window"),
           ("reappearance_frames","frames_with_reappearance","frames"),("slot_shift_frames","frames_with_slot_shift","frames"),
           ("collisions_after_any_entry","windows_after_entry_with_collision","windows_with_entry"),
           ("native_selected_from_outside","native_selected_from_outside","native_contact_captured"),
           ("unique_overlap_from_outside","unique_overlap_from_outside","unique_overlap_collisions"),
           ("identifiable_native_collision_fraction","native_contact_captured","collision_events"))
    return {name:rate(n.get(a,0),n.get(b,0)) for name,a,b in specs}


def main():
    stream=probe_data()
    manifest=next(stream)
    speeds=defaultdict(list)
    counts=Counter()
    pairs=defaultdict(list)
    frames=0
    visibility_results={h:[] for h in HORIZONS}
    hidden_flag_mismatch=0
    slot_mismatch=0
    max_feature=0.
    for record,d in stream:
        for t in np.flatnonzero(valid_steps(d)):
            frames+=1
            x,y=worlds(d,t),worlds(d,t+1)
            old,now=seen(d,t),seen(d,t+1)
            slot_mismatch+=int(not np.array_equal(d["slot"][t]>=0,partner(d["obs"][t])[:,3]>1e-6))
            for i,slot in old.items():
                a=x[i]
                hidden_flag_mismatch+=int(bool(a[3])!=bool(a[19]))
                q=partner(d["obs"][t])[slot]
                first=d["world"][t,0]
                dx,dy=a[9:11]-first[9:11]
                c,s=first[16:18]
                hx,hy=a[16:18]
                ss=float(speed(a[None])[0])
                expect=np.array([.02*(c*dx+s*dy),.02*(-s*dx+c*dy),a[14]/15,a[15]/30,
                                 hx*c+hy*s,hy*c-hx*s,ss/100])
                max_feature=max(max_feature,float(np.max(abs(expect-q))))
                for g in ("all",group(a)):
                    counts[g]+=1
                    speeds[g].append(ss)
                    if i in now and a[4] and y[i][4]:
                        pairs[g].append((a,y[i]))
        for h in HORIZONS:
            x=visibility(d,h)
            visibility_results[h].append(x|dict(scenario_id=record["scenario_id"],map_id=record["map_id"]))
    assert slot_mismatch==0 and max_feature<3e-6
    assert counts["all"]==sum(counts[c] for c in CLASSES[1:])
    motion=dynamics(pairs,counts,speeds,frames,manifest["dt"])
    dump(RESULTS/"stage0_neighbor_dynamics.json", dict(status="PASS",probe_scenes=len(manifest["scenes"]),
        probe_seconds=manifest["seconds"],valid_nonterminal_frames=frames,dt=manifest["dt"],groups=motion,
        c_observed_feature_max_absolute_difference=max_feature,native_expert_marker_membership_discrepancies=hidden_flag_mismatch,
        primary_min_speed_mps=.25,domain_tolerance=1e-5,conventions="Principal steering branch uses observed signed end-speed and pre-step heading. "
        "At 0.25 m/s a step is 2.5 cm; below this scale near-zero yaw inverse is fragile. Sensitivity at 0.1, 0.5 and 1 m/s.",
        observable_inputs=["physical width","physical length","relative pose and heading","signed speed","history only where matched"],
        diagnostic_only_inputs=["C entity id","type","active_agent","mark_as_expert","expert_static membership","native validity"]))
    both={}
    for h,rows in visibility_results.items():
        total=Counter()
        for z in rows:total.update(z["counts"])
        both[h]=dict(counts=dict(total),ratios=ratios(total),
                     visible_new_per_window=quant([v for z in rows for v in z["entries"]]),
                     window_counts_by_new_neighbors=dict(Counter(v for z in rows for v in z["entries"])),
                     steps_from_first_observed_entry_to_collision=quant([v for z in rows for v in z["delays"]]),
                     by_scene=[{k:v for k,v in z.items() if k not in ("entries","delays")}|dict(ratios=ratios(z["counts"])) for z in rows])
    dump(RESULTS/"stage0_visibility.json",dict(status="PASS",radius_m=50,probe_scenes=len(manifest["scenes"]),
         convention="Nonterminal windows, exact native slot visibility and real world distance. Collision hook records first native SAT contact plus candidate overlap count; unique contact rates use unique-overlap events.",
         horizons=both))
    print(f"Native features verified (max error {max_feature:.3g}); {frames} transitions measured.",flush=True)


if __name__=="__main__":
    main()
