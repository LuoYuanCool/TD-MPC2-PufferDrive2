"""Frozen Replay and probe comparison. This phase never loads fixed validation anchors."""
from collections import defaultdict
import time
import numpy as np
import torch
from stage1_paths import OUT,RESULTS,DATA,MODES,read,save,open_snapshot,phys_params
from prepare_data import load_cache
from train_offline import to_batch,parameters,ratio
from graybox import wrap_angle


def checkpoint(mode):
    net=parameters(mode).cuda().eval()
    state=torch.load(OUT/"checkpoints"/f"{mode}.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(state["model"])
    return net


def q(a):
    a=np.concatenate(a) if a else np.array([])
    quant=np.percentile(a,[50,75,90,95,99]) if len(a) else [None]*5
    return dict(n=len(a),mean=float(a.mean()) if len(a) else None,
                **dict(zip(("p50","p75","p90","p95","p99"),map(lambda t:float(t) if t is not None else None,quant))))


def pool_ids(observation,enc,ids):
    p=observation[:,8:225].unflatten(-1,(31,7))
    feat=enc.partner_encoder(p)
    mx,idx=feat.max(dim=1)
    valid=(p[...,3]>1e-6).gather(-1,idx)
    tied=(feat==mx[:,None]).sum(1)>1
    entity=ids.gather(-1,idx).masked_fill(~valid,-1)
    assert torch.equal(entity>=0,valid)
    return entity,idx,tied


def route_counter(storage,obs,truth,enc,pred_ids,true_ids,previous_p,previous_t,h,mask):
    p,slotp,tp=pool_ids(obs[mask],enc,pred_ids[mask])
    t,slott,tt=pool_ids(truth[mask],enc,true_ids[mask])
    x=storage[h]
    pv,tv=previous_p[mask],previous_t[mask]
    values={"pred_vs_true_id_agreement":p==t,"pred_vs_true_slot_agreement":slotp==slott,
            "pred_temporal_flip":p!=pv,"true_temporal_flip":t!=tv,
            "pred_tie":tp,"true_tie":tt,"pred_empty_winner":p<0,"true_empty_winner":t<0,
            "both_valid":(p>=0)&(t>=0),
            "pred_vs_true_agreement_both_valid":(p==t)&(p>=0)&(t>=0),
            "pred_vs_true_agreement_untied":(p==t)&~(tp|tt),"both_untied":~(tp|tt)}
    for k,v in values.items():
        x[k]+=int(v.sum())
    x["comparisons"]+=p.numel()
    x["frames"]+=len(p)
    # All batches have the same static continuity mask until reporting.
    full_p,_,_=pool_ids(obs,enc,pred_ids)
    full_true,_,_=pool_ids(truth,enc,true_ids)
    return full_p,full_true


@torch.no_grad()
def evaluate(agent,phys,cache,mode,source):
    model=None if mode=="P0" else checkpoint(mode)
    encoder=agent.model._encoder["state"]
    isprobe=source=="probe"
    frame_metrics=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    event_metrics=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    routing=defaultdict(lambda:defaultdict(int))
    saturation=defaultdict(lambda:defaultdict(int))
    for a in range(0,len(cache["obs"]),64):
        d=to_batch(cache,slice(a,a+64),"cuda")
        obs=d["obs"][:,0]
        if model:
            hist,eff,mover=model.initial(obs,d["history"],d["has"],torch.zeros_like(d["has"]))
        if isprobe:
            root_ids=d["truth_track"][:,0].long()
            prev_p,_,_=pool_ids(obs,encoder,root_ids)
            prev_t=prev_p
        for j in range(5):
            h=j+1
            valid=d["valid"][:,j]
            if not valid.any():
                break
            truth=d["obs"][:,h]
            if model:
                obs,_,past,parts=model.advance(phys,obs,d["act"][:,j],hist,eff,mover)
                eff=(obs[:,8:225].unflatten(-1,(31,7))[...,3]>1e-6) if model.use_history else torch.zeros_like(eff)
                hist=torch.where(eff.unsqueeze(-1),past,0.)
                mv=mover&valid.unsqueeze(-1)&(obs[:,8:225].unflatten(-1,(31,7))[...,3]>1e-6)
                saturation[h]["mover"]+=int(mv.sum())
                saturation[h]["position"]+=int((mv&(parts[4].abs().amax(-1)>=.95)).sum())
                saturation[h]["yaw"]+=int((mv&(parts[5].abs()>=.95)).sum())
            else:
                obs=phys.step(obs,d["act"][:,j])[0]
            if isprobe and h<=3:
                # For padded invalid frames the C ids and observations are both
                # empty. Those rows never enter statistics at later horizons.
                prev_p,prev_t=route_counter(routing,obs,truth,encoder,root_ids,d["truth_track"][:,h].long(),
                                           prev_p,prev_t,h,valid)
            if h not in (1,3,5):
                continue
            pred=obs[:,8:225].unflatten(-1,(31,7))
            target=d["target"][:,j]
            eligible=d["match"][:,j]&valid.unsqueeze(-1)
            heading_ref=target[...,4:6]
            heading_pred=pred[...,4:6]
            dot=(heading_ref*heading_pred).sum(-1)
            cross=heading_ref[...,0]*heading_pred[...,1]-heading_ref[...,1]*heading_pred[...,0]
            missing=pred[...,3]<=1e-6
            angle=torch.where(missing,torch.pi,torch.atan2(cross,dot).abs())
            measures={"position_m":((pred[...,:2]-target[...,:2])*50.).norm(dim=-1),
                      "speed_mps":(pred[...,6]-target[...,6]).abs()*100.,
                      "heading_rad":angle,"heading_unit_l2":(heading_ref-heading_pred).norm(dim=-1),
                      "pred_missing":missing.float()}
            slices={"all":eligible,"has_prev":eligible&d["has"],"no_prev":eligible&~d["has"]}
            if isprobe:
                slices.update({key:eligible&(d["kind"]==i) for i,key in enumerate((
                    "vehicle","pedestrian","cyclist","stationary_expert_static","moving_expert_static","static"),1)})
            for label,mask in slices.items():
                for name,v in measures.items():
                    event_metrics[h][label][name].append(v[mask].cpu().numpy())
            zv=agent.model.encode(obs[valid],None)
            zt=agent.model.encode(truth[valid],None)
            pi=lambda z:agent.model._pi(z).chunk(2,-1)[0].tanh()
            flds={"partner_l2":(obs[valid,8:225]-truth[valid,8:225]).norm(dim=-1),
                  "latent_l2":(zv-zt).norm(dim=-1),"actor_l2":(pi(zv)-pi(zt)).norm(dim=-1)}
            has=d["ego_has"][valid]
            groups={"all":torch.ones_like(has),"has_prev":has,"no_prev":~has,
                    "has_matched_neighbor_history":d["has"][valid].any(-1),
                    "no_matched_neighbor_history":~d["has"][valid].any(-1)}
            if isprobe:
                groups.update({label:mask.any(-1)[valid] for label,mask in slices.items()
                               if label not in ("all","has_prev","no_prev")})
            for label,mask in groups.items():
                for name,value in flds.items():
                    frame_metrics[h][label][name].append(value[mask].cpu().numpy())
    def combine(tree):
        return {h:{label:{k:q(vals) for k,vals in fields.items()} for label,fields in groups.items()}
                for h,groups in tree.items()}
    output=dict(by_entity=combine(event_metrics),by_frame=combine(frame_metrics),
        residual_saturation={h:{key:ratio(x[key],x["mover"]) for key in ("position","yaw")} for h,x in saturation.items()})
    pool={}
    for h,counts in routing.items():
        d=counts["comparisons"]
        pool[h]={"frames":counts["frames"],"channel_comparisons":d}
        for k,x in counts.items():
            if k in ("frames","comparisons"):continue
            den=counts["both_valid"] if k.endswith("both_valid") else counts["both_untied"] if k.endswith("untied") and k!="both_untied" else d
            pool[h][k]=ratio(x,den)
    output["maxpool"]=pool
    return output


def selection(results):
    descriptors=read(OUT/"configs/protocol.json")["candidate_objectives_minimize"]
    vector={}
    for mode,data in results.items():
        r,p=data["holdout"],data["probe"]
        vector[mode]=np.array([r["by_entity"][1]["all"]["position_m"]["mean"],
            r["by_frame"][3]["all"]["actor_l2"]["p95"],r["by_frame"][3]["no_prev"]["actor_l2"]["p95"],
            p["by_entity"][3]["moving_expert_static"]["position_m"]["mean"],
            1.-p["maxpool"][3]["pred_vs_true_id_agreement"]["fraction"]])
    base=np.maximum(vector["P0"],1e-12)
    edges={a:[b for b,y in vector.items() if (x<=y).all() and (x<y).any()] for a,x in vector.items()}
    frontier=[m for m in vector if not any(m in dominated for dominated in edges.values())]
    scores={a:float((x/base).mean()) for a,x in vector.items()}
    historical=[m for m in frontier if m.startswith("P1_h1")]
    picked=[min(historical,key=scores.__getitem__)] if historical else []
    why={m:"lowest mean P0-normalized error among nondominated history models" for m in picked}
    if "P1_nohist" in frontier:
        picked.append("P1_nohist")
        why["P1_nohist"]="nondominated no-history trade-off"
    for m in historical:
        if m in picked:
            continue
        ref=vector[picked[0]]
        improvement=(ref-vector[m])/base
        if (improvement>=.05).any() and (improvement<=-.05).any():
            picked.append(m)
            why[m]="at least 5% of P0 scale gain and loss on distinct objectives relative to best-history"
    return dict(frontier=frontier,dominates=edges,objectives=descriptors,objective_vectors={k:v.tolist() for k,v in vector.items()},
                normalized_mean_scores=scores,candidates=picked,reasons=why,
                selection_sources=["disjoint Replay holdout","36 independent probe maps"],
                fixed_validation_used_for_selection=False)


def main():
    training=read(RESULTS/"gate1_2_training.json")
    assert training["status"]=="PASS"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    saved=open_snapshot()
    io,params=phys_params()
    from continue_training import construction
    from spowl_agent import initialize
    initialize()
    _,agent=construction(saved,params,"both",0.,False,compile=False)
    agent.model.eval()
    caches={k:load_cache(k) for k in ("holdout","probe")}
    result={}
    t=time.perf_counter()
    for m in MODES:
        result[m]={k:evaluate(agent,agent.physical,d,m,k) for k,d in caches.items()}
        print(f"{m}: both frozen sets evaluated ({time.perf_counter()-t:.1f}s elapsed)",flush=True)
        save(RESULTS/"gate1_3_offline.json",dict(models=result))
    pick=selection(result)
    save(OUT/"configs/Pstar.json",pick)
    save(RESULTS/"gate1_3_offline.json",dict(models=result,selection=pick,elapsed_seconds=time.perf_counter()-t,
         protocol="all 36 probe scenarios (all eligible anchors) and a shared scenario-covered sample of 6400 Replay holdout anchors; H>1 requires enough transitions; no tuning using fixed validation"))
    print(f"Offline Pareto frontier {pick['frontier']}. Frozen candidates {pick['candidates']}.",flush=True)


if __name__=="__main__":
    main()
