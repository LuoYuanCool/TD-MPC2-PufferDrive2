"""Event prediction at the next executed action, and termination on the arriving latent."""
from stage_common import *
import torch.nn.functional as F
from torch import nn

EVENTS=("collision","offroad","goal")
KINDS=("real","imagined_1","imagined_2","imagined_3")
EPOCHS=35
SIZE=512


@torch.no_grad()
def extract(agent):
    model=agent.model
    observer=FinalRound(agent)
    packs=[]
    weight=load(PPO_WEIGHT)
    assert weight["ego_steps"]==10_000_000 and weight["model"]["policy.log_std"].shape==(2,)
    del weight
    reference=scene_table(OLD/"replay_scenes.csv")
    for offset in range(0,256,GROUP):
        d=read_group(offset);length=d["length"]
        selected=np.full((GROUP,90,3),np.nan,np.float32)
        for t in range(int(length.max())):
            on=length>t
            torch.manual_seed(SEED+offset*1000+t)
            action,_,seq,_=observer(*block_inputs(d,t))
            np.testing.assert_array_equal(array(action)[on],d["mppi"][on,t])
            np.testing.assert_array_equal(array(seq)[on],d["plan"][on,t])
            selected[on,t]=array(observer.selected_p)[on]
            np.testing.assert_array_equal((selected[on,t]<=.5).all(1),d["plan_values"][on,t,1].astype(bool))
        for lane,mid in enumerate(d["map_id"]):
            n=int(length[lane]);obs=torch.as_tensor(d["obs"][lane,:n+1],device="cuda")
            z=model.encode(obs,None);action=torch.as_tensor(d["mppi"][lane,:n],device="cuda")
            im=np.full((n,3,agent.cfg.latent_dim),np.nan,np.float32)
            pi=np.full((n,3),np.nan,np.float32)
            zh=z[:-1]
            for h in range(3):
                if h>=n:break
                if h:zh=zh[:-1]
                zh=model.next(zh,action[h:],None)
                im[:n-h,h]=array(zh)
                pi[:n-h,h]=array(model.termination(zh,None)).ravel()
            pack=dict(map_id=np.full(n,mid),scenario_id=np.full(n,reference[int(mid)]["scenario_id"]),
                tick=np.arange(n),remaining=n-np.arange(n),z_before=array(z[:-1]),z_after=array(z[1:]),
                z_imagined=im,act=array(action),a_ppo=d["ppo"][lane,:n],labels=np.stack([d[k][lane,:n] for k in EVENTS],axis=1),
                p_real_before=array(model.termination(z[:-1],None)).ravel(),p_real_after=array(model.termination(z[1:],None)).ravel(),
                p_imagined=pi,p_selected=selected[lane,:n])
            packs.append(pack)
        if offset%64==48:print(f"Read original selected MPPI gates and frozen latents {offset+16}/256",flush=True)
    vec={k:np.concatenate([p[k] for p in packs]) for k in packs[0]}
    np.savez(RAW/"frozen_latents.npz",**vec)
    return vec


def distribution(p):
    if not len(p):return dict(n=0)
    q=np.quantile(p,[.95,.99])
    return dict(n=len(p),mean=float(np.mean(p,dtype=np.float64)),p95=float(q[0]),p99=float(q[1]),max=float(p.max()),
                calls=int((p>.5).sum()),trigger_rate=float((p>.5).mean()))


def term_stats(p,y):
    pred=p>.5
    pos=int(y.sum());neg=int((~y).sum())
    return dict(distribution=distribution(p),given_goal=distribution(p[y]),given_non_goal=distribution(p[~y]),
                goal_pr_auc=binary_metrics(y,p)["pr_auc"],non_goal_pr_auc=binary_metrics(~y,1.-p.astype(float))["pr_auc"],
                recall=float(pred[y].mean()) if pos else None,non_goal_fpr=float(pred[~y].mean()) if neg else None,
                non_goal_recall=float((~pred[~y]).mean()) if neg else None)


def termination(v):
    labels=v["labels"][:,2]
    term=dict(real_pre_unlabelled=distribution(v["p_real_before"]),real_post=term_stats(v["p_real_after"],labels),
              executed={},selected={},selected_valid_factual_action={})
    # A label describes the action that produced the state given to the termination head.
    for h in range(3):
        valid=v["remaining"]>=h+1
        i=np.flatnonzero(valid); y=labels[i+h]
        assert np.all(v["map_id"][i]==v["map_id"][i+h])
        term["executed"][str(h+1)]=term_stats(v["p_imagined"][i,h],y)
        term["selected"][str(h+1)]=distribution(v["p_selected"][:,h])
        if h==0:term["selected_valid_factual_action"]["1"]=term_stats(v["p_selected"][:,0],labels)
    # Factual labels for a selected plan at depth >1 exist only where its full
    # action prefix coincides with the controls that were actually executed.
    planned=[]
    for offset in range(0,256,GROUP):
        d=read_group(offset)
        planned.extend(d["plan"][i,:int(n)] for i,n in enumerate(d["length"]))
    plans=np.concatenate(planned)
    same=np.ones(len(labels),bool)
    term["selected_prefix_matches"]={}
    term["selected_vs_subsequent_observed_outcome"]={}
    for j in range(3):
        valid=np.flatnonzero(v["remaining"]>=j+1)
        same[valid]&=np.all(plans[valid,j]==v["act"][valid+j],axis=1)
        factual=valid[same[valid]]
        depth=str(j+1)
        term["selected_prefix_matches"][depth]=dict(valid_origins=len(valid),exact_matches=len(factual))
        if len(factual):
            term["selected_valid_factual_action"][depth]=term_stats(v["p_selected"][factual,j],labels[factual+j])
        term["selected_vs_subsequent_observed_outcome"][depth]=term_stats(v["p_selected"][valid,j],labels[valid+j])
    term["selected_any_cutoff"]=float((v["p_selected"]>.5).any(1).mean())
    mask=v["remaining"]>=3
    term["matched_complete_3_steps"]=dict(n=int(mask.sum()), executed_any_cutoff=float((v["p_imagined"][mask]>.5).any(1).mean()),
        selected_any_cutoff=float((v["p_selected"][mask]>.5).any(1).mean()))
    return term


def train_probes(v):
    scene_ids=np.unique(v['scenario_id'])
    rng=np.random.default_rng(SEED)
    shuffled=rng.permutation(scene_ids)
    train_s,test_s=shuffled[:204],shuffled[204:]
    assert len(set(train_s)&set(test_s))==0 and len(test_s)==52
    split=dict(seed=SEED,train=train_s.tolist(),test=test_s.tolist())
    atomic_json(RAW/"scene_split.json",split)
    output={};state={};predictions={}
    for h,label in enumerate(KINDS):
        src=np.flatnonzero(v["remaining"]>=h+1)
        ix=src+h
        assert np.array_equal(v["scenario_id"][src],v["scenario_id"][ix])
        z=v["z_before"][ix] if h==0 else v["z_imagined"][src,h-1]
        x=torch.from_numpy(np.column_stack((z,v["act"][ix]))).cuda()
        isin=np.isin(v["scenario_id"][ix],train_s)
        trg=torch.as_tensor(v["labels"][ix].astype(np.float32),device=x.device)
        xt,yt=x[isin],trg[isin]
        mu,sd=xt.mean(0),xt.std(0,unbiased=False).clamp_min(1e-5)
        xt=(xt-mu)/sd;xv=(x[~isin]-mu)/sd;yv=v["labels"][ix[~isin]]
        w=(len(yt)-yt.sum(dim=0))/yt.sum(dim=0)
        output[label]=dict(train_n=len(xt),test_n=len(xv),train_positives=yt.sum(dim=0).int().tolist(),test_positives=yv.sum(0).tolist())
        state[label]=dict(train_mean=mu.cpu(),train_std=sd.cpu(),pos_weight=w.cpu(),heads={})
        predictions[label+"_row"]=ix[~isin]
        for family in ("linear","mlp"):
            # Three independent classifiers, including independent hidden layers for the MLP.
            torch.manual_seed(SEED)
            nets=nn.ModuleList([nn.Linear(x.shape[1],1) if family=="linear" else
                nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,1)) for _ in EVENTS]).cuda()
            opt=torch.optim.Adam(nets.parameters(),lr=.001)
            gen=torch.Generator(device=xt.device).manual_seed(SEED)
            for _ in range(EPOCHS):
                for idx in torch.randperm(len(xt),device=xt.device,generator=gen).split(SIZE):
                    logits=torch.cat([head(xt[idx]) for head in nets],dim=1)
                    loss=F.binary_cross_entropy_with_logits(logits,yt[idx],pos_weight=w)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            with torch.no_grad():
                scores=array(torch.cat([head(xv) for head in nets],dim=1))
            predictions[label+"_"+family]=scores
            state[label]["heads"][family]={k:p.cpu() for k,p in nets.state_dict().items()}
            output[label][family]={name:binary_metrics(yv[:,j],scores[:,j]) for j,name in enumerate(EVENTS)}
        print(label,"held-out",output[label]["test_n"],"positives",output[label]["test_positives"],flush=True)
    torch.save(state,RAW/"probe_heads.pt")
    np.savez_compressed(RAW/"heldout_predictions.npz",**predictions)
    return output


def main():
    agent=make_agent()
    path=RAW/"frozen_latents.npz"
    v=dict(np.load(path)) if path.exists() else extract(agent)
    values=train_probes(v)
    atomic_json(ROOT/"latent.json",dict(split="raw/scene_split.json",split_seed=SEED,scenes=[204,52],events=list(EVENTS),
        checkpoints=dict(tdmpc2=str(TD_WEIGHT),reference_ppo=str(PPO_WEIGHT)),
        reference_actions="Archived same-state tanh(mean) from this target PPO checkpoint, with its own LSTM advanced in original scene order. Source: diagnostics_tdmpc2_10m/raw/replay-*.npz, field ppo.",
        feature_alignment="Pre-action features use the same actual action and outgoing event at target time s. At depth k, start from real z_(s-k) and apply the k recorded preceding actions; no reset crossing.",
        termination_alignment="Real post-state and executed-action imagined depth k correspond to the event of a_(t+k-1). Real pre-state distribution is also given. Selected MPPI plans have factual labels wherever the full action prefix matches the executed controls. Statistics against all subsequent observed outcomes are associations for differing prefixes.",
        metrics="PR-AUC is average precision, ties grouped; trapezoidal PR area also stored. Recall is at best held-out F1, ties favor higher recall. AP uses both classes; conditional probability/call rates reported separately.",
        fitting=dict(epochs=EPOCHS,batch=SIZE,adam_lr=.001,train_only_standardization=True,loss="BCEWithLogitsLoss training negatives/positives per event",history_used="frozen checkpoint only"),
        frozen_examples=len(v["act"]),probe=values,termination=termination(v)))
    print("Stage 1 finished",flush=True)

if __name__=="__main__":
    main()
