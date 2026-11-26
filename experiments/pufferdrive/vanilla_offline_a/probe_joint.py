"""Paired forward-only probes and a fresh sample of the sealed pools, written only under A."""
import argparse
import dataclasses
from offline_common import *
from replay_mix import FrozenReplay
from trainer.pufferdrive import BatchedReplay
import probes as reference
from common import math as tdmath
from tdmpc2 import TDMPC2

OUT=A/"probes"
def prepare():
    reference.DEST=OUT
    reference.INPUTS=OUT/"fixed-teacher-states.pt"
    return reference.prepare_inputs()

def pool_probe():
    cfg=dataclasses.replace(config(A,ppr=True),batch_size=128)
    saved=load(PPR/"checkpoints/resume.pt")
    online=BatchedReplay(cfg)
    online.restore(saved)
    frozen=FrozenReplay(cfg,OFFLINE/"manifest.json",online._storage_device)
    torch.manual_seed(119745)
    result={}
    for key,storage in (("ppo",frozen),("online",online)):
        pos=neg=hits=0
        total=0.
        location=np.zeros(cfg.horizon,dtype=np.int64)
        for _ in range(10):
            batch=storage.sample_updates(10)
            reward=batch["reward"][:,1:]
            assert tuple(reward.shape)==(10,3,128) and torch.isfinite(reward).all()
            pos+=int((reward>0).any(dim=1).sum())
            neg+=int((reward<-.1).any(dim=1).sum())
            total+=float(reward.double().sum())
            goal=(reward==1.) & (batch["terminated"][:,1:]>0)
            if (goal.sum(dim=1)>1).any():raise RuntimeError("Window crosses a native goal")
            hits+=int(goal.any(dim=1).sum())
            location+=goal.sum(dim=(0,2)).cpu().numpy()
        result[key]=dict(positive_windows_per_half=pos/100,negative_windows_per_half=neg/100,
             positive_window_fraction=pos/12800,negative_window_fraction=neg/12800,
             mean_step_reward=total/(100*128*3),plus_one_windows=hits,
             plus_one_by_position=location.tolist(),plus_one_position_fractions=(location/hits).tolist() if hits else [])
    state=dict(step=saved["step"],updates=saved["updates"],replay_episodes=saved["episodes"],
               physical_rows=saved["buffer"]["_storage"]["_storage"]["obs"].shape[0],
               model_entries=len(saved["model"]),size_bytes=(PPR/"checkpoints/resume.pt").stat().st_size,
               live_scenes=len(saved["simulator"]["maps"]),milestones=[p.name for p in sorted((PPR/"checkpoints").glob("step-*.pt"))],
               resume=str(PPR/"checkpoints/resume.pt"),state_fields=list(saved))
    atomic_json(A/"logs/ppr-pause.json",state)
    atomic_json(OUT/"batch.json",dict(online_snapshot_ego_steps=saved["step"],sample_seed=119745,batches=100,
                windows_per_half=128,horizon=3,**result))
    print("Snapshot and two pools",state["step"],result,flush=True)

@torch.no_grad()
def forward(name,path,data):
    cfg=dataclasses.replace(config(A,ppr=True),compile=False)
    model=TDMPC2(cfg);model.load(load(path));model.model.eval().requires_grad_(False)
    world=model.model
    g=data["goal"];gs=world.encode(g["obs"].cuda(),None)
    rew=tdmath.two_hot_inv(world.reward(gs,g["action"].cuda(),None),cfg).flatten()
    c=data["critic"];z=world.encode(c["obs"].cuda(),None);a=c["action"].cuda()
    brake=a.clone();brake[:,0]=-1
    actor=world.pi(z,None)[1]["mean"]
    h=data["critic_heads"].cuda()
    def q(action):return reference.q_values(model,z,action).gather(1,h).mean(1)
    qp,qb,qa=q(a),q(brake),q(actor);diff=qp-qb
    result=dict(weights=str(path),reward=dict(n=len(rew),mean=rew.mean().item(),maximum=rew.max().item(),
        over_half=int((rew>.5).sum()),fraction_over_half=(rew>.5).float().mean().item()),
        critic=dict(n=len(qp),q_ppo=qp.mean().item(),q_brake=qb.mean().item(),delta_mean=diff.mean().item(),
                   delta_median=float(np.median(diff.cpu().numpy())),delta_positive=int((diff>0).sum()),
                   delta_positive_fraction=(diff>0).float().mean().item()),
        actor=dict(long_mean=actor[:,0].mean().item(),long_below_zero=(actor[:,0]<0).float().mean().item(),
                   long_below_minus_half=(actor[:,0]<-.5).float().mean().item(),mse_ppo=(actor-a).square().mean().item(),q_actor=qa.mean().item()))
    def rows(packet,**columns):
        fields={k:v.cpu().tolist() for k,v in columns.items()}
        return [dict(**record,**{k:v[i] for k,v in fields.items()}) for i,record in enumerate(packet["records"])]
    atomic_csv(OUT/(name+"-reward.csv"),rows(g,predicted_reward=rew))
    atomic_csv(OUT/(name+"-critic-actor.csv"),rows(c,q_ppo=qp,q_brake=qb,delta=diff,actor_long=actor[:,0],actor_steer=actor[:,1],
                q_actor=qa,ppo_long=a[:,0],ppo_steer=a[:,1],head_i=h[:,0],head_j=h[:,1]))
    atomic_json(OUT/(name+".json"),result)
    print(name,result,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--final",action="store_true");args=ap.parse_args()
    initialize()
    if not args.final and not (OUT/"batch.json").exists():pool_probe()
    physical=reference.mapping();data=prepare()
    atomic_json(OUT/"population.json",dict(action_mapping=physical,eligible_nonterminal=data["nonterminal_population"],selected_nonterminal=500,
        outside_scenes=data["outside_scenes"],pre_action_plus_one=len(data["goal"]["obs"]),seed=data["state_sample_seed"],
        evaluation_seed=data["eval_seed"],q="pairwise mean of the same two distinct online heads per state, action and model",
        signed_reverse_states=sum(row["speed_before_signed"]<0 for row in data["critic"]["records"])))
    models=[("a-final",A/"checkpoints/final.pt")] if args.final else [
        ("ppr-100k",PPR/"checkpoints/step-00100000.pt"),("ppr-500k",PPR/"checkpoints/step-00500000.pt")]
    for name,path in models:
        if not (OUT/(name+".json")).exists():forward(name,path,data)
if __name__=="__main__":main()

