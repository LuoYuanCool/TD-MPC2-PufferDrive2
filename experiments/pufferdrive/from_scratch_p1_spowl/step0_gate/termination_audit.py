"""Check lifecycle annotations without altering Replay or native C."""
import numpy as np
from assets import OUT,stats,write

with np.load(OUT/'check01_replay_anchors.npz') as a:
    obs,term,event,ids=[a[k] for k in ('obs','terminated','event','scenario_id')]
old,post=obs[:,:-1],obs[:,1:]
term=term[:,1:].astype(bool)
event=event[:,1:]
goal=(np.linalg.norm(post[...,:2],axis=-1)*200<2)&(abs(post[...,2])*100<=100)
original=old[...,6]==0
result={}
for tag,mask in [('full_replay',np.ones_like(term)),('original_life',original),('respawn_life',~original)]:
    repeated=np.broadcast_to(ids[:,None],mask.shape)[mask]
    result[tag]=dict(n=int(mask.sum()),goal=int((goal&mask).sum()),terms=int((term&mask).sum()),
        disagreements=int(np.count_nonzero(mask&(goal!=term))),incidents=int((mask&(event!=0)).sum()),
        incident_and_goal=int((mask&(event!=0)&term).sum()),agreement=stats((goal==term)[mask],repeated))
result['rule']=('Native reach uses distance < 2 m, speed <= 100 m/s, and !current_goal_reached. '
                'Replay does not contain the post-respawn armed latch. Original-life eligible states have obs[6]==0. '
                'The physical actor explicitly uses phys.active at t=0 and never imagines respawn; '
                'native Replay keeps the exact terminated labels and incidents do not clear the imagined alive mask.')
write('termination_lifecycle.json',result)
