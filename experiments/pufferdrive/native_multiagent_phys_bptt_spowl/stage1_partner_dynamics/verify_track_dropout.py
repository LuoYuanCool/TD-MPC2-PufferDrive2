"""Audit frozen training-window Dropout identity invariance on actual slot reorders."""
import numpy as np
import torch
from stage1_paths import DATA,RESULTS,SEED,save,read
from partner_net import trajectory_dropout


def main():
    torch.set_num_threads(1)
    tr=np.load(DATA/"train/track.npy",mmap_mode="r")
    mat=np.load(DATA/"train/match.npy",mmap_mode="r")
    observed=np.zeros((3,3),np.int64)
    dropped={".10":np.zeros((3,2),np.int64),".15":np.zeros((3,2),np.int64)}
    rng=np.random.default_rng(SEED+73)
    slots=np.arange(31)
    for i in range(0,len(tr),512):
        x=np.array(tr[i:i+512],copy=True)
        seed=torch.tensor(rng.integers(0,2**31,(len(x),1)))
        anchor=x[:,0]
        home=torch.from_numpy(anchor)
        for k in range(3):
            new=x[:,k+1]
            link=(anchor[:,:,None]==new[:,None,:]) & (anchor[:,:,None]>=0)
            match=mat[i:i+512,k]
            assert np.array_equal(link.any(-1),match)
            new_slot=link.argmax(-1)
            moved=match&(new_slot!=slots[None])
            observed[k]+=(match.sum(),moved.sum(),len(x))
            for q,key in ((.1,".10"),(.15,".15")):
                value=trajectory_dropout(home,seed,q).numpy()
                next_value=trajectory_dropout(torch.from_numpy(new),seed,q).numpy()
                gathered=np.take_along_axis(next_value,new_slot,axis=-1)
                assert ((gathered==value)|~match).all()
                dropped[key][k]+=((moved&value).sum(),(match&value).sum())
    report=dict(status="PASS",track_key="Hungarian-chain identity hashed with one per-window seed",
                counts=[dict(step=k+1,matched=int(a),relocated=int(b),sequences=int(n),
                     dropped_relocated_10pct=int(dropped[".10"][k,0]),dropped_relocated_15pct=int(dropped[".15"][k,0]),
                     dropped_total_10pct=int(dropped[".10"][k,1]),dropped_total_15pct=int(dropped[".15"][k,1]))
                     for k,(a,b,n) in enumerate(observed)])
    save(RESULTS/"gate1_2_dropout_track_verification.json",report)
    print(f"Zero changed Dropout bits across all training Hungarian links, relocated counts {observed[:,1].tolist()}")


if __name__=="__main__":
    main()
