"""Attribution of the Stage 1 reward decision, without replaying any branches."""
from collections import Counter
import numpy as np
from setup4 import STAGE1,RESULTS,audit_assets,csv_read,save


def stats(x):
    q=np.percentile(x,[5,25,50,75,95])
    return dict(n=len(x),mean=float(x.mean()),median=float(q[2]),IQR=float(q[3]-q[1]),
                p5=float(q[0]),p25=float(q[1]),p75=float(q[3]),p95=float(q[4]),
                wins=int((x>1e-9).sum()),losses=int((x< -1e-9).sum()),ties=int((abs(x)<=1e-9).sum()))


def main():
    assets=audit_assets()
    data=csv_read(STAGE1/"results/gate1_3_native_branches.csv")
    methods=("P0","P1_h1_drop15","random_1","random_2")
    rows={m:{} for m in methods}
    for row in data:
        if row["horizon"]=="3" and row["channel"]=="reward" and row["method"] in methods and row["valid"]=="True":
            rows[row["method"]][row["scenario_id"]]=row
    ids=sorted(rows["P0"])
    assert len(ids)==79 and all(set(v)==set(ids) for v in rows.values())
    results={}
    per_scene={}
    for comparison, refs in (("P1_minus_P0",["P0"]),("P1_minus_random",["random_1","random_2"])):
        fields={}
        for field in ("native_ddr","smooth_reward","full_native_ddr"):
            dif=[]
            out={}
            for i,s in enumerate(ids):
                row=rows["P1_h1_drop15"][s]
                z=lambda fld,name:float(rows[name][s]["plus_"+fld])-float(rows[name][s]["base_"+fld])
                y=z(field,"P1_h1_drop15")-np.mean([z(field,m) for m in refs])
                sm=z("smooth_reward","P1_h1_drop15")-np.mean([z("smooth_reward",m) for m in refs])
                native=z("native_ddr","P1_h1_drop15")-np.mean([z("native_ddr",m) for m in refs])
                a=dict(scenario_id=s,tick=int(row["tick"]),stratum=row["stratum"],no_initial_history=row["tick"]=="0",
                       difference=float(y),smooth_delta=float(sm),native_prefix_delta=float(native),
                       proxy_disagreement=bool(np.sign(sm)!=np.sign(native)))
                out[s]=a
                dif.append(y)
            fields[field]=stats(np.array(dif))|{"worst5":sorted(out.values(),key=lambda x:x["difference"])[:5]}
            per_scene[f"{comparison}/{field}"]=out
        results[comparison]=fields
    save(RESULTS/"step4_0_stage1_reward_attribution.json",
         dict(status="PASS",verified_assets=assets,valid_scenes=len(ids),results=results,per_scene=per_scene,
              original_random_directions=2,sign="positive reward gain is improvement"))
    print("Step 4.0 complete: checkpoint verified and all 79 paired development records attributed.",flush=True)


if __name__=="__main__":
    main()
