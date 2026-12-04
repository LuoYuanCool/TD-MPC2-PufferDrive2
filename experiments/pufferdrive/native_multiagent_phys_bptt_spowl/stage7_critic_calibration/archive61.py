"""Pair the archived historical results by both identities before working with reproductions."""
import csv
import json
from pathlib import Path
from collections import Counter
from datetime import datetime
OUT=Path(__file__).resolve().parent
S5=OUT.parent/'stage5_mppi_and_critic_cal'
S6=OUT.parent/'stage6_hybrid_phys_mppi'
def read(p):return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def key(r):return (r['scenario_id'],r['target_track_id'])
def flags(r):return tuple(bool(r[k]) for k in ('success','collision_rate','offroad_rate','timeout_rate'))
def outcome(r):
    s,c,o,t=flags(r)
    return ('goal' if s else 'timeout' if t else 'other')+('+collision' if c else '')+('+offroad' if o else '')
def main():
    hist=read(S6/'configs/cohorts.json')['history']
    raw={};rows=[]
    for kind in ('P0','P1'):
        counts=Counter();blocks=[]
        for off in range(0,256,16):
            name=f'{off:03d}.json'; pa=S5/'data'/f'pre_{kind}_h5'/name;pb=S6/'blocks/history'/f'{kind}_A_h5'/name
            a={key(r):r for r in read(pa)}; b={key(r):r for r in read(pb)}
            assert a.keys()==b.keys()=={key(r) for r in hist[off:off+16]}
            equal=0
            for i,ref in enumerate(hist[off:off+16]):
                x,y=a[key(ref)],b[key(ref)]
                assert x['map_id']==y['map_id']==ref['map_id'] and x['start_goal_distance']==y['start_goal_distance']
                same=x['ddr_episode_return']==y['ddr_episode_return'];equal+=int(same)
                counts['stage5_safe']+=int(x['safe_success']);counts['stage6_safe']+=int(y['safe_success'])
                counts['any_outcome_flip']+=int(flags(x)!=flags(y));counts['safe_flip']+=int(x['safe_success']!=y['safe_success'])
                if flags(x)!=flags(y):
                    rows.append(dict(kind=kind,offset=off,lane=i,map_id=ref['map_id'],scenario_id=key(ref)[0],target_track_id=key(ref)[1],stage5=outcome(x),stage6=outcome(y),stage5_safe=x['safe_success'],stage6_safe=y['safe_success']))
            blocks.append({'offset':off,'equal_returns':equal,'stage6_write':datetime.fromtimestamp(pb.stat().st_mtime).isoformat()})
        raw[kind]=dict(counts=counts,blocks=blocks)
    write(OUT/'results/archive_h5.json',raw)
    with (OUT/'results/outcome_flips_h5.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    gate=read(S5/'results/gate_a.json'); audit=read(S5/'results/planner_terminal_audit.json'); cfg=read(S5/'configs/protocol.json')
    assert gate['tests'] and set(audit['models'])=={'implicit','P0','P1'}
    # This specification is sealed before model fitting or access to the new audit data.
    protocol=dict(original=cfg['gate_A'],original_result=gate['tests'],original_audit=cfg['audit'],cost_limit=cfg['cost_limit'],source=['configs/protocol.json','results/gate_a.json','results/planner_terminal_audit.json'],population='cal_audit deterministic Actor only, all actual states and real H3 endpoint cohort t>=3; thresholds and strict lower CI comparator unchanged',reference='natural termination: full observed return; timeout: target-bootstrapped on last pre-reset observation. Q-G_finite is descriptive for timeouts. Primary common reference uses frozen pre-calibration targets for pre/post; additionally report moving EMA-target bootstrap.',labels='deterministic Actor and post-prefix continuation: MC with target tail on timeout; stochastic and early prefix: one-step target; last prefix action: MC with deterministic continuation',selection='cal_val only; never cal_audit; no model or threshold selection on audits',training_ensemble='native stochastic reward target min of two decoded heads, original cost target aggregate; five independent two-hot losses',eval_ensemble='mean of five individually decoded online heads; target-tail reference uses explicit target operator',tests={'PASS':'both deterministic cohorts meet all original numerical criteria on the corrected reference','FAIL':'a defined criterion fails','INCONCLUSIVE':'required statistic or its CI undefined and no measured failure'},audit_scope='terminal severity is reported separately from Gate A, as in Stage 5; no subsequent stage authorized',interval='20000 scene-cluster paired bootstrap draws for audit; all candidate metrics within each cluster retained')
    path=OUT/'configs/critic_calibration_gate_a.json'
    if path.exists():assert read(path)==protocol
    else:write(path,protocol)
if __name__=='__main__':main()
