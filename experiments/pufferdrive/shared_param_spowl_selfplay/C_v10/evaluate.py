"""C_v10 first-life evaluation. Branch labels never select a historical model."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v9.evaluate import MANIFESTS, N_CARS, LEGACY_PLACEHOLDERS, summarize, _rollout
from C_v8.evaluate import save_frames
from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, atomic_write_json
sys.path.insert(0,str(ROOT))

GROUPS = ('shared',*'RGWABCI')
STEPS = tuple(range(250000,300001,5000))


def checkpoint_path(group, step):
    if group not in GROUPS or step not in STEPS or (group=='shared') != (step==250000):
        raise ValueError(f'Invalid group or clock {group}@{step}')
    return ROOT/group/'checkpoints'/f'step-{step:08d}.pt'


def load_agent(group, step):
    import torch
    from C_v9.cv9_model import create_agent
    checkpoint = checkpoint_path(group, step)
    saved = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    if (saved['experiment'],saved['group'],saved['gradient_updates']) != ('C_v10',group,step):
        raise ValueError(f'Incorrect experiment, branch or clock in {checkpoint}')
    agent, cfg, _ = create_agent(saved['native_layout'], 'D', seed=EVAL_SEED, compile_flag=False)
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    assert agent.factor and agent.constrain_p and agent.mode=='fixed_length'
    sys.path.insert(0,str(ROOT))
    return agent,cfg


def folder(group,step,cohort='fixed',root=ROOT):
    return (root/group/'evaluations' if cohort=='fixed' else root/cohort/group)/str(step)


def setup(label):
    import common_sp, cv6_env
    common_sp.CACHE_DIR = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    common_sp.ensure_cache_env()
    cv6_env.ROOT = ROOT
    cv6_env.BUILD = ROOT/'build/evaluation'
    return common_sp.enforce_strict_fp32(EVAL_SEED,label=label)


def run(group,step,cohort):
    start = monotonic()
    if cohort!='fixed' and step!=300000:
        raise ValueError('Only final weights use independent cohorts')
    path=MANIFESTS.get(cohort,VAL_MAP_IDS_PATH)
    manifest=json.loads(path.read_text())
    maps = manifest if cohort=='fixed' else manifest['map_ids']
    expected = None
    if cohort!='fixed':
        expected={r['map_id']:(r['scenario_id'],int(r['target_track_id'])) for r in manifest['scenes']}
    checkpoint = checkpoint_path(group,step)
    out=folder(group,step,cohort)
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'default_actor.json'
    all_csv, targets_csv=out/'default_actor_all_vehicles.csv',out/'default_actor_targets.csv'
    m2=group=='R' and step in (260000,280000,300000)
    save_obs=group=='shared' or m2
    frames=folder(group,step,cohort,ROOT/'artifacts')/('m2_actions.npz' if m2 else 'first_life.npz')
    identity=dict(experiment='C_v10',architecture='V9-D',group=group,step=step,cohort=cohort,
                  checkpoint=str(checkpoint),background_checkpoint=str(checkpoint),mode='default_actor',
                  map_ids=maps,evaluation_seed=EVAL_SEED,map_manifest=str(path))
    if dest.exists():
        prior=json.loads(dest.read_text())
        if any(prior[k]!=v for k,v in identity.items()):
            raise ValueError(f'Previous evaluation differs at {dest}')
        if all_csv.exists() and targets_csv.exists() and (not save_obs or frames.exists()):
            return
    precision=setup(f'C_v10/eval/{cohort}/{group}/{step}')
    agent,cfg=load_agent(group,step)
    dt,rows,records=_rollout(agent,cfg,maps,expected,save_obs)
    targets=[r for r in rows if r['is_target']]
    tout=[r for r in targets if not r['starts_inside_goal_radius']]
    long=[r for r in rows if r['start_goal_distance']>=100]
    if (len(rows)!=N_CARS[cohort] or len(targets)!=256 or len({(r['scenario_id'],r['track_id']) for r in rows})!=len(rows)
        or (cohort=='fixed' and (len(tout),len(long))!=(224,272))):
        raise ValueError('First-life vehicle population differs')
    data=dict(**identity,route='Global',checkpoint_updates=step,precision=precision,training_cost_kind='frame',
              reward_discount=float(agent.discount),cost_discount=float(agent.cost_discount),
              policy='actor_only',condition_mode='default',dt=dt,all_agents=summarize(rows),
              all_outside=summarize([r for r in rows if not r['starts_inside_goal_radius']]),
              target_all=summarize(targets),target_outside=summarize(tout),long=summarize(long),
              short_mid=summarize([r for r in rows if r['start_goal_distance']<100]))
    for row in rows:
        for key in LEGACY_PLACEHOLDERS:
            del row[key]
    with TemporaryDirectory(dir=out) as tmp:
        for name,population in ((all_csv,rows),(targets_csv,targets)):
            path=Path(tmp)/name.name
            with path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(population[0]))
                w.writeheader()
                w.writerows(population)
            path.replace(name)
    if save_obs:
        if m2:
            records=[{k:r[k] for k in ('scenario_id','track_id','tick','action')} for r in records]
        save_frames(frames,records)
        data['m2_actions' if m2 else 'first_life']=str(frames.relative_to(ROOT))
    data['elapsed_seconds']=monotonic()-start
    atomic_write_json(dest,data)
    print(f"{cohort} {group} {step} safe {data['all_agents']['n_safe_success']}/{len(rows)}, "
          f"long {data['long']['n_safe_success']}/{len(long)}, outside {data['target_outside']['n_safe_success']}/{len(tout)}",flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group',choices=GROUPS,required=True)
    cli.add_argument('--step',type=int,choices=STEPS,required=True)
    cli.add_argument('--cohort',choices=('all',*N_CARS),default='all')
    args=cli.parse_args()
    cohorts=list(N_CARS) if args.step==300000 else ['fixed']
    for cohort in cohorts if args.cohort=='all' else [args.cohort]:
        run(args.group,args.step,cohort)
