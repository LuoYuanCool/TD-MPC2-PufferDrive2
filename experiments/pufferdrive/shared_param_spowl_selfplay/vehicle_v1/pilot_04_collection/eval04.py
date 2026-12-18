"""Isolated deterministic Actor evaluation for the fourth vehicle pilot."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import eval02 as prior
from vehicle_v1.pilot_03_actor import eval03
from common_sp import EVAL_SEED, atomic_write_json, enforce_strict_fp32
from C_v11.readout import load_for_eval
from pilot_model import create_agent, policy_actions
from ema04 import live


ROOT = Path(__file__).resolve().parent
EXPERIMENT = 'vehicle_v1/pilot_04_collection'
GROUPS = ('M25', 'A0')
START = 330000
STEPS = (START, 340000, 345000, 350000)
PREFIX = {'encoder': '_encoder.state.', 'actor': '_pi.'}


def path_for(group, step, kind):
    assert group in GROUPS and step in STEPS and kind in ('step', 'ema', 'obs')
    if (group, step, kind) == ('M25', START, 'step'):
        return eval03.checkpoint('R0', START)
    return ROOT / group / 'checkpoints' / f'{kind}-{step:08d}.pt'


def read(path):
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def load_policy(path, group=None, step=None):
    """Load a standard raw or exported Actor weight in an independent process."""
    saved = read(path)
    step = saved['gradient_updates'] if step is None else step
    group = saved['group'] if group is None else group
    legacy = group in ('M25', 'R0') and step == START
    source = (eval03.EXPERIMENT, 'R0') if legacy else (EXPERIMENT, group)
    spec = saved['spec']
    assert (legacy or group in GROUPS) and step in STEPS
    assert (saved['experiment'], saved['group']) == (spec['experiment'], spec['group']) == source
    assert (saved['route'], spec['seed'], spec['method']) == ('Global', 1, 'D')
    counts = dict(gradient_updates=saved['gradient_updates'], readout_updates=saved['readout']['updates'])
    assert counts['gradient_updates'] == counts['readout_updates'] == saved['readout_updates'] == step
    ag, cfg, _ = create_agent(saved['native_layout'], 'D', seed=1, compile_flag=False)
    ag.cfg = cfg = replace(cfg, work_dir=str(ROOT), drive_output=str(ROOT))
    ag.load(saved)
    ag.scale.load_state_dict(saved['scale'])
    ag.model.eval()
    counts['actor_updates'] = int(ag.model.actor_update_count)
    assert counts['actor_updates'] == step
    assert ag.branch == 'I' and ag.factor and ag.constrain_p and ag.mode == 'fixed_length'
    assert np.isclose(float(ag.discount), .95) and np.isclose(float(ag.cost_discount), .997)
    assert ag.scale.value.item() > 0
    load_for_eval(saved['readout'], ag.device)
    # Confirm that the actual inference path saw the raw checkpoint (including fixed buffers).
    for k, t in ag.model.state_dict().items():
        if k.startswith(tuple(PREFIX.values())):
            assert torch.equal(t.detach().cpu(), saved['model'][k]), k
    return ag, cfg, counts


@torch.no_grad()
def apply_shadow(ag, group, step):
    """In the evaluation process only, replace the exact inference parameters by name."""
    assert not ag.model.training and int(ag.model.actor_update_count) == step
    state = read(path_for(group, step, 'ema'))
    assert (state['experiment'], state['group'], state['step']) == (EXPERIMENT, group, step)
    assert (state['start'], state['ema_count'], state['half_life']) == (START, step-START, 2000)
    shadow = state['shadow']
    params = live(ag.model)
    inference = {k:p for k,p in ag.model.named_parameters()
                 if k.startswith(tuple(PREFIX.values())) and p.requires_grad and p.is_floating_point()}
    assert params.keys() == inference.keys() == shadow.keys() == set(state['keys'])
    assert len(state['keys']) == len(inference) > 0 and all(inference[k] is p for k,p in params.items())
    buffers = {k:x.detach().cpu().clone() for k,x in ag.model.named_buffers()
               if k.startswith(tuple(PREFIX.values()))}
    norms = {}
    for k,p in params.items():
        x = shadow[k]
        assert p.dtype == x.dtype == torch.float32 and p.shape == x.shape and torch.isfinite(x).all(), k
        norms[k] = float((p.detach().cpu().double() - x.double()).norm())
        p.copy_(x)
    actual = ag.model.state_dict()
    for k,t in shadow.items():
        assert torch.equal(t, actual[k].detach().cpu()), k
    for k,t in buffers.items():
        assert torch.equal(t, actual[k].detach().cpu()), k
    diff = {name+'_l2': float(np.linalg.norm([v for k,v in norms.items() if k.startswith(pref)]))
            for name,pref in PREFIX.items()}
    if step == START:
        assert all(v == 0 for v in diff.values()), diff
    return dict(ema_count=state['ema_count'], verified_keys=len(shadow), verified_buffers=list(buffers),
                per_key_raw_diff_l2=norms, **diff)


def probe_actions(ag, group):
    """Evaluate the saved, finite 330K observation batch without using training RNG."""
    x = read(path_for(group, START, 'obs'))
    assert x.ndim == 2 and x.shape[1] == 1126 and len(x) and torch.isfinite(x).all()
    assert not ag.model.training
    with torch.random.fork_rng(devices=[ag.device]):
        a = policy_actions(ag, x, deterministic=True)
    assert a.shape == (len(x), 2) and np.isfinite(a).all() and np.abs(a).max() <= 1
    return a


def compare_actions(ag, group, step, identity):
    raw = probe_actions(ag, group)
    record = apply_shadow(ag, group, step)
    ema = probe_actions(ag, group)
    err = np.abs(ema.astype(np.float64) - raw)
    l2 = np.linalg.norm(err, axis=1)
    assert np.isfinite(l2).all()
    if step == START:
        assert np.array_equal(raw, ema)
    record.update(identity=identity, group=group, step=step, obs_count=len(raw),
                  obs_hash=prior.digest(path_for(group, START, 'obs')), action_max_abs=float(err.max()),
                  action_l2_mean=float(l2.mean()), action_l2_max=float(l2.max()),
                  action_l2_p95=float(np.quantile(l2, .95)), actions_changed=int((l2 > 0).sum()),
                  all_keys_exact=True, passed=True)
    return record


def files():
    hashes = eval03.files()
    for p in ('eval04.py','ema04.py','local04.py','run.sh'):
        hashes[str(ROOT/p)] = prior.digest(ROOT/p)
    return hashes


def identify(group, step, variant):
    path = path_for(group, step, 'step')
    identity = dict(experiment=EXPERIMENT, group=group, step=step, variant=variant,
                    checkpoint=str(path), weight_hash=prior.digest(path), code=files(),
                    seed=1, eval_seed=EVAL_SEED, mode='A', scope='all', background='same rule',
                    planning=False, route='Global', preference='default', torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(0))
    if variant == 'ema':
        side = path_for(group, step, 'ema')
        identity.update(ema_checkpoint=str(side), ema_hash=prior.digest(side), ema_count=step-START)
    return identity


def sanity_action_check(group):
    """Run in a standalone process. This loads weights, never an evaluation scenario."""
    start = perf_counter()
    enforce_strict_fp32(EVAL_SEED, label=f'{group}/330000/initial EMA')
    identity = identify(group, START, 'ema')
    identity['source_experiment'] = eval03.EXPERIMENT if group=='M25' else EXPERIMENT
    ag, _, counts = load_policy(identity['checkpoint'], group, START)
    record = compare_actions(ag, group, START, identity)
    record.update(**counts, seconds=perf_counter()-start, closed_loop_configs=0)
    path = ROOT / 'reports' / f'{group}_330k_init.json'
    atomic_write_json(path, record)
    print(path, record['verified_keys'], record['obs_count'], 'max action difference', record['action_max_abs'])
    return record


def run(group, step, cohort, variant):
    if group not in GROUPS or cohort not in prior.orig.COHORTS or step not in STEPS or (
            variant not in ('raw','ema')) or (step == START and (group,variant) != ('A0','raw')):
        raise ValueError(f'Outside pilot 04 evaluation plan: {group}@{step} {cohort} {variant}')
    path = ROOT.parent / 'manifests' / f'{cohort}.json'
    manifest = json.loads(path.read_text())
    identity = identify(group, step, variant)
    identity.update(cohort=cohort, manifest_hash=prior.digest(path))
    out = ROOT/'eval'/group/str(step)/cohort/variant/'A_all'
    if out.exists():
        data = json.loads((out/'summary.json').read_text())
        assert data['identity'] == identity and all(data[k]==step for k in (
            'gradient_updates','actor_updates','readout_updates')), out
        assert data['checks'] == {k: prior.digest(out/k) for k in eval03.OUTPUTS}, out
        prior.check_csv(out/'vehicles.csv',manifest)
        print('verified',out)
        return
    start = perf_counter()
    precision = enforce_strict_fp32(EVAL_SEED, label='/'.join(out.parts[-5:]))
    torch.cuda.reset_peak_memory_stats()
    ag, cfg, counts = load_policy(identity['checkpoint'], group, step)
    scale = float(ag.scale.value.item())
    verified = {}
    if variant == 'ema':
        if step == 340000 and cohort == 'fixed':
            verified = compare_actions(ag, group, step, identity)
            report = ROOT/'reports'/f'{group}_340k_ema.json'
            atomic_write_json(report, verified)
            print(report, 'raw-EMA L2', {k:verified[k] for k in ('encoder_l2','actor_l2','action_l2_mean')})
        else:
            verified = apply_shadow(ag, group, step)
    assert Path(cfg.drive_validation_dir).resolve() == Path(manifest['map_dir']).resolve()
    maps = manifest['map_ids']
    expected = {r['map_id']:r for r in manifest['scenes']}
    assert len(maps) == len(set(maps)) == len(expected) == 256
    rows, frames, actions, plan, times, diag = prior.rollout(
        cfg.drive_validation_dir, maps, cfg.drive_workers, ag, expected,
        planner=None, cohort=cohort, mode='A', scope='all', geometry=False)
    assert not plan and all(t['n']==0 for t in times) and scale == float(ag.scale.value.item())
    populations = dict(all_agents=rows, long=[r for r in rows if r['start_goal_distance']>=100],
                       target=[r for r in rows if r['is_target']],
                       outside_target=[r for r in rows if r['is_target'] and not r['starts_inside_goal_radius']])
    data = dict(identity=identity, precision=precision, scale=scale, geometry=diag, planner={},
                ema_check=verified, gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20, **counts,
                summaries={k:prior.orig.summarize(v) for k,v in populations.items()})
    for row in rows:
        for key in prior.fleet.LEGACY_PLACEHOLDERS:
            row.pop(key, None)
    eval03.publish(out, manifest, data, rows, frames, actions, times, start)
    print(out, round(data['seconds'],1), data['summaries']['all_agents']['n_safe_success'],len(rows))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group', choices=GROUPS, required=True)
    cli.add_argument('--step', type=int, choices=STEPS, required=True)
    cli.add_argument('--cohort', choices=prior.orig.COHORTS)
    cli.add_argument('--variant', choices=('raw','ema'))
    cli.add_argument('--init-check', action='store_true')
    args=cli.parse_args()
    if args.init_check:
        assert args.step == START and args.cohort is None
        sanity_action_check(args.group)
    else:
        if not args.cohort or not args.variant:
            cli.error('Specify --cohort and --variant for a closed-loop evaluation.')
        run(args.group, args.step, args.cohort, args.variant)
