"""Offline fleet comparisons. Reuse C_v7's scenario draws and C_v6's vehicle pairing."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from C_v7 import analysis_cv7 as v7
from C_v7.analysis_cv7 import hist

OUT = ROOT / 'analysis'
SPEC = json.loads((ROOT/'configs/driving_analysis.json').read_text())
GROUPS = tuple(SPEC['fixed_start'])
PAIRS = SPEC['contrasts']
LATE = SPEC['late']
RATES = v7.RATES
MEANS = v7.MEANS + ['task_return', 'process_return', 'task_reward', 'process_discounted']
FIELDS = RATES + MEANS + ['collision_per_km', 'offroad_per_km']
BANDS = [*hist.DISTANCES]
assert (v7.DRAWS, v7.SEED) == (SPEC['bootstrap']['replicates'], SPEC['bootstrap']['seed'])


def label(g, step):
    return f'{g}@{step//1000}K'


def load(cohort, g, step):
    # D0 retains the original closed loop even if extra probability probes are replayed.
    legacy = g == 'D0' or (g in ('R', 'A', 'B', 'E') and step == 200000)
    if legacy:
        d = v7.load(cohort, 'D', step)
        d['task_return'] = d.safe_success * .99**(d.episode_length-1)
        d['task_reward'] = d.component_goal
        d['process_return'] = d.ddr_v4_return - d.component_goal
        d['process_discounted'] = d.ddr_v4_discounted - d.component_goal * .95**(d.episode_length-1)
        return d
    path = (ROOT/g/'evaluations' if cohort == 'fixed' else ROOT/cohort/g)/str(step)
    meta = path/'default_actor.json'
    if not meta.exists():
        return None
    info = json.loads(meta.read_text())
    if (info['group'], info['step'], info['cohort'], info['evaluation_seed'], info['mode']) != (g, step, cohort, v7.SEED, 'default_actor'):
        raise ValueError(f'Mismatched deployment at {meta}')
    source = path/'default_actor_all_vehicles.csv'
    d = pd.read_csv(source, dtype={'scenario_id':str}, float_precision='round_trip')
    d = d.set_index(hist.KEY, verify_integrity=True).sort_index()
    d['timeout_never_3m'] = d.timeout & ~d.entered_3m
    d['timeout_after_3m'] = d.timeout & d.entered_3m
    d.attrs['source'] = str(source.relative_to(ROOT.parent))
    return d


def distribution(d, ids, draws):
    """First row is observed, next rows resample whole scenarios and recompute rates."""
    rows = d[RATES+MEANS+['collision_events', 'offroad_events', 'distance_m']].to_numpy(float)
    totals = np.zeros((len(ids), rows.shape[1]+1))
    scene = ids.get_indexer(d.index.get_level_values(0))
    np.add.at(totals[:,:-1],scene,rows)
    np.add.at(totals[:,-1],scene,1.)
    pooled = draws @ totals
    # Tiny distance strata may be empty in an individual bootstrap draw.
    with np.errstate(divide='ignore', invalid='ignore'):
        pooled[:,:len(RATES)] *= 100.
        pooled[:,:-4] /= pooled[:,-1:]
        pooled[:,-4:-2] /= pooled[:,-2:-1]/1000
    return pooled[:,:-2]


def interval(dist):
    """Percentile intervals. Ratios expressed in percentage points, other metrics native."""
    out = {}
    for field, col in zip(FIELDS, dist.T):
        if not np.isfinite(col[0]):
            continue
        v = col[1:][np.isfinite(col[1:])]
        lo, hi = np.quantile(v,[.025,.975])
        out.update({field+'_delta':col[0],field+'_low':lo,field+'_high':hi,field+'_draws':len(v)})
    return dict(**out, pp=out['safe_success_delta'], low=out['safe_success_low'], high=out['safe_success_high'])


def late_summary(info, group, vals, avg):
    row = dict(**info, model=group, nodes=len(vals), first_step=LATE[0], last_step=LATE[-1])
    means = np.array([x[0] for x in vals])
    for j, k in enumerate(FIELDS):
        scale = 100. if k in RATES else 1.
        field = k+'_rate' if k in RATES and k!='route_completion' else k
        a = means[:,j]/scale
        row[field] = avg[0,j]/scale
        row[field+'_sd_nodes'] = a.std()
        row[field+'_min'] = a.min()
        row[field+'_max'] = a.max()
        row[field+'_change'] = a[-1]-a[0]
        if np.isfinite(avg[0,j]):
            row[field+'_low'],row[field+'_high'] = np.nanquantile(avg[1:,j]/scale,[.025,.975])
    x = means[:,0]
    row['worst_nodes'] = ','.join(str(k) for s,k in zip(x,LATE) if s==x.min())
    row['best_nodes'] = ','.join(str(k) for s,k in zip(x,LATE) if s==x.max())
    row['safe_success_drop_from_best_pp'] = x.max()-x[-1]
    return row


def counts(a,b):
    return dict(safe_a=int(a.safe_success.sum()),safe_b=int(b.safe_success.sum()),
                **hist.cross(a,b,'safe_success'),
                **{'arrival_'+k:v for k,v in hist.cross(a,b,'success').items()})


def analyse(fleet, boot, cohort, scope, band, tables):
    data = {key:hist.dist(hist.scoped(df,scope),band) for key,df in fleet.items()}
    reference = next(iter(data.values()))
    if reference.empty:
        return
    info = dict(cohort=cohort,scope=scope,band=band,n=len(reference),scenes=reference.index.get_level_values(0).nunique())
    fixed = cohort == 'fixed'
    vals = {}
    for (g,k),d in data.items():
        if not d.index.equals(reference.index):
            raise ValueError(f'Distance strata differ: {g}, {cohort}, {scope}, {band}')
        s = v7.stats(d)
        s.update({key:d[key].mean() for key in ['task_return','process_return','task_reward','process_discounted']})
        # Reuse the exact D@200K scores for all four forks.
        if k==200000 and g in ('R','A','B','E'):
            v = vals['D0',k]
        else:
            v = distribution(d, *boot)
        vals[g,k] = v
        low,high = np.nanquantile(v[1:,0],[.025,.975])/100
        row = dict(cohort=cohort,scope=scope,band=band,model=g,step=k,label=label(g,k),source=d.attrs['source'],
                   **s, safe_success_rate_low=low, safe_success_rate_high=high)
        tables['distance_strata'].append(row)
        if band=='all':
            tables['learning_curve' if fixed else 'generalization'].append(row)
    paired = tables['paired_comparisons' if band=='all' else 'paired_by_distance']
    def compare(l,r,kind):
        if l in vals and r in vals:
            paired.append(dict(**info,kind=kind,comparison=label(*l)+' - '+label(*r),
                               **counts(data[l],data[r]),**interval(vals[l]-vals[r])))

    changes, means = {},{}
    for g in GROUPS:
        if (g,300000) not in vals or (g,200000) not in vals:
            continue
        changes[g] = vals[g,300000]-vals[g,200000]
        compare((g,300000),(g,200000),'within')
        if fixed:
            compare((g,300000),(g,275000),'last')
            if all((g,k) in vals for k in LATE):
                v = [vals[g,k] for k in LATE]
                means[g] = sum(v)/len(v)
                tables['late_mean'].append(late_summary(info,g,v,means[g]))
    for a,b in PAIRS:
        compare((a,300000),(b,300000),'primary' if (a=='C' and fixed and band=='≥100' and scope=='all_agents') else 'endpoint')
        compare((a,200000),(b,200000),'baseline')
        if a in changes and b in changes:
            paired.append(dict(**info,kind='change_difference',comparison=a+'@change - '+b+'@change',
                               **interval(changes[a]-changes[b])))
        if a in means and b in means:
            switches = pd.DataFrame([counts(data[a,k],data[b,k]) for k in LATE]).mean()
            paired.append(dict(**info,kind='late',comparison=a+'@mean - '+b+'@mean',
                               **switches.to_dict(),**interval(means[a]-means[b])))


def compute(partial):
    tables={k:[] for k in ('learning_curve','generalization','distance_strata','paired_comparisons','paired_by_distance','late_mean')}
    for co in SPEC['cohorts']:
        fleet={}
        for g, start in SPEC['fixed_start'].items():
            steps=range(start,300001,SPEC['fixed_interval']) if co=='fixed' else SPEC['held_out_steps']
            for k in steps:
                d=load(co,g,k)
                if d is None:
                    if partial:
                        continue
                    raise FileNotFoundError(f'{co} {g}@{k} is incomplete')
                if fleet:
                    hist.paired_inputs(d,next(iter(fleet.values())))
                fleet[g,k]=d
        boot = v7.draws_for(next(iter(fleet.values())))
        for scope in SPEC['scopes']:
            for band in BANDS:
                analyse(fleet,boot,co,scope,band,tables)
        print(co, len(fleet), 'group × step entries', flush=True)
    return {key:pd.DataFrame(rows) for key,rows in tables.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true',help='Use only completed evaluations')
    args=parser.parse_args()
    tables=compute(args.partial)
    for k,df in tables.items():
        p=(ROOT if k=='learning_curve' else OUT)/(k+'.csv')
        tmp=p.with_suffix('.partial')
        df.to_csv(tmp,index=False,float_format='%.10g')
        tmp.replace(p)
        print(p.name,len(df),flush=True)
    from driving_report import publish
    publish(tables,args.partial)


if __name__=='__main__':
    main()
