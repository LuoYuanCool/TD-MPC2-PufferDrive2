"""Only the six all-vehicle comparisons use this evaluator. No SDC-mode scores here."""
import argparse
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

import eval04 as prior
from common_sp import EVAL_SEED, enforce_strict_fp32, atomic_write_json
from policy05 import ROOT,GROUP,EXPERIMENT,START,STEPS,load_policy,path_for


def source(group,step,kind):
    assert group==GROUP and step in STEPS and kind in ('step','ema','obs')
    if kind=='step':
        return path_for(step)
    return ROOT/GROUP/'checkpoints'/f'{kind}-{step:08d}.pt'


def files():
    values=prior.eval03.files()
    for base,names in ((ROOT,['policy05.py','self05.py','run.sh','local05.py']),
                       (ROOT.parent/'pilot_04_collection',['eval04.py','ema04.py','local04.py'])):
        for name in names:
            values[str(base/name)]=prior.prior.digest(base/name)
    return values


@contextmanager
def evaluator():
    with patch.multiple(prior,ROOT=ROOT,EXPERIMENT=EXPERIMENT,GROUPS=(GROUP,),
                        path_for=source,load_policy=load_policy,files=files):
        yield prior


def initial():
    start=perf_counter()
    enforce_strict_fp32(EVAL_SEED,label='R0-LR 330K initial EMA')
    identity=prior.identify(GROUP,START,'ema')
    identity['source_experiment']=prior.eval03.EXPERIMENT
    ag,_,counts=load_policy(identity['checkpoint'])
    record=prior.compare_actions(ag,GROUP,START,identity)
    record.update(**counts,seconds=perf_counter()-start,closed_loop_configs=0)
    atomic_write_json(ROOT/'reports'/f'{GROUP}_330k_init.json',record)
    print('Initial EMA',record['verified_keys'],record['obs_count'],'max action difference',record['action_max_abs'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cohort',choices=prior.prior.orig.COHORTS)
    cli.add_argument('--variant',choices=('raw','ema'))
    cli.add_argument('--init-check',action='store_true')
    args=cli.parse_args()
    with evaluator():
        if args.init_check:
            assert args.cohort is None and args.variant is None
            initial()
        else:
            if not args.cohort or not args.variant:
                cli.error('Specify --cohort and --variant for the original all-vehicle evaluation.')
            prior.run(GROUP,350000,args.cohort,args.variant)
