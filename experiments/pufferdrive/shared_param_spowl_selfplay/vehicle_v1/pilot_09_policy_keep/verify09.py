"""Final paired accounting, run only after both score files are complete."""
from core09 import *
from collections import Counter
def main():
    other=ROOT.parent/'pilot_09_policy'
    entries=[('A',ROOT,'A'),('B1',other,'B'),('C1',other,'C')]+[(arm+'32',ROOT,arm) for arm in 'BCDE']
    export=ROOT/'export';export.mkdir(exist_ok=True)
    rows=[];checks={}
    assert load(other/'config.json')==dict(load(ROOT/'config.json'),weight_ref=1.)
    assert load(ROOT/'data/identity.json')==load(other/'data/identity.json')
    assert digest(PARENT)==load(ROOT/'data/identity.json')['parent']
    for stage in range(3):
        for arm in 'DE':
            stats=load(ROOT/arm/f'stage{stage}.json')
            assert stats['priority_draws']==(16 if arm=='E' else 0)
    first=get(PARENT)['model']
    for label,root,arm in entries[1:]:
        cp=root/arm/'actor.pt';policy=root/arm/'policy.pt'
        ck=get(cp);mdl=get(policy)['model']
        assert ck['step']==1024 and ck['arm']==arm and ck['config']==load(root/'config.json')
        assert ck['parent_id']==digest(PARENT)
        assert set(mdl)==set(first)
        for k,t in mdl.items():
            ref=ck['head'][k] if k.startswith('_pi.') else first[k]
            assert (torch.equal(t,ref) if torch.is_tensor(t) else t==ref)
        checks[label]=dict(policy=str(policy),sha256=digest(policy),actor_sha256=digest(cp))
        for split in ('dev','test'):
            assert load(root/arm/f'{split}.json')['checkpoint']==checks[label]['actor_sha256']
    for split in ('test','dev'):
        combined={}
        for label,root,arm in entries:
            scores=load(root/f'scores_{split}.json')['runs'][arm]
            with open(root/arm/f'{split}.csv') as f:
                samples=list(csv.DictReader(f))
            keys=[(s['scenario_id'],s['track_id']) for s in samples]
            if label=='A':
                combined={k:{c:s[c] for c in ('scenario_id','map_id','track_id','cohort')} for k,s in zip(keys,samples)}
                baseline={k:int(s['outcome']) for k,s in zip(keys,samples)}
                compare='A'
            assert len(set(keys))==len(keys)==len(combined) and set(keys)==set(combined)
            for k,s in zip(keys,samples):
                assert s['map_id']==combined[k]['map_id']
                combined[k][label]=int(s['outcome'])
            vs=scores['vs'].get('A',dict(net=0,gained=0,lost=0,ci95_pp=[0,0]))
            assert vs['gained']==sum(baseline[k]!=0 and combined[k][label]==0 for k in keys)
            assert vs['lost']==sum(baseline[k]==0 and combined[k][label]!=0 for k in keys)
            assert vs['net']==vs['gained']-vs['lost']
            rows.append(dict(split=split,arm=label,weight='-' if arm=='A' else load(root/'config.json')['weight_ref'],
                 n=len(keys),safe=scores['safe'],safe_pct=scores['safe_pct'],incident=scores['incident'],
                 collision=scores['collision'],offroad=scores['offroad'],timeout=scores['timeout'],
                 gained=vs['gained'],lost=vs['lost'],net=vs['net'],ci_low_pp=vs['ci95_pp'][0],ci_high_pp=vs['ci95_pp'][1]))
        table(export/f'{split}_paired.csv',list(combined.values()))
    table(export/'summary.csv',rows)
    dump(export/'checkpoints.json',dict(parent=str(PARENT),parent_id=digest(PARENT),artifacts=checks,
        legend={'0':'safe','1':'collision','2':'offroad','3':'timeout'},seed=909))
    for r in rows:print(r['split'],r['arm'],r['safe'],r['incident'],r['timeout'],r['gained'],r['lost'],r['net'])
    print('PASS paired identities, frozen weights, model hashes and sample accounting')
if __name__=='__main__':main()
