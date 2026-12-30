"""Independent audit of the final CSVs against raw JSONL, manifests and printed results."""
import csv,sys,json,hashlib,math,os,subprocess
from decimal import Decimal as D
from pathlib import Path
from collections import Counter
B=Path(__file__).resolve().parent
A=(B/'storage').resolve()
out=A/'results/official/pilot29'
U=B/'upstream'
def js(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def git(d,*args):return subprocess.check_output(['git','-C',str(d),*args],text=True).strip()
def main():
    r=js(out/'summary.json');episodes=rows(out/'episodes.csv')
    cells=rows(out/'summary.csv')
    assert len(episodes)==16000 and len(cells)==16
    idx={(q['split'],q['traffic'],int(q['case_id'])):q for q in episodes}
    assert len(idx)==16000
    traffic=['idm','ppo','smart','expert','conditioned_aggr','conditioned_normal','conditioned_caut','conditioned_mix']
    cases=set()
    values={}
    diffs=[]
    error=[]
    sources={}
    for sp,label in [('pufferinter','Interactive1k'),('pufferrandom','Random1k')]:
        ref=rows(U/f'pufferlib/resources/splits/{label.lower()}.csv')
        info=js(A/f'official/{sp}/provenance.json')
        assert len(ref)==len(info)==1000
        for i,q in enumerate(info):
            assert all(q[k]==v for k,v in ref[i].items())
            key=(q['scenario_id'],int(q['track_id']))
            assert key not in cases
            cases.add(key);error.append(q['abs_error'])
            sources[q['map_id']]=q['scenario_id']
        for j,t in enumerate(traffic):
            vals=[None]*1000
            for p in (out/sp).glob(f'part_*/{t}.jsonl'):
                for l in p.read_text().splitlines():
                    q=json.loads(l);i=q['map_id']
                    v=idx[label,t,i]
                    assert vals[i] is None and v['scenario_id']==info[i]['scenario_id']==q['scenario']
                    assert int(v['track_id'])==int(info[i]['track_id'])==int(q['track_id'])
                    assert int(v['ego_agent_idx'])==int(ref[i]['ego_agent_idx'])==int(q['ego_entity'])
                    for key,k in [('score_comfort','comfort'),('score_l_align','alignment'),('score_l_center','centering')]:
                        assert float(v[k])==q[key]
                    assert int(v['goal'])==int(q['goal_reached'])
                    for key,k in [('collision_rate','collision'),('at_fault_collision_rate','at_fault'),('offroad_rate','offroad')]:
                        assert int(v[k])==int(q[key]>0)
                    x=D('0')
                    if (v['goal'],v['at_fault'],v['offroad'])==('1','0','0'):
                        x=100*(D('.2')*D(v['comfort'])+D('.5')*D(v['alignment'])+D('.3')*D(v['centering']))
                    vals[i]=x
                    diffs.extend([abs(D(v['score'])-x),abs(D(str(q['eq1_x100']))-x)])
            assert all(v is not None for v in vals)
            avg=sum(vals)/1000
            cell=next(c for c in cells if c['split']==label and c['traffic']==r['traffic'][j])
            assert int(cell['n'])==1000 and abs(D(cell['score'])-avg)<D('1e-10')
            assert abs(D(str(r['scores'][sp][j]))-avg)<D('1e-10')
            values[label+'/'+t]=avg
    assert len(cases)==2000 and len(sources)==len(set(sources.values()))==1781 and max(diffs)<D('1e-10')
    assert abs(sum(values.values())/16-D(str(r['overall']['score'])))<D('1e-10')
    assert js(out/'parity.json')['identical']==32
    assert sha(B.parent/'pilot_29/job/snap/130000.pt')==r['checkpoint']['checkpoint_sha256']
    assert sha(B/'pilot29_130k.ts')==r['checkpoint']['torchscript_sha256']
    assert 'GCS verified 150 objects' in (A/'logs/hash.log').read_text()
    assert git(U,'rev-parse','HEAD')==r['benchmark_commit'] and not git(U,'diff','--name-only','HEAD')
    for k in ['episodes','summary']:assert sha(out/(k+'.csv'))==r[k[:-1]+'_sha256' if k=='episodes' else 'summary_sha256']
    inputs=[U/'weights'/n for n in ('conditioned_ppo.pt','simple_ppo.pt','SMART_epoch_030.pt')]
    inputs+=[U/'pufferlib/config/evaluation.ini',B/'paper.pdf',B/'selection.csv',A/'source_inventory/metadata.json']
    inputs+=[B/f for f in ['pilot29_planner.py','views.py','state_view.c','evaluate.py','batch.py','prepare.py','mesh.py','aggregate.py','report.py','audit_results.py']]
    audit=dict(episodes=len(episodes),unique_scenario_agent=len(cases),source_scenarios=len(sources),cells=len(values),
        rollouts_per_cell=1000,max_abs_eq1_error=float(max(diffs)),max_abs_interaction_error=max(error),uncached_replays=32,
        scores={k:float(v) for k,v in values.items()},benchmark=git(U,'rev-parse','HEAD'),
        scenariomax=git(A/'scenariomax-source','rev-parse','HEAD'),verified_shards=150,
        input_sha256={p.name:sha(p) for p in inputs},output_sha256={f:sha(out/f) for f in ['REPORT.md','scores.png','summary.csv','episodes.csv','summary.json','parity.json']})
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    print('Verified',len(episodes),'episodes',len(cases),'scenario/ego pairs. Worst Eq. 1 error',max(diffs))
if __name__=='__main__':main()
