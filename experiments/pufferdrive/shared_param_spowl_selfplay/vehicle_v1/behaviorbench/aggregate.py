"""Re-score every row from the three behavior components and three gates (paper Eq. 1).
No data are imputed or dropped. Refuse unverified inputs or partial partitions.
"""
from pathlib import Path
import math, csv, os, argparse, json, hashlib, statistics, collections, subprocess
B=Path(__file__).resolve().parent
A=(B/'storage').resolve()
U=B/'upstream'
V=B.parent
NAMES={'pufferinter':'Interactive1k','pufferrandom':'Random1k'}
TT=('idm','ppo','smart','expert','conditioned_aggr','conditioned_normal','conditioned_caut','conditioned_mix')
LABEL=('IDM','PPO','SMART','Expert','Aggressive','Normal','Cautious','Mix')
# arXiv:2605.10034v2, Table 1, unrounded differences are computed vs the printed means.
PAPER={
    'pufferinter':{'PPO':[45.08,59.45,47.23,37.07,46.47,42.57,40.14,42.57],
                    'PDM+PPO':[57.10,73.98,62.90,52.37,53.21,46.98,39.10,44.88]},
    'pufferrandom':{'PPO':[58.11,64.64,56.84,53.43,58.00,55.30,52.31,55.44],
                     'PDM+PPO':[69.08,75.44,68.17,65.10,63.33,61.66,55.46,60.34]}}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_bytes())
def csvread(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
    q=p.with_suffix('.part')
    with q.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
    q.replace(p)
def metrics(rr):
    good=[q for q in rr if q['pass_gate']]
    out={'n':len(rr),'score':statistics.fmean(q['score'] for q in rr)}
    for k in ['goal','collision','at_fault','offroad','pass_gate','no_terminal_event']:
        out[k+'_pct']=100*statistics.fmean(q[k] for q in rr)
    for k in ['comfort','alignment','centering','score']:
        out['passed_'+k]=statistics.fmean(q[k] for q in good) if good else None
    return out
def read_cell(suite,sp,tt,proof,manifest_hash):
    files=sorted((A/'results'/suite/'pilot29'/sp).glob(f'part_*/{tt}.jsonl'))
    model=sha(B/'pilot29_130k.ts')
    observed={}
    for f in files:
        cfg=js(f.with_suffix('.config.json'))
        assert cfg['manifest_sha256']==manifest_hash and cfg['model_sha256']==model
        assert cfg['source']==suite and cfg['traffic']['type']==tt and cfg['planner']['type']=='pilot29'
        lo,hi=map(int,f.parent.name.split('_')[1:])
        chunk=[json.loads(s) for s in f.read_text().splitlines()]
        assert sorted(int(x['map_id']) for x in chunk)==list(range(lo,hi)),(f,len(chunk),hi-lo)
        for x in chunk:
            i=x['map_id'];p=proof[i]
            assert i not in observed and x['traffic']==tt and x['planner']=='pilot29'
            assert int(p['ego_agent_idx'])==x['ego_entity'] and x['scenario']==p['scenario_id']
            if suite=='official':
                assert x['source_map_id']==int(p['map_id']) and x['track_id']==int(p['track_id'])
            behavior=[x['score_'+k] for k in ('comfort','l_align','l_center')]
            event=[x[k+'_rate'] for k in ('collision','at_fault_collision','offroad')]
            assert all(0<=v<=1 for v in event+behavior)
            c,fault,o=(int(v>0) for v in event)
            g=int(x['goal_reached'])
            passed=g*(1-fault)*(1-o)
            score=passed*math.fsum(w*v for w,v in zip((20,50,30),behavior))
            assert abs(score-x['eq1_x100'])<1e-9 and 1<=x['num_steps']<=90
            observed[i]=dict(split=NAMES[sp] if suite=='official' else suite,traffic=tt,case_id=i,
                source_map=p.get('map_id',p.get('source_index')),scenario_id=x['scenario'],track_id=p['track_id'],
                ego_agent_idx=x['ego_entity'],interaction=float(p['interactivity_score']),steps=x['num_steps'],
                goal=g,collision=c,at_fault=fault,offroad=o,pass_gate=passed,no_terminal_event=int(not (g or c or o)),
                comfort=behavior[0],alignment=behavior[1],centering=behavior[2],score=score)
    assert set(observed)==set(range(len(proof))),(sp,tt,len(observed),len(proof))
    return [observed[i] for i in range(len(proof))]
def membership(proofs):
    # Only use training and dev IDs as a reporting check, never as a filter.
    groups={'train':V/'manifests/train.csv','dev':A.parent/'pilot_33_compare/history/paired_history.csv'}
    subset=set(js(V/'pilot_29/rosters/legal.json')['train'])-set(js(V/'pilot_29/watch.json'))
    assert len(subset)==5428
    
    idx={'conditioning':collections.defaultdict(set)}
    for name,p in groups.items():
        idx[name]=collections.defaultdict(set)
        with p.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                idx[name][r['scenario_id']].add(int(r['track_id']))
                if name=='train' and int(r['map_id']) in subset:
                    idx['conditioning'][r['scenario_id']].add(int(r['track_id']))
    assert len(idx['conditioning'])==5428 and len(idx['train'])==10000 and len(idx['dev'])==768
    assert idx['conditioning'].keys().isdisjoint(idx['dev'].keys())
    audit={}
    for sp,rr in proofs.items():
        ids=set(r['scenario_id'] for r in rr)
        assert len({(r['scenario_id'],int(r['track_id'])) for r in rr})==len(rr)
        report=dict(unique_scenarios=len(ids),entries=len(rr))
        for group,tab in idx.items():
            report[group+'_shared_scenarios']=len(ids.intersection(tab))
            report[group+'_rows_same_scenario']=sum(r['scenario_id'] in tab for r in rr)
            report[group+'_rows_same_ego']=sum(int(r['track_id']) in tab.get(r['scenario_id'],()) for r in rr)
        audit[sp]=report
    return audit
def rounded(v):
    from decimal import Decimal,ROUND_HALF_UP
    return format(Decimal(str(round(float(v),10))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP),'f')
def table_line(label,values):
    return '| '+label+' | '+' | '.join(rounded(v) for v in list(values)+[statistics.fmean(values)])+' |'
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('suite',choices=['official','smoke'],default='official',nargs='?')
    args=ap.parse_args()
    official=args.suite=='official'
    d=A/'results'/args.suite/'pilot29'
    root=A/args.suite
    if official:
        verified=js(root/'verified.json')
        assert verified['pairs']==2000
    proof={};table=[];all_rows=[];by_split={};cells={}
    for sp in (NAMES if official else ['pufferinter']):
        src=root/sp/'manifest.csv'
        if official:
            assert sha(src)==verified['manifests'][sp]==sha(U/'pufferlib/resources/splits'/(NAMES[sp].lower()+'.csv'))
            proof[sp]=js(root/sp/'provenance.json')
            assert len(proof[sp])==1000
            for a,b in zip(csvread(src),proof[sp]):
                assert all(b[k]==v for k,v in a.items()) and b['abs_error']<=1.1e-6
                assert sha(src.parent/b['new_filename'])==b['sha']
        else:proof[sp]=csvread(src)[:3]
        by_split[sp]=[]
        cells[sp]=[]
        for j,tt in enumerate(TT):
            rr=read_cell(args.suite,sp,tt,proof[sp],sha(src))
            by_split[sp].extend(rr);all_rows.extend(rr)
            m=metrics(rr)
            cells[sp].append(m['score'])
            row=dict(split=NAMES[sp] if official else 'smoke',traffic=LABEL[j],**m)
            if official:
                for k,v in PAPER[sp].items():
                    row['paper_'+k]=v[j];row['delta_vs_'+k]=m['score']-v[j]
            table.append(row)
    assert len(all_rows)==(16000 if official else 24)
    csvwrite(d/'episodes.csv',all_rows)
    csvwrite(d/'summary.csv',table)
    report=dict(suite=args.suite,checkpoint=js(B/'export_check.json'),overall=metrics(all_rows),
        split_average={sp:metrics(x) for sp,x in by_split.items()},
        scores=cells,traffic=LABEL,source_membership=membership(proof) if official else {},
        benchmark_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=U,text=True).strip(),
        episode_sha256=sha(d/'episodes.csv'),summary_sha256=sha(d/'summary.csv'))
    if official:
        report['verified']=verified
        report['reference_table_1']=PAPER
    (d/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(report['split_average'],indent=2))
    print('scored',len(all_rows),'rows',d)
if __name__=='__main__':main()
