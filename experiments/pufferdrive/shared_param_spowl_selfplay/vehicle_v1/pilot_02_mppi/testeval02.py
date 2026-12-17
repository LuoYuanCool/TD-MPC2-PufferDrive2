from eval02 import *
def run_engine():
    enforce_strict_fp32(EVAL_SEED,label='pilot02/engineering')
    ag,cfg,read=load_agent('D',300000); planner=Planner(ag,read)
    m=json.loads((VEHICLE/'manifests/train.json').read_text())
    ids=m['map_ids'][:16]
    expected={r['map_id']:r for r in m['scenes']}
    _,old,rec=orig.rollout(m['map_dir'],ids,cfg.drive_workers,ag,expected,True)
    metrics={}
    for mode in ('A','R','S'):
        rows,f,a,p,t,diag=rollout(m['map_dir'],ids,cfg.drive_workers,ag,expected,planner,'train',mode,'all',True)
        if mode=='A':
            for k in ['scenario_id','track_id','event','tick','action','reached']:
                assert np.array_equal(f[k],np.concatenate([r[k] for r in rec])),k
            for i,j in zip(rows,old):
                for k in j:
                    assert str(i[k])==str(j[k]),(i[k],j[k],k)
            baseline=a
        else:
            assert np.array_equal(a[p['lane'],p['tick'],p['slot']],p['executed'])
            assert np.any(a[:,0]!=baseline[:,0])
            assert p['changed'].any()
        print(mode,diag,len(f['event']),sum(i['decision_ms'] for i in t))
        metrics[mode]=dict(decisions=len(t),first_frames=len(f['event']),eligible=sum(i['eligible'] for i in t),
            diagnostics=diag,actor_first_life_reproduced=(mode=='A'),planner=report_plan(p),timing=t)
    atomic_write_json(ROOT/'reports/engineering.json',metrics)
if __name__=='__main__':run_engine()
