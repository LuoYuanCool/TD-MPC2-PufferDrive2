"""Read-only checks on the generated M4 outputs."""
from setup_m4 import *
import re

def verify(gs):
    read=lambda stem:pd.read_csv(OUT/(stem+'.csv'),dtype={'scenario_id':str})
    v=read('vehicle_changes')
    oid=['cohort','group']+KEY
    assert set(v.group)==set(gs) and not v.duplicated(oid).any()
    r=read('observation_response')
    assert not r.duplicated(oid+['tick']).any()
    assert (r.low_slots+r.fast_slots==r.slots).all() and (r.tick>0).all()
    assert not r.isna().any().any()
    q=r.groupby(oid).agg(n=('slots','size'),slots=('slots','sum'),low=('low_slots','sum'),fast=('fast_slots','sum'),first=('tick','min'))
    a=v[v.O0_edit_frames>0].set_index(oid).sort_index()
    assert q.index.equals(a.index) and np.array_equal(q.values,a[['O0_edit_frames','O0_edit_slots','O0_low_slots','O0_fast_slots','O0_first_edit']].values)
    c=read('coverage')
    assert (c.unaccounted==0).all() and c.edits.sum()==v.O0_edit_slots.sum()+v.O1_edit_slots.sum()
    w=read('velocity_check')
    assert w.ref_pairs.sum()==w.valid_pairs.sum() and w.max_vector_error.max()<=1e-5
    p=read('paired')
    allp=p[(p.subset=='all')&(p.metric=='safe_success')]
    assert len(allp)==3*len(gs) and allp.valid_draws.eq(20000).all()
    for z in allp.itertuples():
        d=v[(v.group==z.group)&(v.cohort==z.cohort)]
        assert len(d)==z.vehicles and d.scenario_id.nunique()==z.scenarios==256
        assert z.num0==d.O0_safe_success.sum() and z.num1==d.O1_safe_success.sum()
        assert z.num1-z.num0==d.rescued.sum()-d.lost.sum()
    for doc in ('REPORT_M4.md','ENVIRONMENT.md','REPLAY.md'):
        body=(OUT/doc).read_text()
        assert not re.search(r'\bnan\b',body,re.I) and r'\n' not in body
        for ref in re.findall(r'\]\(([^)]+)\)',body):
            assert (OUT/ref).is_file() and (OUT/ref).stat().st_size,ref
        for block in re.findall(r'(?:^\|.*?\|\n)+',body,re.M):
            assert len(set(line.count('|') for line in block.splitlines()))==1
    assert not torch.cuda.is_initialized()
    print('verified',len(v),'pairs',len(r),'response rows',len(p),'paired estimates',len(gs),'models',flush=True)

if __name__=='__main__':verify(groups())
