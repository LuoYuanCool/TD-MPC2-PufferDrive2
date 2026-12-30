"""Build BehaviorBench splits from the authenticated WOMD validation shards.
Stream TFRecord framing, validate CRC32C, apply ScenarioMax's height filter,
then materialize only map IDs requested by the two manifests. Verify the
selected ego's interaction score before enabling any official evaluation.
"""
from pathlib import Path
import os, sys, csv, struct, re, math, time, hashlib, json, multiprocessing as mp
import argparse, collections, tempfile, shutil
import numpy as np
from scipy.spatial import cKDTree
import google_crc32c as crc
from scenariomax.raw_to_unified.datasets.waymo.waymo_protos.scenario_pb2 import Scenario
from scenariomax.raw_to_unified.datasets.waymo.extractor import convert_waymo_scenario
from scenariomax.raw_to_unified.datasets.waymo.utils import SPLIT_KEY
from scenariomax.unified_to_gpudrive.convert_to_json import convert
from pufferlib.ocean.drive.drive import save_map_binary
from pufferlib.ocean.benchmark.extract_benchmark import load_binary_file, compute_interactivity_score_v2
A=Path(os.environ['A']); U=Path(os.environ['U'])
root=A/'womd_v1_3_1'
raw=root/'uncompressed/scenario/validation'
index=root/'index'
maps=root/'benchmark_binaries'
splits={'pufferinter':'interactive1k','pufferrandom':'random1k'}
refs={k:U/f'pufferlib/resources/splits/{s}.csv' for k,s in splits.items()}
specs={k:list(csv.DictReader(p.open())) for k,p in refs.items()}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,data):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=1));tmp.replace(p)
def masked(b):
    x=crc.value(b)
    return (((x>>15)|(x<<17))+0xa282ead8)&0xffffffff
def read_one(f):
    header=f.read(12)
    if not header:return None
    n,h=struct.unpack('<QI',header)
    if h!=masked(header[:8]) or not 0<n<(1<<28):raise IOError('bad record header')
    blob=f.read(n)
    if len(blob)!=n or struct.unpack('<I',f.read(4))[0]!=masked(blob):
        raise IOError('bad record CRC or truncated shard')
    sc=Scenario.FromString(blob)
    if not re.fullmatch('[0-9a-fA-F]{1,16}',sc.scenario_id) or len(sc.timestamps_seconds)!=91:raise ValueError('unexpected WOMD scenario')
    return sc
def has_3d(sc):
    # Reproduce ScenarioMax roadgraph.convert_map_features' 0 < xy < 0.2
    # and |dz| > 0.2 test. KD tree only prunes impossible pairs.
    xyz=np.asarray([(p.x,p.y,p.z) for m in sc.map_features if m.HasField('road_edge') for p in m.road_edge.polyline],dtype=np.float32)
    if len(xyz)<2:return False
    pairs=cKDTree(xyz[:,:2]).query_pairs(.200001,output_type='ndarray')
    if not len(pairs):return False
    d=xyz[pairs[:,0]]-xyz[pairs[:,1]]
    dist=np.linalg.norm(d[:,:2],axis=1)
    return bool(np.any((dist>0)&(dist<.2)&(np.abs(d[:,2]).astype(float)>.2)))
def shard(i):return raw/f'validation.tfrecord-{i:05d}-of-00150'
def process(i):
    p=shard(i);dst=index/f'{i:03d}.json'
    fp=[p.stat().st_size,p.stat().st_mtime_ns]
    if dst.exists() and json.loads(dst.read_bytes())['stat']==fp:return i
    cases=[]
    with p.open('rb') as f:
        while True:
            offset=f.tell()
            s=read_one(f)
            if s is None:break
            cases.append([s.scenario_id,i,offset,has_3d(s)])
    assert cases
    atomic(dst,dict(stat=fp,rows=cases))
    return i
def get_scene(row):
    sid,i,offset,excluded=row
    with shard(i).open('rb') as f:
        f.seek(offset);sc=read_one(f)
    assert sc.scenario_id==sid
    return sc
def materialize(sc,path,mid,src):
    sid=sc.scenario_id
    sc.scenario_id+=SPLIT_KEY+src
    record=convert(convert_waymo_scenario(sc,'1.3.1'))
    if record is None:return None
    assert record['scenario_id']==sid
    lanes={m.id:m.lane for m in sc.map_features if m.HasField('lane')}
    for road in record['roads']:
        ln=lanes.get(road['id'])
        if ln is not None:
            road['entry_lanes']=list(ln.entry_lanes)
            road['exit_lanes']=list(ln.exit_lanes)
    tmp=path.with_suffix('.partial')
    save_map_binary(record,tmp,mid)
    tmp.replace(path)
    return sum(len(r.get('exit_lanes',[])) for r in record['roads'])
def verify(path,r):
    sc=load_binary_file(str(path))
    assert sc and sc.num_objects>int(r['ego_agent_idx'])
    i=int(r['ego_agent_idx'])
    check=compute_interactivity_score_v2(sc,10.,i)
    if check is None:raise ValueError(f'ego {i} does not qualify')
    err=abs(check['interactivity_score']-float(r['interactivity_score']))
    if err>1.1e-6:raise ValueError(f'ego {i} interaction mismatch {err:.8f}')
    return dict(track_id=sc.entities[i].entity_id,abs_error=err,interaction=check['interactivity_score'])
def build_task(task):
    mid,row,items=task
    path=maps/f'map_{mid:06d}.bin'
    side=path.with_suffix('.json')
    try:
        if side.exists() and path.exists():
            old=json.loads(side.read_bytes())
            if old['sid']==row[0] and old['sha']==sha(path) and old.get('refs')==json.loads(json.dumps(items)):return old
        conn=materialize(get_scene(row),path,mid,shard(row[1]).name)
        if conn is None:raise ValueError('3D filtering differs')
        checks={f"{s}/{r['new_filename']}":verify(path,r) for s,r in items}
        info=dict(map_id=mid,sid=row[0],sha=sha(path),exit_edges=conn,checks=checks,refs=items)
        atomic(side,info);return info
    except Exception as exc:
        return dict(map_id=mid,sid=row[0],error=repr(exc))
def publish(items):
    root_out=A/'official'
    root_out.mkdir(exist_ok=True)
    table={x['map_id']:x for x in items}
    if not sum(x['exit_edges'] for x in items)>0:raise ValueError('missing connectivity')
    for s,ref in refs.items():
        d=root_out/s;d.mkdir(exist_ok=True)
        details=[]
        for r in specs[s]:
            i=int(r['map_id'])
            src=maps/r['original_filename']
            q=table[i]
            assert src.name==f'map_{i:06d}.bin' and q['sha']==sha(src)
            target=d/r['new_filename']
            if not target.exists():target.symlink_to(src)
            assert target.resolve()==src.resolve()
            details.append(dict(**r,scenario_id=q['sid'],sha=q['sha'],**q['checks'][f"{s}/{r['new_filename']}"]))
        assert len(details)==1000
        shutil.copyfile(ref,d/'manifest.csv')
        atomic(d/'provenance.json',details)
    atomic(root_out/'verified.json',dict(version='1.3.1',pairs=2000,distinct_maps=len(items),manifests={s:sha(p) for s,p in refs.items()}))
def ready_files():
    listing=A/'source_inventory/v131.list'
    if not listing.is_file():return []
    sizes={x.split()[-1].split('/')[-1]:int(x.split()[0]) for x in listing.read_text().splitlines() if 'gs://' in x}
    return [i for i in range(150) if shard(i).exists() and shard(i).stat().st_size==sizes.get(shard(i).name)]
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--workers',default=5,type=int)
    pa.add_argument('--follow',action='store_true')
    pa.add_argument('--test',action='store_true')
    args=pa.parse_args()
    for d in (index,maps):d.mkdir(exist_ok=True,parents=True)
    if args.test:
        assert masked(b'abc')==(((0x364b3fb7>>15)|(0x364b3fb7<<17))+0xa282ead8)&0xffffffff
        assert all(len(q)==1000 for q in specs.values())
        print('reader OK',len(specs['pufferinter']),len(specs['pufferrandom']))
        return
    if os.environ.get('BB_MESH','1')=='1':
        checks=json.loads((Path(os.environ['B'])/'mesh_equivalence.json').read_bytes())
        assert len(checks)==4
        import mesh
        mesh.install_fast()
    done=set()
    with mp.get_context('fork').Pool(args.workers) as pool:
        empty_since=time.time()
        while len(done)<150:
            fresh=sorted(set(ready_files())-done)
            if not fresh:
                if not args.follow or time.time()-empty_since>1200:
                    raise SystemExit(f'awaiting complete WOMD shards ({len(done)}/150)')
                time.sleep(10);continue
            for i in pool.imap_unordered(process,fresh):
                done.add(i)
                if len(done)==1:
                    for x in json.loads((index/f'{i:03d}.json').read_bytes())['rows']:
                        if x[3]:continue
                        count=materialize(get_scene(x),root/'probe.bin',0,shard(i).name)
                        assert count is not None and load_binary_file(str(root/'probe.bin'))
                        print('read/write test',x[0],count,'exits');break
                print('indexed',len(done),i)
            empty_since=time.time()
        rows=sum([json.loads((index/f'{i:03d}.json').read_bytes())['rows'] for i in range(150)],[])
        assert len(rows)==len(set(q[0] for q in rows))
        chosen=sorted([q for q in rows if not q[3]],key=lambda q:f'WOMD_1.3.1_{q[0]}.json')
        print('raw',len(rows),'after ScenarioMax filter',len(chosen))
        atomic(root/'ordered.json',chosen)
        by=collections.defaultdict(list)
        for s,rr in specs.items():
            for r in rr:by[int(r['map_id'])].append((s,r))
        assert max(by)<len(chosen)
        assert len(by)==1781
        tasks=[(i,chosen[i],by[i]) for i in sorted(by)]
        # Start with a stratified set of indices so numbering problems are seen early.
        tasks=[a for offset in range(20) for a in tasks[offset::20]]
        print('checking interactivity',len(tasks),'unique source files')
        records=[]
        for result in pool.imap_unordered(build_task,tasks):
            records.append(result)
            errors=sum('error' in r for r in records)
            if 'error' in result and errors<=6:print(result)
            if len(records)%50==0:
                print('mapped',len(records),'mismatches',errors)
                atomic(root/'audit.json',records)
            if len(records)==50 and errors>=10:raise ValueError('Numbering or data format mismatch. Inspect audit.json')
        atomic(root/'audit.json',records)
        if any('error' in r for r in records):
            raise ValueError('manifest verification failed; inspect audit.json before evaluation')
        publish(records)
        print('official manifests verified, 2000 entries')
if __name__=='__main__':main()
