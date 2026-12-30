"""File digests, exact original bytes, no large training weights."""
from pathlib import Path
import json,os,sys,hashlib,tarfile,platform,subprocess,difflib
def rd(f):return json.loads(Path(f).read_text())
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
end=140000;single=False;final=True
assert rd('P25B/evidence/stop.json')['reason']=='user_requested_stop' and not Path('evidence/final_lock.json').exists()
files=set()
def add(p):
    if p.is_file() and not p.is_symlink() and p.suffix not in ['.tmp','.lock','.pt','.tar','.gz']:files.add(p)
if final:
    for f in Path('.').glob('*'):
        if not f.name.endswith('.sha.json'):add(f)
    for d in ['evidence','rosters','logs']:
        for f in Path(d).rglob('*'):add(f)
    dest=Path('export');dest.mkdir(exist_ok=True)
    diffs=[];old=Path('../pilot_24')
    for prev,new in [('train24.py','train25.py'),('aux24.py','aux25.py'),('sim24.py','sim25.py'),('worker24.py','worker25.py'),('eval24.py','eval25.py'),('follow24.py','follow25.py'),('rolling.py','rolling.py'),('collect17.py','collect17.py')]:
        diffs+=difflib.unified_diff((old/prev).read_text().splitlines(True),Path(new).read_text().splitlines(True),fromfile='pilot_24/'+prev,tofile='pilot_25/'+new)
    for new in ['base25.py','rule25.py','monitor25.py','confirm25.py','launch25.py']:
        diffs+=difflib.unified_diff([],Path(new).read_text().splitlines(True),fromfile='/dev/null',tofile='pilot_25/'+new)
    (dest/'changes.diff').write_text(''.join(diffs))
    from importlib import metadata
    (dest/'deps.txt').write_text(platform.python_version()+'\n'+'\n'.join(sorted(p.metadata['Name']+'=='+p.version for p in metadata.distributions())))
    (dest/'sources').mkdir(exist_ok=True)
    for f in [Path('../../C_v12/learner.py'),Path('../../C_v11/imagination.py'),Path('../../C_v9/cv9_model.py'),Path('../pilot_09_policy_keep/core09.py'),Path('/home/liangshuang/tdmpc2/tdmpc2/common/world_model.py')]:
        (dest/'sources'/f.name).write_bytes(f.read_bytes())
    for f in dest.rglob('*'):add(f)
for w in (['P25A'] if single else ['P25A','P25B'])+(['T25A','T25B'] if final else []):
    d=Path(w);last=rd(d/'evidence/latest.json')['step']
    if w.startswith('P'):
        end=140000 if w=='P25A' else 136000
        assert last==(140000 if w=='P25A' else 136032)
        for k in range(100000,end,1000):
            for f in (d/'fast/pairs').glob(f'{k}*.json'):add(f)
            if w=='P25B' and k==135000:
                for f in (d/'fast/pairs').glob('136000*.json'):add(f)
            add(d/f'data/{k}.json')
            for e in ['.csv','.json']:add(d/'tables/follow'/f'{k+1000}{e}')
        for e in ['.csv','.json']:
            for f in (d/'tables').glob('*'+e):add(f)
        for folder in ['counts','extra','audit']:
            for f in (d/folder).rglob('*'):add(f)
        for name in ('m1','training','progress','feedback','samples'):add(d/f'pilot_01/D/logs/{name}.jsonl')
    if final:
        for folder in ('logs','data','evidence','pilot_01/D/logs','pilot_01/D/configs','fast/checkpoints'):
            for f in (d/folder).rglob('*'):add(f)
        for f in d.glob('pilot_*/*.py'):add(f)
        for f in d.glob('pilot_*/configs/*.json'):add(f)
        add(d/'heartbeat.json')
        if w.startswith('P'):
            files.discard(d/'data/events.jsonl')
            events=d/'data/events.jsonl'
            audit={'path':str(events.absolute()),'sha':sha(events),'size':events.stat().st_size,'split_into':'data/{cycle_start}.json rows'}
            count=0
            with events.open() as g:
                for k in range(100000,end,1000):
                    for r in rd(d/f'data/{k}.json')['rows']:
                        assert r==json.loads(next(g));count+=1
                if w=='P25B':
                    for r in rd(d/'data/user_stop_tail.json'):
                        assert r==json.loads(next(g));count+=1
                    audit['tail']='data/user_stop_tail.json'
                assert count==last-100000 and not g.read()
            (d/'evidence/events_index.json').write_text(json.dumps(audit))
            add(d/'evidence/events_index.json')
cache=Path('json_cache');staged=rd(cache/'map.json') if (cache/'map.json').exists() else {}
def source(f):
    if str(f) not in staged:return f
    a=f.stat();w=staged[str(f)]
    assert [a.st_size,a.st_mtime_ns]==w[:2] and sha(cache/f)==w[2]
    return cache/f
manifest={str(f):sha(source(f)) for f in sorted(files)}
a='final' if final else ('half' if single else 'sample')
m=Path(a+'.sha.json');m.write_text(json.dumps(manifest,indent=2));files.add(m)
target=a+'25.tar.gz'
with tarfile.open(target+'.tmp','w:gz',compresslevel=3) as tar:
    for f in sorted(files):tar.add(source(f),arcname=str(f),recursive=False)
os.replace(target+'.tmp',target)
print(target,len(files),Path(target).stat().st_size,sha(target))
