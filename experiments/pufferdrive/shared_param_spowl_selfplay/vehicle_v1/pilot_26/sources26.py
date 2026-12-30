"""Collect only project modules in the actual load manifests. No checkpoint contents."""
import os,tarfile,json,hashlib,io
from pathlib import Path as P
root=P(__file__).resolve().parent;os.chdir(root)
d=root/'P26B/proof'
rd=lambda p:json.loads(p.read_text())
h=lambda b:hashlib.sha256(b).hexdigest()
sources=[rd(d/'initial.json')['versions'],rd(d/'eval.json')['source']]+[rd(f)['files'] for f in d.glob('source_*.json')]
sources+=[rd(root/f'P26B/packets/{i}.json')['source'] for i in [0,1000,6000,349000]]
records=set((p,s) for table in sources for p,s in table.items())
for name in ['eval11.py','model11.py']:
 f=root.parent/'pilot_11'/name;records.add((str(f),h(f.read_bytes())))
summary=[];fn=root/'bulk/sources26.tar.gz'
with tarfile.open(str(fn)+'.tmp','w:gz') as dst:
 for p,s in sorted(records):
    f=P(p);name=None;state='binary hash only'
    if f.suffix=='.py' and f.exists():
        data=f.read_bytes();state='version hash only'
        if f.name=='save26.py' and h(data)!=s:
            data=b''.join(line for line in data.splitlines(True) if b'n==16' not in line)
            data=data.replace(b"p=from_file(t['s']) if t['s'] else dest/'0.pt'",b"""p=dest/f"{t['s']}.pt" """.rstrip())
        if f.name=='base26.py' and h(data)!=s:
            data=data[:data.index(b' import io')].rstrip()+data[data.index(b'return torch.load(p,weights'):]
        if f.name=='actor26.py' and h(data)!=s:
            data=data.replace(b'16,17,32',b'16,32')
        if f.name=='packet26.py' and h(data)!=s:data=(d/'packet26.pre6000.py').read_bytes()
        if h(data)==s:
            name=str(P(s[:16])/f.name)
            rec=tarfile.TarInfo(name);rec.size=len(data);dst.addfile(rec,io.BytesIO(data));state='matched'
    elif not f.exists():state='ephemeral'
    summary.append(dict(server=p,version=s,file=name,state=state))
 data=json.dumps(summary,indent=1).encode();rec=tarfile.TarInfo('sources.json');rec.size=len(data);dst.addfile(rec,io.BytesIO(data))
os.replace(str(fn)+'.tmp',fn);print(len(summary),sum(x['file'] is not None for x in summary),fn.stat().st_size)
