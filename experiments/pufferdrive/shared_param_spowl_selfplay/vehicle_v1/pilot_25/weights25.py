"""Incremental read-only digest list. Only immutable boundary files and sealed tables."""
from base25 import *
import time,hashlib,platform
def hashfile(f):
    h=hashlib.sha256()
    with open(f,'rb') as g:
        for buf in iter(lambda:g.read(8<<20),b''):h.update(buf)
    return h.hexdigest()
def run():
    l=lock('weights');os.chdir(root)
    dest=Path('evidence/weights.json')
    weights=rd(dest) if dest.exists() else {}
    while True:
        end=rd('evidence/latest.json')['step'];done=end==140000 or Path('evidence/stop.json').exists()
        ck=Path('fast/checkpoints')
        files=sorted(ck.glob('resume-*.pt'))+sorted(ck.glob('anchor-*.pt'))+sorted(Path('fast/online').glob('*.pt'))
        files.extend([Path('fast/first_witness.pt')])
        for marker in sorted(Path('fast/pairs').glob('*.done.json')):
            files.extend(sorted(marker.parent.glob(marker.name.split('.')[0]+'.*.pt')))
            files.append(marker.parent/(marker.name.split('.')[0]+'.pt'))
        for f in files:
            key=str(f);a=f.stat()
            if key in weights:
                prev=weights[key]
                assert a.st_size==prev['size'] and a.st_mtime_ns==prev['modified']
                continue
            info=dict(path=str(f.absolute()),physical=str(f.resolve()),sha=hashfile(f),modified=a.st_mtime_ns,size=a.st_size)
            if f.parent==ck:
                o=get(f);k=o['gradient_updates']
                assert k%16==0 and o['run_id']==RUN and o['extra20']['k']==k and o['extra20']['count']['seq_slots']==(k-100000)//16
                assert all(int(t['step'])==k for t in o['policy_optimizer']['state'].values())
                info.update(k=k,anchor=o['replay'].get('anchor'),rows=o['replay']['total_rows'],policy=digest(policy_state(o['model'])))
                del o
            elif f.parent.name=='online':
                t=get(f);assert t['run']==RUN and digest(t['model'])==t['sha']
                info.update(online=t['k'],policy=t['sha'])
            elif f.name.endswith('.seq.pt'):
                assert rd(f.with_name(f.name.split('.')[0]+'.done.json'))['batch_hash']==info['sha']
            weights[key]=info
            if f.parent==ck:write(dest,weights)
        write(dest,weights);print(end,len(weights),time.ctime(),flush=True)
        if done:
            write('evidence/weights_end.json',dict(end=end,hash=sha(dest),size=sum(t['size'] for t in weights.values())))
            return
        time.sleep(30)
if __name__=='__main__':run()
