"""Generate private copies of the historical entry points, with no trained state."""
from pathlib import Path
import sys,shutil,os
root=Path(__file__).resolve().parent
prev=root.parent/'pilot_19_p2'/'C1'
def change(s,before,after):
    assert s.count(before)==1,before
    return s.replace(before,after)
arm=sys.argv[1]
dst=root/arm
dst.mkdir(exist_ok=True)
(dst/'cache').mkdir(exist_ok=True)
(dst/'data').mkdir(exist_ok=True)
for stage in ['pilot_01','pilot_02_mppi','pilot_03_actor','pilot_04_collection','pilot_05_ego']:
    path=dst/stage
    for folder in ['logs','train_configs','configs']:
        (path/folder).mkdir(exist_ok=True,parents=True)
    for f in (prev/stage).glob('*.py'):
        s=f.read_text()
        if arm=='zero' and f.name=='train.py':
            s=change(s,"        assert not fresh_run or fork, 'must use a shared parent checkpoint'","        assert fresh_run and not fork")
            s=change(s,"extra19=extra.state()","extra20=dict(k=0,q=[],pairs=[],uses={},memory={},cursor=0,last=None,budget=0)")
            s=s.replace('extra19','extra20')
        else:s=s.replace('extra19','extra20')
        if arm!='zero':
            if f.name=='pilot_model.py':
                s=change(s,'    flags19 = None',"""    flags19 = None
    def restore(self,state):
        from rolling import expand
        return super().restore(expand(state))""")
            if f.name=='train.py':
                if arm in ('testA','testB'):
                    s=change(s,"                extra.after(updates,stats)","                extra.after(updates,stats)\n                return")
                s=change(s,'            base.atomic_torch_save(obj, resume)',"""            from rolling import compact
            compact(obj,resume,base.atomic_torch_save)""")
                s=change(s,'periodic = due is not None or updates%4000==0',"""periodic = due is not None or updates%1000 in (0,992)
            if extra.arm=='D' and route=='common' and not extra.count['keep_changed']:
                periodic=True""")
                s=change(s,'                save_full()\n                if signals',"""                if extra.arm=='D' and route=='common' and extra.count['keep_changed'] and not (ck/'before_keep.pt').exists():
                    os.link(resume,ck/'before_keep.pt')
                save_full()
                if signals""")
            if f.name=='train02.py':
                s=change(s,"        base.atomic_torch_save(self.full(),ck/'resume.pt')","        from rolling import compact\n        compact(self.full(),ck/'resume.pt',base.atomic_torch_save)")
                s=change(s,"if due or signals['save']:","if due or k%1000 in (0,992) or signals['save']:")
            if f.name in ('train03.py','train04.py'):
                s=change(s,"if u%2000==0 or request['save']", "if u%1000 in (0,992) or request['save']")
        (path/f.name).write_text(s)
for f in ['pilot_01/configs/entropy.json','pilot_01/configs/experiment.json','pilot_02_mppi/configs/search.json']:
    shutil.copy2(prev/f,dst/f)
for stage in ['pilot_01/common','pilot_01/D','pilot_02_mppi/T1','pilot_03_actor/R0','pilot_05_ego/R0-LR']:
    p=dst/stage
    p.mkdir(exist_ok=True)
    heavy=(root/'bulk'/arm/stage/'checkpoints').resolve()
    heavy.mkdir(parents=True,exist_ok=True)
    if not (p/'checkpoints').exists():(p/'checkpoints').symlink_to(heavy)
if len(sys.argv)>2:
    parent=sys.argv[2]
    assert parent!=arm
    src=root/parent/'pilot_01/common'
    d=dst/'pilot_01/common'
    if not (d/'checkpoints/resume.pt').exists():
        (d/'logs').mkdir(exist_ok=True)
        for f in (src/'logs').glob('*.jsonl'):shutil.copyfile(f,d/'logs'/f.name)
        os.link(src/'checkpoints/step-00000000.pt',d/'checkpoints/step-00000000.pt')
        if arm=='C' and parent=='D':
            import torch
            origin=src/'checkpoints/before_keep.pt'
            st=torch.load(origin,weights_only=False,map_location='cpu',mmap=True)
            n=st['gradient_updates']
            assert n<1000
            if n:
                for f in (src/'logs').glob('*.jsonl'):
                    if f.stem in st['offsets']:
                        with (d/'logs'/f.name).open('r+b') as h:h.truncate(st['offsets'][f.stem])
                (dst/'data/events.jsonl').write_bytes((root/'D/data/events.jsonl').read_bytes()[:st['extra20']['bytes']])
                shutil.copyfile(root/'D/update1.pt',dst/'update1.pt')
            (dst/'parent_step').write_text(str(n))
        else:origin=src/'checkpoints/resume.pt'
        os.link(origin,d/'checkpoints/resume.pt')
        (dst/'fork.txt').write_text(parent+'\n')
