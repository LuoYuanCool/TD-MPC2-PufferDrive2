"""A complete state at the vector preceding each cycle. Only unchanged FIFO rows are referenced."""
import os,torch,shutil
from pathlib import Path

def compact(obj,path,atomic):
    key=obj['gradient_updates']
    r=obj['replay']
    if key%10000 and key>=992 and path.exists():
        old=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        ref=old['replay'].get('anchor')
        if ref is None:
            target=path.resolve().with_name(f"anchor-{old['gradient_updates']}.pt")
            if not target.exists():os.link(path,target)
            assert os.path.samefile(target,path)
            ref=(str(target),old['replay']['total_rows'])
        name,start=ref
        n=r['total_rows']-start
        if 0<=n<r['capacity']:
            idx=torch.arange(start,r['total_rows'])%r['capacity']
            r['anchor']=ref
            r['fields']={k:v.index_select(0,idx) for k,v in r['fields'].items()}
    # Full anchors and all evaluation boundaries are on bulk. Keep the previous exact restoration chain.
    cache=Path(__file__).resolve().parent/'fast'/os.environ['ARM']
    cache.mkdir(parents=True,exist_ok=True)
    if path.exists():
        last=path.resolve()
        prev=last.with_name('previous.pt')
        tmp=last.with_name(f'prev.{os.getpid()}.{key}')
        os.link(last,tmp)
        os.replace(tmp,prev)
        marker=path.with_name(f'latest_previous_{key}.json')
        marker.write_text(str(prev))
    if 'anchor' in r:
        fast=cache/'rolling.pt'
        assert shutil.disk_usage(cache).free>8*2**30
        atomic(obj,fast)
        if not path.is_symlink():
            tmp=path.with_name(f'.link-{os.getpid()}')
            tmp.symlink_to(fast)
            tmp.replace(path)
        else:assert path.resolve()==fast
    else:
        atomic(obj,path)

def expand(r):
    if 'anchor' not in r:return r
    name,start=r.pop('anchor')
    old=torch.load(name,map_location='cpu',mmap=True,weights_only=False)['replay']
    assert 'anchor' not in old and start==old['total_rows']
    end=r['total_rows'];cap=r['capacity']
    idx=torch.arange(start,end)%cap
    for k,values in r['fields'].items():
        a=old['fields'][k]
        b=values.new_empty((min(end,cap),*a.shape[1:]))
        b[:len(a)].copy_(a)
        b.index_copy_(0,idx,values)
        r['fields'][k]=b
    return r
