"""Complete the first group of GCS objects after the CLI stops.
Only reuse bytes in allocated extents of the CLI's private staging file.
Validate each completed copy against both GCS hashes before publishing it.
"""
from ranges import get,verify,token,objects,staging,dest,A,piece
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,errno,time,fcntl,sys,pathlib
def gaps(old,out,size):
    # Retain interior blocks. Boundary blocks may have only been partly written.
    pos=0
    if old.exists():
        with old.open('rb') as src:
            end=min(size,old.stat().st_size)
            while pos<end:
                try:a=src.seek(pos,os.SEEK_DATA)
                except OSError as e:
                    if e.errno==errno.ENXIO:break
                    raise
                b=min(src.seek(a,os.SEEK_HOLE),end)
                if b<=a:break
                left=min(b,a+65536)
                right=max(left,b-65536)
                if left<right:
                    yield pos,left
                    src.seek(left);out.seek(left)
                    cur=left
                    while cur<right:
                        buf=src.read(min(1<<20,right-cur))
                        if not buf:raise EOFError
                        out.write(buf);cur+=len(buf)
                    pos=right
                    # Advance to the next extent without reading boundary blocks.
                    yield pos,b
                else:yield pos,b
                pos=b
    if pos<size:yield pos,size
def begin(i,reuse):
    q=objects[i]
    dst=dest/q['name'].split('/')[-1]
    tmp=staging/(dst.name+'.first')
    if dst.exists():
        verify(dst,q)
        return []
    size=int(q['size'])
    old=dest/(dst.name+'_.gstmp')
    with tmp.open('wb') as fp:
        fp.truncate(size)
        missing=list(gaps(old,fp,size)) if reuse else [(0,size)]
    return [(i,a,min(hi,a+piece),tmp) for lo,hi in missing for a in range(lo,hi,piece)]
def finish(i):
    q=objects[i]
    dst=dest/q['name'].split('/')[-1]
    tmp=staging/(dst.name+'.first')
    old=dest/(dst.name+'_.gstmp')
    verify(tmp,q)
    try:os.link(tmp,dst)
    except FileExistsError:verify(dst,q)
    tmp.unlink()
    if old.exists():old.unlink()
def main():
    lock=(A/'download.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not any(p.exists() for p in [pathlib.Path(f'/proc/{i}') for i in sys.argv[1:]])
    # Original bulk request was cancelled before our worker pool was started.
    active=[i for i,q in enumerate(objects) if (dest/(q['name'].split('/')[-1]+'_.gstmp')).exists()]
    assert all(i<66 for i in active),active
    todo=active+[i for i in range(66) if i not in active]
    token()
    started=last=time.monotonic()
    total=retries=0
    unresolved=set()
    with ThreadPoolExecutor(max_workers=34) as pool:
        pending={};n={}
        for i in todo:
            ts=begin(i,True)
            if not ts:continue
            n[i]=len(ts)
            for x in ts:pending[pool.submit(get,x)]=i
        for fut in as_completed(pending):
            i,amount,retry=fut.result();n[i]-=1
            total+=amount;retries+=retry
            if n[i]==0:
                try:finish(i)
                except IOError:
                    print('re-fetch without reuse',i,flush=True);unresolved.add(i)
                else:print('verified',i,flush=True)
            now=time.monotonic()
            if now-last>20:
                print('bytes',total,'mean MB/s',round(total/(now-started)/1e6,2),'retry',retries,flush=True)
                last=now
        for i in unresolved:
            list(pool.map(get,begin(i,False)))
            finish(i)
    print('first 66 complete',flush=True)
if __name__=='__main__':main()
