"""Restartable authenticated GCS range reads. Verify generation, byte range and CRC32C.
No credential in args, logs, manifests or files. Use the configured gcloud profile.
"""
from inventory_gcs import A,B,dest,inv,url,base,token,session
import os, argparse, time, base64, hashlib, struct, threading, fcntl, json
import concurrent.futures as futures
from urllib.parse import quote
import google_crc32c as crc
objects=json.loads((inv/'metadata.json').read_bytes())
assert len(objects)==150
staging=dest.parent/'staging'
staging.mkdir(exist_ok=True)
piece=2<<20
pool=threading.local()
def verify(path,q):
    if path.stat().st_size!=int(q['size']):raise IOError('size error')
    with path.open('rb') as f:
        dig=crc.Checksum()
        h=hashlib.md5(usedforsecurity=False)
        for chunk in iter(lambda:f.read(1<<20),b''):
            dig.update(chunk);h.update(chunk)
    if dig.digest()!=base64.b64decode(q['crc32c']) or h.digest()!=base64.b64decode(q['md5Hash']):
        raise IOError('GCS data integrity check failed '+path.name)
def get(task):
    i,start,stop,path=task
    q=objects[i]
    u=url+'/'+quote(q['name'],safe='')
    lo=start; hi=stop-1
    for attempt in range(10):
        try:
            if not hasattr(pool,'s') or pool.s is None:pool.s=session()
            h={'Range':f'bytes={lo}-{hi}','Authorization':'Bearer '+token(),'Accept-Encoding':'identity'}
            p=dict(alt='media',generation=q['generation'])
            t=time.monotonic()
            with pool.s.get(u,headers=h,params=p,timeout=(6,9),stream=True,allow_redirects=False) as r:
                if r.status_code in (400,401,403,404,412,416):
                    raise ValueError('GCS status '+str(r.status_code))
                if r.status_code!=206 or r.headers.get('Content-Range')!=f"bytes {lo}-{hi}/{q['size']}":
                    raise IOError('range check')
                with path.open('r+b',buffering=0) as f:
                    f.seek(lo)
                    for data in r.iter_content(64<<10):
                        if lo+len(data)>stop or f.write(data)!=len(data):raise ValueError('write error')
                        lo+=len(data)
                        if time.monotonic()-t>8 and stop-lo>300000 and attempt<4:
                            raise TimeoutError('slow connection')
            if lo!=stop:raise IOError('incomplete range')
            return i,stop-start,attempt
        except ValueError:raise
        except Exception as ex:
            if pool.s is not None:pool.s.close()
            pool.s=None
            if lo==stop:return i,stop-start,attempt
            if attempt>=9:raise RuntimeError((i,lo,stop,type(ex).__name__)) from None
            time.sleep(min(.15*(1+attempt),2))
def tasks(ids,remaining):
    for i in ids:
        q=objects[i]
        target=dest/q['name'].split('/')[-1]
        if target.exists():
            verify(target,q)
            continue
        if (dest/(target.name+'_.gstmp')).exists():continue
        path=staging/(target.name+'.part')
        size=int(q['size'])
        with path.open('wb') as f:f.truncate(size)
        remaining[i]=[size,path,target,q]
        for lo in range(0,size,piece):yield i,lo,min(lo+piece,size),path
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    ap.add_argument('--first',type=int,default=149)
    ap.add_argument('--last',type=int,default=0)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    assert 0<=args.last<=args.first<150 and 0<args.workers<=48
    lock=(staging/'range.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ids=range(args.first,args.last-1,-1)
    if args.verify:
        for i in ids:
            q=objects[i]
            verify(dest/q['name'].split('/')[-1],q)
        print('GCS verified',len(ids),'objects',flush=True)
        return
    token()
    t=last=time.monotonic()
    count=n=retry=0
    remain={}
    it=tasks(ids,remain)
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending=set()
        while True:
            while len(pending)<args.workers*3:
                task=next(it,None)
                if task is None:break
                pending.add(pool.submit(get,task))
            if not pending:break
            done,pending=futures.wait(pending,timeout=5,return_when=futures.FIRST_COMPLETED)
            for fut in done:
                i,amount,tries=fut.result()
                retry+=tries
                count+=amount
                remain[i][0]-=amount
                if remain[i][0]==0:
                    _,path,target,q=remain.pop(i)
                    verify(path,q)
                    # Only publish verified objects, never replace existing files.
                    if not (dest/(target.name+'_.gstmp')).exists():
                        try:os.link(path,target)
                        except FileExistsError:verify(target,q)
                        path.unlink()
                        n+=1
                        print('verified',i,'completed',n,'elapsed',round(time.monotonic()-t,2),flush=True)
            now=time.monotonic()
            if now-last>15:
                print('progress',count,'mean MB/s',round(count/(now-t)/1e6,2),'retries',retry,flush=True)
                last=now
    assert not remain
    print('finished',count,'mean MB/s',round(count/(time.monotonic()-t)/1e6,2),'retries',retry,flush=True)
if __name__=='__main__':main()
