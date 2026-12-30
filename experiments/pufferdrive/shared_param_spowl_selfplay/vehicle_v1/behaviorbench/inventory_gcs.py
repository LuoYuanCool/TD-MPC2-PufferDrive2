"""Fetch only public object metadata authorized by the Waymo user's Google account."""
from pathlib import Path
import os,sys,json,subprocess,requests,threading,time,base64,struct
B=Path(__file__).resolve().parent
A=(B/'storage').resolve()
dest=A/'womd_v1_3_1/uncompressed/scenario/validation'
inv=A/'source_inventory'
bucket='waymo_open_dataset_motion_v_1_3_1'
base='uncompressed/scenario/validation/'
url=f'https://storage.googleapis.com/storage/v1/b/{bucket}/o'
lock=threading.Lock()
expires=0
def token():
    global expires,cred
    with lock:
        if time.time()>=expires:
            cred=subprocess.check_output([str(B/'cloud.sh'),'auth','print-access-token'],stderr=subprocess.DEVNULL).decode().strip()
            assert cred
            expires=time.time()+2100
        return cred
def session():
    s=requests.Session()
    s.trust_env=False
    return s
def metadata():
    params=dict(prefix=base,maxResults=500,fields='items(name,size,generation,crc32c,md5Hash),nextPageToken')
    with session() as s:
        r=s.get(url,params=params,headers={'Authorization':'Bearer '+token()},allow_redirects=False,timeout=(12,25))
        r.raise_for_status();obj=r.json()
    assert 'nextPageToken' not in obj and len(obj['items'])==150
    rows=sorted(obj['items'],key=lambda x:x['name'])
    raw={x.split()[-1].split('/')[-1]:int(x.split()[0]) for x in (inv/'v131.list').read_text().splitlines() if 'gs://' in x}
    for i,q in enumerate(rows):
        p=f'validation.tfrecord-{i:05d}-of-00150'
        assert q['name']==base+p and int(q['size'])==raw[p]
        assert len(base64.b64decode(q['crc32c']))==4 and len(base64.b64decode(q['md5Hash']))==16
    tmp=inv/'metadata.tmp'
    tmp.write_text(json.dumps(rows,indent=2))
    tmp.replace(inv/'metadata.json')
    print('received metadata',len(rows),'shards',sum(int(q['size']) for q in rows),'bytes')
if __name__=='__main__':metadata()
