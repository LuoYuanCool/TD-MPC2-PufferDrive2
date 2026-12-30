"""Offline re-read of retained P26B checkpoints and of the exact deployment exports."""
from base26 import *
# Re-open a full file at stage edges. Check the in-stream digest on other retained anchors via their original metadata.
def examine(k,verify):
 meta=rd(root/f'restore/{k}.json');p=Path(meta['path'])
 assert p.stat().st_size==meta['size'] and meta['run']==RUN and int(meta['anchor'][0])==k
 if verify:assert sha(p)==meta['hash']
 z=get(p)
 assert z['run']==RUN and z['gradient_updates']==k==int(z['model']['actor_update_count'])
 assert z['contract']==sha(HOME/'contract.json')
 A=z['policy_optimizer'];B=z['optimizer']
 assert not k or all(int(e['step'])==k for x in (A,B) for e in x['state'].values())
 assert k or not A['state'] and not B['state']
 rates=[g['lr'] for g in A['param_groups']]
 assert rates==[.0003 if k<330000 else .0001,.00001]
 expect={'_encoder.'+n:v for n,v in z['ec'].items()}
 expect.update({n:v for n,v in z['model'].items() if n.startswith('_pi.')})
 if k%1000:
    record=rd(root/f'proof/formal{k}.json')['proof']
    assert record['ec']==digest(z['ec']) and record['pi']==digest({n[4:]:t for n,t in expect.items() if n.startswith('_pi.')})
    st=None
 else:
    st=online(k)
    assert all(torch.equal(v,expect[n]) for n,v in st.items()) and set(st)==set(expect)
 version=z['bridge']['version']
 assert version==((k-1)//64*64+1 if k else 0)
 assert z['ema_count']==max(0,k-330000)
 if k>=330000:
    assert len(z['ema'])==38 and set(z['ema'])<=set(st)
    if k==330000:assert all(torch.equal(st[n],u) for n,u in z['ema'].items())
    if k==350000:
        ema=get(root/'snap/ema.pt')
        assert ema['ema_count']==20000 and digest(ema['model'])==ema['sha']
        assert all(torch.equal(v,z['ema'].get(n,st[n])) for n,v in ema['model'].items())
 if k in (0,100000,300000,310000,330000,350000):
    stamp=z['packet']
    for suffix in ['pt','auto.pt','solutions.pt','json']:
        assert sha(root/f'packets/{stamp}.{suffix}')==z['packet_hash'][suffix]
 return dict(step=k,path=str(p),size=meta['size'],sha256=meta['hash'],reread_hash=verify,optimizer_entries=[len(B['state']),len(A['state'])],
       control_groups=[len(g['params']) for g in A['param_groups']],lr=rates,bridge=version,replay=z['replay']['total_rows'],vstep=z['vstep'],
       ema=z['ema_count'],planner=z['assignment'] is not None,CE=dict(z['value']['count']),online=digest(st) if st else None)
def main():
 guard=lock('sealcheck');out=root/'proof/verification';out.mkdir(exist_ok=True)
 for k in [0,16,32,256,1000,5000,*range(10000,350001,10000)]:
    dst=out/f'{k}.json'
    if dst.exists():continue
    while not (root/f'snap/{k//1000*1000}.pt').exists() or k==350000 and not (root/'proof/final.json').exists():
        if (root/'STOP').exists():return
        time.sleep(45)
    r=examine(k,k in [0,16,1000,50000,100000,140000,200000,250000,300000,310000,330000,350000])
    write(dst,r);print('SEALED',k,r['reread_hash'],r['optimizer_entries'],r['ema'],time.ctime())
 full=rd(root/'proof/final.json')
 for path,h in full['sha'].items():assert sha(path)==h
 items={}
 for k in [*range(0,350001,1000),'ema']:
    p=root/f'snap/{k}.pt';q=get(p)
    assert digest(q['model'])==q['sha'] and q['run']==RUN
    if k!='ema' and k<350000:assert q['sha']==rd(root/f'packets/{k}.json')['version']
    items[str(k)]=dict(model=q['sha'],size=p.stat().st_size,path=str(p.resolve()),sha256=sha(p))
 write(root/'proof/snapshots.json',items);print('SEAL COMPLETE',len(items))
if __name__=='__main__':main()
