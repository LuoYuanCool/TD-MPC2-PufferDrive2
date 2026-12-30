"""Fixed legal observations, external to the trainer. One-way audit with no state returned to training."""
from sim29 import *
from operators29 import state_from_obs as original_state
def main():
 h=lock('drift')
 first=load(J/'packet/0.pt')
 chosen=first['pairs']
 assert all(r['m'] in pool for r in chosen)
 x=torch.tensor(np.stack([u['root'] for u in chosen]))
 torch.testing.assert_close(state_from_obs(x),original_state(x),rtol=0,atol=0)
 y=torch.tensor(np.stack([u['real'] for u in chosen]))
 prev=prevz=None
 for k in [0,1000,5000]+list(range(10000,350001,10000)):
    while not (J/f'snap/{k}.pt').exists():
        if (J/'STOP').exists():return
        time.sleep(30)
    path=J/f'proof/drift_{k}.json'
    c,d=get_actor(k)
    with torch.inference_mode():
        z=c.e(x);raw=c(x);a=raw.tanh()
        dy=c(y).tanh();dy=dy[:,0]-dy[:,1]
        v=dict(k=k,run=RUN,actor=d,n=len(x),maps=len(set(u['m'] for u in chosen)),sat=(a.abs()>=.99).float().mean(0).tolist(),
           mu=raw.mean(0).tolist(),std=raw.std(0).tolist(),a=a.mean(0).tolist(),sd_a=a.std(0).tolist(),
           h3=[dict(m=r['m'],ax=r['ax'],tag=r['tag'],id=r['id'],ok=r['ok'].tolist(),dy=dy[i].tolist()) for i,r in enumerate(chosen)])
        if prev is not None:
            before=prev(x).tanh()
            mid=prev.head(torch.cat((state_from_obs(x),z),-1)).chunk(2,-1)[0].tanh()
            change=(mid-before);head=a-mid
            v.update(source=prior,cos=F.cosine_similarity(z[:,:512],prevz[:,:512],dim=-1).mean().item(),
               shift=(z[:,:512]-prevz[:,:512]).norm(dim=-1).mean().item(),enc=change.abs().mean(0).tolist(),
               head=head.abs().mean(0).tolist(),total=(a-before).abs().mean(0).tolist(),
               interaction=(head*change).mean(0).tolist())
        if not path.exists():atom(path,v,True)
        else:assert rdhash(path)==d
        print('probe',k,v['sat'],v['a'],v.get('total'))
        prev=c;prevz=z;prior=k
def rdhash(path):return json.loads(path.read_text())['actor']
if __name__=='__main__':main()
