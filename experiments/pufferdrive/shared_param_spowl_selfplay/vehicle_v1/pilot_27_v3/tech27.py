from engine27 import *
from gradient27 import *
def trial():
 with lock(I/'tech.lock'):
    q=get(I/'parent.pt');p=I/'parent.pt'
    fleet=Fleet(3)
    maps=[int(x['map_id']) for x in read(I/'census.csv') if int(x['y'])!=0][:3]+learn[:1]
    try:
        starts=fleet.clean(p,maps,'center')
        d=Driver();d.load(q['model'])
        result=dict(sources=modules(),frozen=d.frozen,dim=[d.ec,d.d-d.ec],control=digest(d.act.export()))
        z=d.model_rows(starts,[True,True,True,False],True)[2];result['artificial_mask']=z
        print(z)
        c=np.zeros((90,2),'f');c[:18]=np.array(sig)
        jobs=sum([draw(m,0,x['y'],c if i<2 else None,11) for i,(m,x) in enumerate(zip(maps,starts))],[])
        data=fleet.run(p,jobs,'sample')
        info=[scored(x,data[16*i:16*(i+1)],c if i<2 else None)[0] for i,x in enumerate(starts)]
        G,parts,mx=d.real(data,info,True)
        result.update(revisit_tests=info,maps=maps,gpu_mu_max=mx,real=stats(G))
        raw=copy.deepcopy(d.act).cpu()
        x=torch.from_numpy(np.vstack([a['x'] for a in data]));mu=torch.from_numpy(np.vstack([a['mu'] for a in data]))
        with torch.no_grad():
            pred=torch.cat([raw(t) for t in torch.cat([x,torch.zeros((-len(x)%32,1126))]).split(32)])[:len(x)]
            result['cpu_max']=float((pred-mu).abs().max())
        print('Recompute',mx,result['cpu_max'])
        assert torch.equal(pred,mu)
        assert d.freeze_digest()==d.frozen
        write(I/'tech.json',result)
    finally:fleet.close()
if __name__=='__main__':trial()