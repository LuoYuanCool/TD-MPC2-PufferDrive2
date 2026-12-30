"""Locked terminal raw then EMA. Same rosters, native simulation and batching as eval20."""
from base26 import HOME,root,RUN,sha as checksum,rd,get,roster,lock as acquire
from time import perf_counter
import os,sys,json
import torch,numpy as np
from cohorts17 import V,digest,directory,key,read,write
OUT=root/'eval/official'
def actor(model11, layout):
    # Architecture only. Never use another experiment's parameters as a template.
    model11.cv4.base.enforce_strict_fp32(20261119, label='P26B/terminal')
    ag, _, _ = model11.create_agent(layout, dict(seed=1, awm=False, gru=False), compile_flag=False)
    ag.model.eval()
    return ag


def infer(traffic, ema, head):
    os.environ['P11_WOMD'] = '1' if traffic == 'womd' else '0'
    sys.path.insert(0, str(V / 'pilot_11'))
    import model11
    from common_sp import EVAL_SEED
    model11.env._private_bridge.__globals__['BUILD'] = HOME/'P26B'/'cache'
    if traffic == 'womd':
        import collect17 as c
        ck=get(ema)
        c.enforce_strict_fp32(c.EVAL_SEED,label='P26B/WOMD')
        assert ck['k']==350000 and ck['run']==RUN
        c.device='cpu'
        env=c.environment([c.roster[min(roster()[0])]],str(HOME/'maps'))
        try:model=c.install(ck['model'],env.envs[0])
        finally:env.close()
    else:
        ck=get(ema)
        assert ck['k']==350000 and ck['run']==RUN
        ag = actor(model11, rd(root/'proof/initial.json')['layout'])
        model = ck['model']
        ag.model._encoder.load_state_dict({k[9:]: v for k, v in model.items() if k.startswith('_encoder.')})
    if traffic == 'womd':
        def predict(rows, maps):
            y, t = c.rollout(rows, maps, model if head is None else head)
            return [dict(**r, outcome=i, steps=j) for r, i, j in zip(rows, y, t, strict=True)]
        return predict
    from eval11 import rollout
    weights = model if head is None else head
    ag.model._pi.load_state_dict({k[4:]: v for k, v in weights.items() if k.startswith('_pi.')})

    @torch.no_grad()
    def predict(rows, maps):
        # eval11 controls every vehicle with this Actor, even after the peer's first event.
        return [r for r in rollout(ag, False, maps, rows, True) if r['is_sdc'] and r['initial_distance'] >= 2]
    return predict



def run(name,traffic):
    assert name in ('raw','ema') and traffic in ('womd','self')
    guard=acquire('terminal')
    seal=rd(root/'proof/final.json')
    assert seal['run']==RUN and seal['s']==350000 and seal['order']==['raw','ema']
    ema=root/'snap'/('350000.pt' if name=='raw' else 'ema.pt')
    sha=base_sha=digest(ema);assert sha==seal['sha'][str(ema)]
    head=None;lock=rd(HOME/'official/lock.json')
    assert lock==rd(HOME/'contract.json')['official']
    predict=None
    batch=48 if traffic=='womd' else 16
    for split,n in lock['sizes'].items():
        start=perf_counter()
        roster=HOME/'official'/f'{split}.csv'
        manifest=digest(roster)
        assert manifest==lock['hashes'][split]
        cases=[dict(r,cohort=split) for r in read(roster)]
        assert len(cases)==n
        folder=OUT/split/traffic
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{name}.csv'
        info=path.with_suffix('.json')
        if info.is_file():
            saved=json.loads(info.read_text())
            assert (saved['checkpoint'],saved['encoder'],saved['manifest'],saved['output'])==(sha,base_sha,manifest,digest(path))
            continue
        source='simulator'
        if predict is None:predict=infer(traffic,ema,head)
        maps=directory(split)
        inputs=cases
        if traffic=='self' and split=='test':
            from eval11 import scenarios
            _,inputs=scenarios('self')
        rows=[]
        for i in range(0,len(inputs),batch):rows.extend(predict(inputs[i:i+batch],maps))
        assert list(map(key,cases))==list(map(key,rows))
        data=[dict(**r,outcome=int(o['outcome']),steps=int(o['steps'])) for r,o in zip(cases,rows,strict=True)]
        assert all(0<=r['outcome']<=3 and 1<=r['steps']<=90 for r in data)
        write(path,data)
        counts=np.bincount([r['outcome'] for r in data],minlength=4).tolist()
        t=round(perf_counter()-start,2)
        info.write_text(json.dumps(dict(model=name,traffic=traffic,split=split,checkpoint=sha,encoder=base_sha,
            manifest=manifest,output=digest(path),source=source,counts=counts,seconds=t),indent=2))
        print(name,traffic,split,counts,t,flush=True)


if __name__=='__main__':run(sys.argv[1],sys.argv[2])
