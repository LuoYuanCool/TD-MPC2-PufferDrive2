from setup33 import *
gate=lock('train')
assert not (J/'ck/latest.json').exists() and not (J/'proof/zero.json').exists()
v=load(J/'ck/zero.pt')
cfg=json.loads((J/'proof/config.json').read_text())
assert v['k']==0 and v['run']==cfg['run']==RUN and v['world']==10000 and not v['optim']['state'] and not v['pi_optim']['state']
assert v['actor']==cfg['actor']==get_actor(0)[1]
env,ag,rep,pi,spec=setup()
try:
    ag.model.load_state_dict(v['model']);assert digest(ag.model)==cfg['initial'] and v['spec']==spec
    rep.restore(v['replay'])
    atom(J/'proof/zero.json',dict(run=RUN,k=0,world=10000,actor=v['actor'],dynamics=digest(ag.model._dynamics),
       model=cfg['initial'],optimizer_states=[0,0],lives=rep.num_eps,rows=rep.total_rows,recovered=True,sha=sha(J/'ck/zero.pt')),True)
finally:env.close()
