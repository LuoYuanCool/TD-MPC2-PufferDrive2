from setup30 import *
def warm():
 gate=lock('train')
 assert sys.argv[1:]==['scratch',RUN] and not (J/'STOP').exists()
 assert os.environ['ARM']=='P30' and (J/'proof/isolation.json').exists()
 assert not (J/'ck/zero.pt').exists() and not (J/'ck/latest.json').exists()
 status('train',0,'initialization')
 env,ag,rep,pi,spec=setup()
 col=Collector(env)
 try:
    t=time.time();x0=J/'ck/initial.pt';start=J/'ck/warm.pt'
    def store(dst):
        atom(dst,dict(run=RUN,k=0,model=ag.model.state_dict(),env=env.save(),col=col.save(),
              replay=rep.save_state() if rep.num_eps else None,rng=base.rng_state()))
    def restore(path):
        v=load(path);assert v['run']==RUN and v['k']==0
        ag.model.load_state_dict(v['model']);env.restore(v['env']);col.restore(v['col'])
        if v['replay'] is not None:rep.restore(v['replay'])
        base.restore_rng(v['rng'])
    if not x0.exists():
        describe(env,ag,rep,pi,spec)
        store(x0)
    elif not start.exists():restore(x0)
    init=json.loads((J/'proof/config.json').read_text())
    if start.exists():restore(start)
    assert init['actor']==digest(pi) and init['initial']==digest(ag.model)
    v=freeze_actor(pi,0);fd=freeze_dynamics(ag.model._dynamics,0)
    print('snapshot',v)
    assert not ag.optim.state and not ag.pi_optim.state
    if not start.exists():
        with (J/'logs/preheat.jsonl').open('w') as f:
            for tick in range(1,626):
                active=env.active_mask.astype(bool)
                a=np.zeros((env.size,env.cap,2),np.float32)
                a[active]=np.random.uniform(-1,1,(active.sum(),2)).astype('f')
                u=env.step_all_agents(a,np.ones(env.size,bool))
                col.observe_and_commit(env,a,u,rep,f,tick*16)
                if tick%125==0:status('train',0,'warm',tick=tick,lives=rep.num_eps)
        assert rep.num_eps==rep.counts['warmup'] and not (rep.queue or rep.full or rep.pending)
        store(start)
    print('warmup',rep.num_eps,rep.total_rows)
    status('train',0,'prefit')
    with patch.object(ag.model,'encode',lambda x,t:ag.model._encoder['state'](x)):
        online=fit(ag,rep,spec)
    learner=makelearner(ag,spec,online)
    assert not ag.optim.state and not ag.pi_optim.state and not int(ag.model.actor_update_count)
    assert init['initial']==digest(ag.model) and v==digest(pi) and not online.updates
    st=load(start)
    st.update(learner=learner.state_dict(),readout=online.state_dict(),rng=base.rng_state(),scale=ag.scale.state_dict(),
          optim=ag.optim.state_dict(),pi_optim=ag.pi_optim.state_dict(),actor=v,version=0,spec=spec,
          offsets={},world=10000,batch=None,flags=None,ema=None)
    atom(J/'ck/zero.pt',st)
    proof=dict(run=RUN,k=0,world=10000,actor=v,dynamics=fd,model=digest(ag.model),optimizer_states=[0,0],lives=rep.num_eps,
       rows=rep.total_rows,readout=online.info,elapsed=time.time()-t,sha=sha(J/'ck/zero.pt'))
    atom(J/'proof/zero.json',proof,True);status('train',0,'zero ready')
    print('ZERO',proof)
 finally:env.close()
if __name__=='__main__':warm()
