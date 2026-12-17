from eval02 import *
from planner02 import deterministic,integrate,elites,select,normals
from contextlib import ExitStack
@torch.no_grad()
def test():
    enforce_strict_fp32(EVAL_SEED,label='pilot02/short')
    ag,cfg,read=load_agent('D',300000)
    m=json.loads((VEHICLE/'manifests/train.json').read_text())
    e=VehicleEnv(m['map_dir'],16,EVAL_SEED,1,map_ids=m['map_ids'][:16],evaluation=True,condition_mode='default',route='Global')
    try:
        mask=e.active_mask.astype(bool)
        amp=amplitude(e)[mask]; p=Planner(ag,read)
        x=e.actor_observations()[mask]; n=len(x)
        ids=[e.slot_identity(i,s) for i,s in zip(*np.nonzero(mask))]
        keys=[('train',a['scenario_id'],a['track_id'],1,0) for a in ids]
        b=policy_actions(ag,x,True)
        ref=deterministic(ag.model,ag.model.encode(p.tensor(x),None)).cpu().numpy()
        assert np.array_equal(b,ref)
        print(n,ag.scale.value)
        cpu,cuda=torch.get_rng_state(),torch.cuda.get_rng_state()
        for mode in ('S','R','S'):
            y,d=p.plan(x,b,amp,keys,mode,True)
            print(mode,y[:1],p.last_timing,d['changed'].sum(),d['gap'].mean())
        rev=np.arange(n)[::-1].copy()
        def batch(i):
            return p.plan(x[i],b[i],amp[i],[keys[j] for j in i])[0]
        order=np.max(abs(batch(rev)[::-1]-y))
        split=np.max(abs(np.concatenate([batch(i) for i in np.array_split(np.arange(n),3)])-y))
        assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
        assert order==split==0
        assert np.array_equal(batch(np.arange(n)),y)
        assert np.array_equal(d['chosen_seq'][:,0],y)
        assert np.array_equal(d['baseline_seq'][:,0],b)
        assert np.array_equal(d['accept'],d['mean_score']>d['base_score'])
        assert np.array_equal(d['changed'],np.max(abs(b-y),1)>1e-5)
        assert np.array_equal(normals(keys)[rev].numpy(),normals([keys[i] for i in rev]).numpy())
        z=ag.model.encode(p.tensor(x),None)
        a=p.tensor(b)
        # Independent analytic example including simultaneous incident/goal and final legal step
        def artificial(remaining,evt):
            zt=z.clone()
            zt[:,-1]=remaining/90
            data=[]
            for h in range(3):
                zt=ag.model.next(zt,a,None)
                alive=ag.before_deadline(zt)
                assert bool((alive==(remaining>h+1)).all())
                prob=torch.zeros_like(zt[:,:4])
                prob[:,evt]=1
                data.append((torch.ones_like(zt[:,:1]),prob,alive))
            terms=[torch.ones_like(zt[:,:1]) for _ in range(3)]
            return [q[0].item() for q in integrate(data,terms[0].bool(),terms[0],lambda:terms)]
        for k in (1,2,3):
            assert np.allclose(artificial(k,0),[sum(.95**j for j in range(k)),0,0])
            assert np.allclose(artificial(k,1),[1,1,0])
            assert np.allclose(artificial(k,3),[1,0,1])
            assert np.allclose(artificial(k,2),[sum(.95**j for j in range(k)),0,1])
        artificial_full=artificial(4,0)
        assert np.allclose(artificial_full,[sum(.95**j for j in range(4)),.99**3,1])
        # Fixed tails, same three explicit actions, independent recurrence
        from common import math as tdmath
        from pilot_model import safety_members,task_scores
        seq=p.tensor(d['chosen_seq'])
        got=p.evaluate(x,d['chosen_seq'],amp)
        def reference(detach):
            u=w=torch.ones_like(z[:,:1])
            jd=jt=jp=torch.zeros_like(u)
            t=z
            for h,act in enumerate(seq.unbind(1)):
                r,ev=read(t,act)
                pn,pg,pc,pb=ev.chunk(4,1)
                jd=jd+(.95**h)*u*r
                jt=jt+(.99**h)*w*pg
                jp=jp+w*(pc+pb)
                t=ag.model.next(t,act,None)
                if detach:t=t.detach()
                u=u*(pn+pc)*ag.before_deadline(t)
                w=w*pn*ag.before_deadline(t)
            tail=deterministic(ag.model,t)
            q=torch.stack([tdmath.two_hot_inv(v,ag.cfg) for v in ag.model.Q(t,tail,None,return_type='all')]).mean(0)
            goal=task_scores(ag,t,tail)[0]
            risk=safety_members(ag,t,tail,detach=True)[0].mean(0)
            return (jd+.95**3*u*q+(jt+.99**3*w*goal)*p.tensor(amp)[:,None]).flatten(),(jp+w*risk).flatten()
        jr,jp=reference(False)
        assert all(torch.equal(l,r) for l,r in zip((jr,jp),reference(True)))
        err=max(np.abs(jr.cpu().numpy()-got['jr']).max(),np.abs(jp.cpu().numpy()-got['jp']).max())
        assert err<1e-6
        assert np.allclose(got['s_score'],got['jr']/ag.scale.value.item()-PEN*got['jp'])
        # Invalid scores, ties, fewer than eight valid elites, mandatory baseline fallback
        test=seq[:4,None].expand(-1,64,-1,-1).clone()
        scores=torch.full((4,64),float('nan'),device=ag.device)
        scores[1,0]=1.
        scores[2,0:3]=.5
        scores[3,:]=0.
        test[3,0]=float('inf')
        idx,mu,std,win,top,cnt=elites(test,scores)
        assert cnt.tolist()==[0,1,3,63] and idx[2,:3].tolist()==[0,1,2] and mu.isfinite().all()
        fallback=select(seq[:4],mu,p.tensor([[0,1],[0,0],[0,-1],[0,np.nan]]),cnt>0)
        assert torch.equal(fallback[0],seq[:4]) and not fallback[2].any()
        # Manually force a finite winning proposal and trace the submitted controls.
        manual=-seq.clone()
        chosen=select(seq,manual,p.tensor([[0.,1.]]*n),cnt.new_ones(n).bool())[0][:,0].cpu().numpy()
        actions=np.zeros((*mask.shape,2),np.float32)
        actions[mask]=chosen
        step=e.step_all_agents(actions,np.ones(len(mask),bool))
        assert np.array_equal(np.concatenate([e.envs[i].actions[:k] for i,k in enumerate(e.active_counts)]),chosen)
        assert not np.array_equal(chosen,b)
        print('PASS',order,split,err)
        atomic_write_json(ROOT/'reports/preflight.json',dict(training_maps=m['map_ids'][:16],vehicles=n,
            order_max=float(order),split_max=float(split),repeat_exact=True,scale=ag.scale.value.item(),penalty_per_01=.01*PEN,
            synthetic_clocks=[1,2,3,4],joint_events=[0,1,2,3],manual_actions=n,invalid_and_tie=True,
            candidate_counts=cnt.tolist(),noise_rng_unchanged=True,detach_identical=True,reference_max=float(err),
            deterministic_identical=True,code=files()))
    finally:e.close()
if __name__=='__main__':test()
