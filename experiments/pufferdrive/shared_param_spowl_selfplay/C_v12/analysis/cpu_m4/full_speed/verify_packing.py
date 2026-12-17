"""Feed complete archived input rows through an isolated, CPU-only C_v12 Replay.
The learner, PID, training environment and historical replay are never initialized or written.
"""
from setup_m4 import *
from C_v12.cv12_replay import Replay
from types import SimpleNamespace
from tensordict import TensorDict
from collections import Counter

def run(g):
    ck=torch.load(ROOT/g/'checkpoints/resume-00300000.pt',map_location='cpu',mmap=True,weights_only=False)
    assert ck['group']==g and ck['gradient_updates']==300000 and ck['spec']['mode']=='fixed_length'
    src=ck['replay']
    cap=src['capacity']
    spans=np.array(src['spans'],dtype='i8')
    s,n=spans[spans[:,0]>=src['total_rows']-cap].T
    f=src['fields']
    # Sufficient for a contiguous block and every window in it.
    cfg=SimpleNamespace(seed=int(g[1]),horizon=3,buffer_size=8192,steps=8192,batch_size=4,multitask=False,drive_envs=16)
    rep=Replay(cfg,4096,90,ck['spec']['mode'],device='cpu')
    assert rep._device.type=='cpu'
    fields=('obs','condition','task_clock','map_id','reward','event','terminated','truncated','action',
            'collection_world_step','time_limit','m_i','r_goal','initial_goal_distance','clean_goal')
    ref=Counter()
    offset=int(src['episodes'])-len(s)
    for b in range(0,len(s),64):
        size=n[b:b+64]
        start=s[b:b+64]
        count=int(size.sum())
        assert count<=rep.capacity
        ix=(int(start[0])+np.arange(count))%cap
        inp={k:f[k][ix] for k in fields}
        td=TensorDict(inp,batch_size=[count])
        pos=np.r_[0,size.cumsum()[:-1]]
        end=pos+size-1
        expected=td['event'].numpy()
        clean_before=f['clean'][ix].numpy()
        full_x=torch.cat([td[k] for k in ('obs','condition','task_clock')],dim=1)
        base=rep.total_rows
        task_mask=np.ones(count,bool)
        task_cls=np.full(count,-1,int)
        known=np.zeros(count,float)
        for a,d in zip(pos,end):
            item=td[int(a):int(d)+1]
            rep.add(item)
            ev=expected[a+1:d+1]
            bad=np.flatnonzero(ev)
            limit=bad[0]+1 if len(bad) else d-a
            task_mask[a+limit:d+1]=False
            task_cls[a:a+limit]=(89+int(ev[limit-1]) if len(bad) else
                                np.arange(limit-1,-1,-1) if td['terminated'][d] else 92)
            # Independent discounted sums, one per supervised action.
            flags=np.flatnonzero(ev)
            if len(flags):
                diff=flags[None,:]-np.arange(d-a)[:,None]
                known[a:d]=np.where(diff>=0,.997**diff,0).sum(1)
        live=np.arange(count)<np.repeat(end,size)
        task=np.flatnonzero(task_mask)
        safe=np.flatnonzero(live)
        assert np.array_equal(task_mask,live&clean_before.astype(bool))
        assert len(rep.queue)==len(rep.full)==len(size)
        assert [d[-1] for d in rep.queue]==[d[-1] for d in rep.full]==list(range(b,b+len(size)))
        assert np.array_equal(f['episode'][ix[pos]].numpy(),np.arange(b,b+len(size))+offset)
        assert np.allclose(rep.pending,known[pos],atol=2e-5,rtol=0)
        rep.pending.clear()
        # One read of the entire block for comparison. No optimizer or gradients.
        (tx,ta,ty,_),(sx,sa,sy,_)=rep.pop_outcome(int(td['collection_world_step'][end].max()),1)
        assert torch.equal(tx,full_x[task]) and torch.equal(ta,td['action'][task+1])
        assert np.array_equal(ty.numpy(),task_cls[task])
        assert torch.equal(sx,full_x[safe]) and torch.equal(sa,td['action'][safe+1])
        err=np.abs(sy.numpy()-known[safe])
        assert err.max()<1e-5
        ref['max_safety_error']=max(ref['max_safety_error'],float(err.max()))
        rows=rep._buffer._storage.get(torch.as_tensor((base+np.arange(count))%rep.capacity))
        for k in ('cost','native_event','clean','r_goal','time_limit','truncated','terminated','reward','action','obs','condition','task_clock'):
            x,y=rows[k].numpy(),f[k][ix].numpy()
            assert np.array_equal(x,y,equal_nan=True),(g,b,k)
        assert (rows['episode']+offset==f['episode'][ix]).all()
        ok=np.flatnonzero((np.arange(count)+3)<=np.repeat(end,size))
        for j in range(0,len(ok),256):
            k=ok[j:j+256][None,:]+np.arange(4)[:,None]
            obs,actions,rewards,labels,_=rep._prepare_batch(rows[torch.as_tensor(k)])
            assert torch.equal(obs,full_x[k]) and torch.equal(actions,td['action'][k[1:]])
            assert torch.equal(rewards.squeeze(-1),td['reward'][k[1:]])
            truth=torch.stack([f[name][ix[k[side:side+3]]] for name,side in
                [('terminated',1),('truncated',1),('cost',1),('time_limit',1),('r_goal',1),
                 ('clean',0),('m_i',0),('native_event',1),('clean',1)]],-1)
            assert torch.equal(labels,truth)
        ref.update(lives=len(size),short=int((size<=3).sum()),task=len(task),safety=len(safe),windows=len(ok))
        if b==0 or (b+64)%6400==0:print('private Replay',g,ref['lives'],flush=True)
    assert ref['windows']==np.maximum(n-3,0).sum()
    assert not torch.cuda.is_initialized()
    return dict(group=g,first_uid=offset,**ref)

def main():
    assert torch.get_num_threads()==2 and os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ['CUDA_VISIBLE_DEVICES']==''
    nums=pd.read_csv(OUT/'replay_check.csv').set_index('group')
    rows=[]
    for g in nums.index:
        memo=OUT/f'packed_{g}.json'
        if '--replay' not in sys.argv and memo.exists() and memo.stat().st_mtime>Path(__file__).stat().st_mtime:
            r=json.loads(memo.read_text())
        else:
            r=run(g)
            memo.with_suffix('.part').write_text(json.dumps(r,indent=2))
            memo.with_suffix('.part').replace(memo)
        assert [r[k] for k in ('lives','short','task','safety')]==list(nums.loc[g,['complete_lives','short_lives','task_action_labels','safety_action_labels']])
        rows.append(r)
        print('passed',r,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'packed.csv',index=False)
if __name__=='__main__':main()
