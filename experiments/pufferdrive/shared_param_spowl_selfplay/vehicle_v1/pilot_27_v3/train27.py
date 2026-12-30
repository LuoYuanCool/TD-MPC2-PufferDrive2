"""One invocation per arm. A completed round is sealed by done.json after a real reload."""
from candidates27 import *
from engine27 import Fleet
import shutil,resource

def branch_data(folder,bases,data,jobs):
 rows=bases+data
 # All commands, means, directions, implicit masks (T), seeds, state hashes.
 # Retain raw observations for all center paths and one full map panel per round.
 idx=list(range(128))+list(range(128,144))
 def stack(z,k):return np.vstack([v[k] for v in z])
 p=folder/'trajectories.npz'
 np.savez(p,ids=np.array([q['m'] for q in rows]),T=[q['T'] for q in rows],y=score(rows),
    hashes=[a['trace'] for a in rows],observed=idx,x=stack([rows[i] for i in idx],'x'),mu=stack(rows,'mu'),
    command=stack(data,'u'),direction=stack(data,'d'),coef=[q['coef'] for q in data],weights=[q['w'] for q in data],
    family=[x['f'] for x in jobs],pair=[x['i'] for x in jobs],sign=[x['sign'] for x in jobs],alpha=[x['alpha'] for x in jobs],
    offset=[x.get('k',0.) for x in jobs],ref=[x.get('ref',0) for x in jobs])
 return sha(p)

def follow(fleet,p,queue,r):
 q=queue.pop(r,[]);out=[]
 if not q:return out
 ids=sorted({m for _,_,m in q});near=sorted({m for _,tag,m in q if tag in ('wide','eligible')})
 yy=dict(zip(ids,score(fleet.clean(p,ids,'short','follow'))))
 if near:
    samples=fleet.run(p,[j for m in near for j in draw(m,r,yy[m],rep=201,small=True)],'sample','follow_S')
    nw={m:score(samples[j*4:j*4+4]).count(0) for j,m in enumerate(near)}
 else:nw={}
 for k,tag,m in q:out.append([k,tag,m,r-k,yy[m],nw.get(m)])
 return out
def assess(fleet,p,r,d,shadow):
 out={}
 if r%8==0:
    if shadow:
        yy=shadow['audit']['actual']
    else:yy=score(fleet.clean(p,audit,'short','audit'))
    out['audit']=counter(yy)
    table(d/'audit.csv',[dict(**identity(m),y=y) for m,y in zip(audit,yy,strict=True)])
 if r%32==0:
    a=fleet.run(p,dev,'official','dev');out['dev']=counter(score(a));table(d/'dev.csv',a)
 return out

def submit(root,o,fleet,st):
 r=st['r']+1;arm=root.name;lam=int(arm=='B')
 d=root/f'{r:03d}';d.mkdir(exist_ok=True)
 assert r<=128 and not (d/'done.json').exists()
 start=time.time();fleet.counts.clear()
 p=root/f'{r-1:03d}/actor.pt'
 def pulse(label):
    write(root/'progress.json',dict(pid=os.getpid(),arm=arm,r=r,stage=label,at=time.time(),elapsed=time.time()-start))
    print(time.strftime('%T'),arm,r,label,round(time.time()-start,2),flush=True)
 pulse('collect')
 state=get(p);assert state['sha']==st['sha']==digest(state['model'])
 o.load(state['model']);hist=st['hist'];res=st['res'];queue=st['queue']
 ids,bases,jobs,data,info,new,short=collect(fleet,p,r,hist,res)
 pulse('gradient')
 trace=branch_data(d,bases,data,jobs)
 F=np.array([a['F'] for a in info])
 G,parts,dmu=o.real(data,info,True)
 model,stop,world=o.model_rows(bases,F,r==1 or r%16==0)
 prior=st['moment'].to(o.dev)
 sol=prepare(o,r,bases[:64],info,G,model,prior,lam)
 map_influence(sol,parts,info,G,lam)
 log=sol['log']
 first=None
 if r==1:
    first=first_check(o,bases,data,G,sol)
    assert not any(a['eligible'] for a in info)
    assert torch.equal(prior,torch.zeros_like(prior)) and rd(I/'tech.json')['control']==st['sha']
 assert all(row['nonzero']==0 or row['g']>0 for row in info)
 assert all(row['group']!='K' or row['center']==0 for row in info)
 pulse('proposals')
 trial=Trial(o,fleet,p,r,arm,d,ids,bases,sol)
 log['comparisons']=compare(o,sol,trial.x,lam)
 selected=trial.run(sol)
 win=trial.pick;actual=trial.log[win]
 delta_applied=(vec([trial.states[win][n] for n in o.names]).to(o.dev)-o.theta)
 moves=(o.actions(trial.x,trial.states[win])-trial.orig).square().split([x['T'] for x in bases])
 for i,a in enumerate(info):
    a.update(accepted_y=actual['y'][i],rms=float(moves[i].mean().sqrt()),real_dot=float(G[i]@delta_applied),model_dot=float(model[i]@delta_applied))
 locked=dict(run=RUN,r=r,parent=st['sha'],arm=arm,lambda_keep=lam,selected=selected,version=actual['hash'])
 write(d/'decision.json',locked)
 assert log['groups']['K']==trial.base[:64].count(0)
 assert (win=='origin')==(actual['hash']==st['sha'])
 if win!='origin':
    assert actual['reason']=='eligible' and selected['stats']['all']['inc']<=0 and selected['stats']['all']['net']>=0
    # Verify actual chosen magnitude relative to matching no-penalty and G solutions.
    name='GM' if win.startswith('GM') else 'G';eta=.25 if win.endswith('q') else 1.
    for comp,b in [('no_penalty',sol['bare'][name]),('same_step_G',sol['z']['G']),('no_model_term',sol['z']['aug_no_M'])]:
        ref=o.candidate(sol['step'](eta*b))
        log[comp]=dict(different=not equal(ref,trial.states[win]),
            rms=float((o.actions(trial.x,ref)-o.actions(trial.x,trial.states[win])).square().mean().sqrt()))
 ver=trial.verify()
 assert ver==actual['hash'] and digest(o.act.export())==st['sha']
 pulse('audit')
 shadow=None
 if r%16==0:
    shadow=shadows(trial,o,r,lam,sol,G,stop,info,prior);write(d/'shadow.json',shadow)
 assert o.freeze_digest()==o.frozen and not o.ag.optim.state and not o.ag.pi_optim.state
 net=d/'actor.pt'
 events=retain(hist,res,bases,info,new,actual['y'],r)
 for tag,m in events:
    for lag in [1,4,16]:queue.setdefault(r+lag,[]).append([r,tag,m])
 due=follow(fleet,net,queue,r)
 evaluation=assess(fleet,net,r,d,shadow)
 zeros=st['zeros']+1 if win=='origin' else 0
 report=dict(**locked,ids=ids,short=short,info=info,basis=log,world=world,freeze=o.frozen,candidates=trial.log,first=first,
     events=events,follow=due,zeros=zeros,eval=evaluation,counts=dict(fleet.counts),saturation=(trial.orig.abs()>=.999).float().mean(0).tolist(),
     mu_diff=dmu,cost=time.time()-start,peak=int(torch.cuda.max_memory_allocated()),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
     trace=trace,at=time.time(),code=rd(root/'code.json')['hash'])
 if zeros>=2 or (not log['G']['nonzero'] or (F.any() and not log['model']['nonzero'])):
    report['warning']=dict(zeros=zeros,rank=log['rankGM'],sat=report['saturation'],frozen=True,
        gradients=[log['G']['nonzero'],log['model']['nonzero']],paths=world,aliases={k:v['shared'] for k,v in trial.log.items()},
        rejected=[a.get('reason') for a in trial.log.values()])
    print('INVESTIGATE',zeros,report['warning']['gradients'],report['warning']['rejected'])
 write(d/'round.json',report)
 ns=dict(run=RUN,arm=arm,r=r,sha=ver,parent=st['sha'],moment=sol['prior'].cpu(),hist=hist,res=res,queue=queue,
    zeros=zeros,seed=1,next_round=r+1,state_key=[1,r+1],torch_cpu=torch.get_rng_state(),torch_gpu=torch.cuda.get_rng_state(),
    inputs=init['model'],evaluation=evaluation,at=time.time())
 save(d/'state.pt',ns)
 cur=get(d/'state.pt')
 assert torch.equal(cur['moment'],ns['moment']) and cur['hist']==hist and cur['queue']==queue
 assert choose_maps(cur['hist'],r+1)==choose_maps(hist,r+1)
 assert all(np.array_equal(v['c'],cur['res'][m]['c']) for m,v in res.items())
 assert cur['sha']==digest(get(net)['model'])
 finish=dict(**locked,seconds=time.time()-start,hashes={q.name:sha(q) for q in d.iterdir() if q.is_file() and not q.name.startswith('.')})
 write(d/'done.json',finish)
 pulse('done')
 print('COMMIT',arm,r,win,selected['stats']['all']['net'],selected['stats']['all']['inc'],int(F.sum()),len(res),evaluation,round(finish['seconds'],2))
 return cur

def restore(root,o):
 arm=root.name;latest=0;prev=init['model']
 if not (root/'000/done.json').exists():
    d=root/'000';d.mkdir(exist_ok=True)
    assert snap(d/'actor.pt',get(I/'parent.pt')['model'],0,arm)==prev
    save(d/'state.pt',dict(run=RUN,arm=arm,r=0,sha=prev,hist=census(),res={},moment=torch.zeros(2,o.d),queue={},zeros=0))
    write(d/'done.json',dict(arm=arm,r=0,version=prev,hashes={k:sha(d/k) for k in ('actor.pt','state.pt')}))
 for r in range(1,129):
    d=root/f'{r:03d}'
    if not (d/'done.json').exists():break
    a=rd(d/'done.json');assert a['r']==r and a['parent']==prev and a['arm']==arm
    prev=a['version'];latest=r
 assert not any(int(f.parent.name)>latest for f in root.glob('*/done.json'))
 d=root/f'{latest:03d}'
 for n,h in rd(d/'done.json')['hashes'].items():assert sha(d/n)==h,n
 state=get(d/'state.pt');assert state['r']==latest and state['sha']==prev and state['arm']==arm and state['run']==RUN
 if latest:
    torch.set_rng_state(state['torch_cpu']);torch.cuda.set_rng_state(state['torch_gpu'])
 print('RESTORE',arm,latest,prev)
 return state
def run(arm):
 assert arm in ('A','B')
 root=J/arm
 with lock(root/'run.lock'):
    o=Driver()
    inputs={str(p):sha(p) for p in [*sorted(H.glob('*.py')),*sorted((H/'ref').rglob('*.py')),H/'cmd.sh',I/'ready.json']}
    code=dict(inputs=inputs,hash=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest(),modules=modules(),
      python=sys.version,torch=str(torch.__version__),numpy=np.__version__,arm=arm,freeze=o.frozen)
    write(root/f"version_{code['hash']}.json",code);write(root/'code.json',code)
    state=restore(root,o);fleet=Fleet(int(os.environ.get('WORKERS','8')))
    try:
        while state['r']<128:
            if (J/'STOP').exists():return
            if state['r']==1:
                # Two valid first-round proofs, no external or performance gate.
                while not all((J/k/'001/done.json').exists() for k in 'AB'):
                    if (J/'STOP').exists():return
                    time.sleep(2)
                a,b=[rd(J/k/'001/round.json') for k in 'AB']
                assert a['parent']==b['parent']==init['model'] and a['ids']==b['ids'] and a['candidates']['origin']==b['candidates']['origin']
                assert a['first'] and b['first'] and a['freeze']==b['freeze']
                assert a['basis']['groups']==b['basis']['groups'] and a['world']['forward_max']==b['world']['forward_max']==0.
                write(root/'round_one.json',dict(test='PASS',seconds=[a['cost'],b['cost']],peak=[a['peak'],b['peak']],rate='technical only'))
                state=restore(root,o)
            state=submit(root,o,fleet,state)
    finally:fleet.close()
if __name__=='__main__':run(sys.argv[1])
