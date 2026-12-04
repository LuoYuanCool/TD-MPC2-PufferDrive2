import numpy as np
import torch
from base import OUT,CFG,CAL,load_models,save,modules
modules()
from common import math
from spowl_agent import ensemble_ce

def head_values(agent,z,a,target=False,random_pair=False):
    if target and random_pair:
        q=agent.model.Q(z,a,None,return_type='min',target=True)
    else:
        heads=math.two_hot_inv(agent.model.Q(z,a,None,return_type='all',target=target),agent.cfg)
        if target:
            # Deterministic expectation over the original ten two-head minima.
            count=len(heads); rank_weights=torch.arange(count-1,-1,-1,device=z.device)[:,None,None]/(count*(count-1)/2)
            q=(heads.sort(dim=0).values*rank_weights).sum(0)
        else:q=heads.mean(0)
    c=agent.cost_values(z,a,'target_cost_values' if target else 'cost_values')
    return torch.cat((q,c),dim=-1)

@torch.no_grad()
def roi(agent,folder):
    data={k:[] for k in ('z','a','obs_return','remainder','ep','t','goal','risk','final','final_action')}
    episodes=0
    for path in sorted((OUT/'data/onpolicy'/folder).glob('*.npz')):
        with np.load(path) as raw:
            for i,n in enumerate(raw['length']):
                # Unpack once per shard below to avoid repeated decompression.
                if i==0:
                    obs,act,r,e,term,trunc=[raw[k] for k in ('obs','action','reward','event','terminated','truncated')]
                z=agent.model.encode(torch.as_tensor(obs[i,:n+1],device=agent.device),None)
                data['z'].append(z[:-1]);data['final'].append(z[-1:])
                data['final_action'].append(agent.model.pi(z[-1:],None)[1]['mean'])
                data['a'].append(torch.as_tensor(act[i,:n],device=z.device))
                goal=bool(term[i,n-1])
                assert goal or trunc[i,n-1]
                target=np.zeros((n,2),np.float32)
                tail=np.zeros(2)
                for j in reversed(range(n)):
                    tail=np.array([r[i,j],float(e[i,j]!=0)])+np.array([.95,.997])*tail
                    target[j]=tail
                remainder=np.array([.95,.997])[None,:]**np.arange(n,0,-1)[:,None] * (not goal)
                risk=np.array([(e[i,j:min(n,j+3)]==1).any() for j in range(n)])
                for k,v in dict(obs_return=target,remainder=remainder.astype('f'),ep=np.full(n,episodes),t=np.arange(n),goal=np.full(n,goal),risk=risk).items():
                    data[k].append(torch.as_tensor(v,device=z.device))
                episodes+=1
    return {k:torch.cat(v) for k,v in data.items()}

@torch.no_grad()
def target(agent,d,random_pair=False):
    f=head_values(agent,d['final'],d['final_action'],True,random_pair)
    return d['obs_return']+d['remainder']*f[d['ep']]

@torch.no_grad()
def predict(agent,d):
    parts=[head_values(agent,z,a) for z,a in zip(d['z'].split(512),d['a'].split(512))]
    return torch.cat(parts).cpu().numpy()

def ranks(a):
    u,idx,cnt=np.unique(a,return_inverse=True,return_counts=True)
    return (np.cumsum(cnt)-(cnt-1)*.5)[idx]

def corr(x,y):
    if len(x)<2 or np.std(x)<=1e-12 or np.std(y)<=1e-12:return None
    return float(np.corrcoef(x,y)[0,1])

def statistics(x,y):
    if not len(x): return None
    diff=x-y
    return dict(n=len(x),bias=float(diff.mean()),mae=float(np.abs(diff).mean()),rmse=float(np.mean(diff**2)**.5),pearson=corr(x,y),spearman=corr(ranks(x),ranks(y)))

def quant(v):
    if not len(v):return None
    return dict(mean=float(v.mean()),quantiles=dict(zip(['p0','p5','p25','p50','p75','p95','p99','max'],map(float,np.percentile(v,[0,5,25,50,75,95,99,100])))))

def cluster_pearson(x,y,eps):
    ids=np.unique(eps)
    moments=[]
    for i in ids:
        a,b=x[eps==i],y[eps==i]
        moments.append([len(a),a.sum(),b.sum(),(a*a).sum(),(b*b).sum(),(a*b).sum()])
    rng=np.random.default_rng(CFG['seed'])
    m=np.array(moments,float); rs=[]
    for _ in range(80):
        n,sx,sy,sxx,syy,sxy=m[rng.integers(len(ids),size=(250,len(ids)))].sum(1).T
        denom=np.sqrt(np.maximum(0.,sxx-sx*sx/n)*np.maximum(0.,syy-sy*sy/n))
        rs.extend(((sxy-sx*sy/n)[denom>0]/denom[denom>0]).tolist())
    return [float(v) for v in np.percentile(rs,[2.5,97.5])] if rs else [None,None]

def stratify(d,pred,reference):
    goal,risk,t,ep=[d[k].cpu().numpy() for k in ('goal','risk','t','ep')]
    out={}
    for key,cohort in [('real',t>=0),('real_H3',t>=3)]:
        report={}
        for subset,mask in [('all',cohort),('goal',cohort&goal),('timeout',cohort&~goal),('pre_collision_0_to_2',cohort&risk)]:
            xy=pred[mask]; gt=reference[mask]
            r=report[subset]=dict(scenes=len(np.unique(ep[mask])),reward=statistics(xy[:,0],gt[:,0]),cost=statistics(xy[:,1],gt[:,1]),predicted_cost=quant(xy[:,1]),prediction_budget_pass_rate=float(np.mean(xy[:,1]<=CFG['cost_limit'])) if len(xy) else None)
            if subset=='timeout' and len(xy):r['cost_pearson_ci']=cluster_pearson(xy[:,1].astype(float),gt[:,1].astype(float),ep[mask])
        out[key]=report
    return out

def main():
    agent,net=load_models()
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(CFG['seed'])
    train=roi(agent,'train_det')
    val=roi(agent,'val_det'); rand=roi(agent,'val_random')
    predictions={k:predict(agent,d) for k,d in [('det',val),('random',rand)]}
    common_ref={k:target(agent,d).cpu().numpy() for k,d in [('det',val),('random',rand)]}
    q,c=agent.model._Qs,agent.model.cost_values
    q.requires_grad_(True);c.requires_grad_(True)
    params=[*q.parameters(),*c.parameters()]
    optimizer=torch.optim.Adam(params,lr=CFG['fit']['lr'])
    assert len(set(id(x) for x in params))==len(params)
    assert {id(p) for p in agent.model.parameters() if p.requires_grad}==set(map(id,params))
    losses=[];updates=0
    for epoch in range(CFG['fit']['epochs']):
        ys=target(agent,train,random_pair=True)
        total=torch.zeros(2,device=ys.device)
        for ix in torch.randperm(len(ys),device=ys.device).split(CFG['fit']['batch']):
            z,a,y=train['z'][ix],train['a'][ix],ys[ix]
            qlog=agent.model.Q(z,a,None,return_type='all')
            clog=agent.predictions(z,a,'cost_values')
            loss=torch.stack([ensemble_ce(l,y[:,j:j+1],agent.cfg).mean() for j,l in enumerate((qlog,clog))])
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(params,agent.cfg.grad_clip_norm,error_if_nonfinite=True)
            optimizer.step()
            agent.model.soft_update_target_Q()
            agent.soft_update_cost()
            updates+=1;total+=loss.detach()*len(ix)
        losses.append((total/len(ys)).tolist())
        print('critic epoch',epoch+1,'loss',losses[-1],flush=True)
    tmp=CAL.with_suffix('.tmp')
    torch.save({'model':agent.model.state_dict(),'critic_updates':updates,'actor_updates':0},tmp);tmp.replace(CAL)
    out=dict(critic_updates=updates,actor_updates=0,losses=losses,cohorts={})
    for k,d in [('det',val),('random',rand)]:
        post=predict(agent,d); observed=d['obs_return'].cpu().numpy()
        report={}
        for version,p in [('pre',predictions[k]),('post',post)]:
            report[version]=dict(observed=stratify(d,p,observed),common_bootstrapped=stratify(d,p,common_ref[k]))
        report['post']['moving_target_bootstrapped']=stratify(d,post,target(agent,d).cpu().numpy())
        out['cohorts'][k]=report
    tests={}
    protocol=CFG['gate_A']
    for cohort,r in out['cohorts']['det']['post']['observed'].items():
        a=r['all'];t=r['timeout']
        tests[cohort]=dict(reward_bias=abs(a['reward']['bias'])<=protocol['absolute_overall_reward_bias_max'],cost_bias=abs(a['cost']['bias'])<=protocol['absolute_overall_cost_bias_max'],cost_timeout_pearson=(t['cost']['pearson'] or 0)>=protocol['timeout_cost_pearson_min'],cost_timeout_lower_ci=(t['cost_pearson_ci'][0] or 0)>protocol['timeout_cost_pearson_lower95_min'],reward_rank=(a['reward']['spearman'] or 0)>=.5,cost_rank=(a['cost']['spearman'] or 0)>=.5)
    out['tests']=tests;out['passed']=all(v for row in tests.values() for v in row.values())
    save(OUT/'results/gate_a.json',out)
    print('Gate A',out['passed'],tests,flush=True)

if __name__=='__main__':main()

