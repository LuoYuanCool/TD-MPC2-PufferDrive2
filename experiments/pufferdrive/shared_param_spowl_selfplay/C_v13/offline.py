"""C_v13 T1/T2: paired CPU-only probes of the C_v12 D1 300K snapshot.

The previous M2 files store magnitudes and means, so action signs and
counterfactual state-level changes require one new pass. Cache scalar outputs
only. No training environment, training-process state or policy writes.
"""
from pathlib import Path
from copy import deepcopy
import os
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'C_v12' / 'analysis' / 'cpu_m123'
sys.path.insert(0, str(OLD))
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
from base import np, pd, torch, network, tail
import m2

EPS = m2.WEAK
ZERO = 1e-12
N = m2.BATCHES
FIELDS = ('a', 'mu', 'log_sigma', 'risk', 'task', 'safe')
ARMS = ('U0','U1','U2','U3','U4')
FIXED = ('pre_all','collision_pre','offroad_pre','timeout_last5','pre_matched',
         'success_match','timeout_success_match',*(f'pre_{k}' for k in range(1,6)))
LABEL = dict(pre_all='事故前', collision_pre='碰撞前', offroad_pre='出界前', timeout_last5='超时末五步',
             pre_matched='已匹配事故前', success_match='对应成功', timeout_success_match='超时对应成功',
             replay='随机代理', **{f'pre_{k}':f'事故前 {k} 步' for k in range(1,6)})
BNAME = dict(all='全部',pos='正饱和',neg='负饱和',sat='饱和',free='未饱和')
DNAME = dict(all='全部',inside='向内',outside='向外',weak='原弱',usable='有效')
CACHE = HERE / 'T12_states.npz'


def save(name, rows):
    frame = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    m2._save(frame,HERE / (name+'.csv'))
    return frame


def frame_signals(raw):
    f = raw['risk_full',0]
    q = raw['risk_stop',0]
    assert np.array_equal(f[:,0],q[:,0])
    keep = f[:,-1].astype(bool)
    assert np.array_equal(keep,q[:,-1].astype(bool))
    return keep,np.column_stack((f[keep,0],f[keep,2],f[keep,4],q[keep,2],q[keep,4]))


def from_fixed(ag,read,saved):
    x,v,sub = m2._fixed('D1')
    # Original M2 query block first, so the paired numerical checks use its layout.
    names = ('pre_all','pre_matched','success_match','incident','collision_pre','offroad_pre')
    first = np.unique(np.concatenate([sub[k] for k in names]))
    added = np.setdiff1d(np.r_[sub['timeout_last5'],sub['timeout_success_match']],first)
    idx = np.r_[first,added]
    z = torch.from_numpy(x['z'][idx])
    rows = pd.DataFrame(dict(source='fixed',scene=x['scenario_id'][idx],track=x['track_id'][idx],
                             life=v[idx],tick=x['tick'][idx],frame=idx,batch=0))
    for k in range(1,6):
        sub[f'pre_{k}'] = np.r_[sub[f'collision_minus{k}'],sub[f'offroad_minus{k}']]
    for k in FIXED:
        rows[k]=np.isin(idx,sub[k])
    old_idx = np.searchsorted(first,sub['pre_matched'])
    assert np.array_equal(first[old_idx],sub['pre_matched'])
    # Use deterministic imagination. No historical RNG is consumed.
    traces=[]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(m2.SEED)
        for start in range(0,len(idx),1024):
            sl=slice(start,start+1024)
            valid=torch.ones(1,len(idx[sl]),dtype=torch.bool)
            amp=1.5*((torch.as_tensor(x['initial'][idx[sl]]).float()-2.)/8.).clamp(0.,1.)
            raw,*_=m2._measure(ag,read,saved,z[sl],valid,valid,amp,False)
            keep,f=frame_signals(raw)
            assert keep.all()
            traces.append(f)
    trace=np.concatenate(traces)
    assert np.max(abs(trace[:,0]-x['action'][idx,0])) < 1e-3
    return rows,trace,z,len(first),old_idx


@torch.no_grad()
def scores(ag,policy,z,eps):
    mu,raw=policy(z).chunk(2,-1)
    ls=network.math.log_std(raw,ag.model.log_std_min,ag.model.log_std_dif)
    a=(mu+ls.exp()*eps).tanh() if eps is not None else mu.tanh()
    p=network.safety_members(ag,z,a,detach=True)[0].mean(0)
    goal,safe,_=network.task_scores(ag,z,a)
    return torch.cat((a[:,:1],mu[:,:1],ls[:,:1],p,goal,safe),1).numpy()


def paired_step(ag,s,g,head,extra,live,eps,batch):
    old,new=g['entropy'],g['squashed']
    assert not old.requires_grad and not new.requires_grad
    size0,size3=old.norm().detach(),new.norm().detach()
    ok=bool(size3>ZERO)
    scale=(size0/size3).detach() if ok else None
    lam=s['pid_readings']['lambda_eff']
    bp=s['calibration']['b_P']
    row=dict(batch=batch,lambda_eff=lam,b_P=bp,old_norm=float(size0),new_norm=float(size3),
             denominator_small=not ok,scale=float(scale) if ok else np.nan,angle=tail._angle(old,new))
    policy=ag.model._pi
    org=torch.nn.utils.parameters_to_vector(policy.parameters()).detach()
    post=[]
    shifts=[]
    for arm in ARMS:
        if arm=='U4' and not ok:
            post.append(np.full_like(post[0],np.nan))
            continue
        entropy=old if arm in ('U0','U1','U2') else new if arm=='U3' else scale*new
        if arm=='U4':
            torch.testing.assert_close(entropy.norm(),size0,atol=1e-8,rtol=2e-5)
        risk=g['risk_stop' if arm=='U1' else 'risk_full']
        grad=(-(g['reward']+entropy)+(lam/bp*risk if arm!='U2' else 0.))/(1.+lam)
        # Every arm starts from the same populated Actor moments, with only CPU
        # execution flags changed as in M2. Never step the loaded model.
        clone=deepcopy(policy)
        par=tuple(clone.parameters())
        opt=torch.optim.Adam(par)
        state=deepcopy(s['policy_optimizer'])
        assert len(state['state'])==len(par) and len(state['param_groups'])==1
        state['param_groups'][0].update(foreach=False,capturable=False,fused=False)
        opt.load_state_dict(state)
        cursor=0
        for p in par:
            a=opt.state[p]
            assert int(a['step'])==300000 and a['exp_avg'].shape==a['exp_avg_sq'].shape==p.shape
            p.grad=grad[cursor:cursor+p.numel()].view_as(p).clone()
            cursor+=p.numel()
        assert cursor==grad.numel()
        norm=torch.nn.utils.clip_grad_norm_(par,ag.cfg.grad_clip_norm,error_if_nonfinite=True)
        opt.step()
        shift=torch.nn.utils.parameters_to_vector(par).detach()-org
        shifts.append(shift)
        row[arm+'_entropy_norm']=float(entropy.norm())
        row[arm+'_before_clip']=float(norm)
        row[arm+'_step']=float(shift.norm())
        post.append(np.vstack([scores(ag,clone,head,None),scores(ag,clone,extra,None),
                               scores(ag,clone,live,eps)]))
        del opt,state,clone,par
    for i,j in [(0,1),(0,2),(3,0),(4,0),(3,4)]:
        if max(i,j)<len(shifts):
            row[f'U{i}_U{j}_shift']=float((shifts[i]-shifts[j]).norm())
    assert torch.equal(org,torch.nn.utils.parameters_to_vector(policy.parameters()).detach())
    return np.stack(post,axis=1),row


def calculate():
    ag,read,s=m2._load('D1',300000)
    prev=pd.read_csv(OLD/'m2/_D1_300000_paths.csv')
    prev=prev[prev.space=='actor'].set_index('batch')
    check=pd.read_csv(OLD/'m2/_D1_300000_adam.csv')
    check=check[check.scope=='pre_matched'].set_index(['batch','contrast'])
    proxy=pd.read_csv(OLD/'m2/_D1_300000_proxy.csv')
    proxy=proxy[(proxy.objective=='risk_full')&(proxy.h==0)&(proxy.axis=='accel')].set_index('batch')
    fixed,trace,zfix,mid,matched=from_fixed(ag,read,s)
    head,extra=zfix[:mid],zfix[mid:]
    baseline=np.vstack([scores(ag,ag.model._pi,head,None),scores(ag,ag.model._pi,extra,None)])
    assert np.allclose(trace[:,0],baseline[:,0],rtol=0,atol=1e-3)
    replay=s['replay']
    fields=replay['fields']
    records,observations,probes,post_fixed,post_proxy=[],[],[],[],[]
    for q in ag.model._Qs:
        q[0].dropout=torch.nn.Dropout(ag.cfg.dropout)
    ag.model._pi.requires_grad_(True)
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.random.default_generator.manual_seed(m2.SEED)
        for i,idx in enumerate(m2._indices(replay),1):
            z,v,c,m,n=tail._starts(ag,replay,idx,False)
            # Peek at precisely the first noise draw, then rewind the CPU RNG.
            with torch.random.fork_rng(devices=[]):
                eps=torch.randn(len(z),2)
            raw,_,stats,g=m2._measure(ag,read,s,z,v,c,m,True)
            errors=[]
            for k in ['reward_norm','risk_full_norm','risk_stop_norm','entropy_norm','squashed_norm']:
                errors.append(abs(stats[0][k]-prev.at[i,k]))
                assert np.isclose(stats[0][k],prev.at[i,k],rtol=2e-5,atol=1e-7),(i,k,stats[0][k],prev.at[i,k])
            keep,t=frame_signals(raw)
            ref=proxy.loc[i]
            assert len(t)==ref.n and int((abs(t[:,1])<=EPS).sum())==ref.weak_a
            assert int((t[:,0]>=.99).sum())==ref.pos and int((t[:,0]<=-.99).sum())==ref.neg
            assert np.array_equal(keep,(v&c).flatten().numpy())
            ix=idx.flatten()[keep]%replay['capacity']
            ep=fields['episode'][ix].numpy()
            observations.append(pd.DataFrame(dict(source='proxy',scene=fields['map_id'][ix].numpy(),
                track=-1,life=ep,tick=np.rint(90*(1-fields['task_clock'][ix,0].numpy())).astype(int),
                frame=idx.flatten()[keep],batch=i)))
            live=z[keep]
            noise=eps[keep]
            b=scores(ag,ag.model._pi,live,noise)
            assert np.allclose(t[:,0],b[:,0],rtol=0,atol=1e-3)
            probes.append(np.column_stack((t,b)))
            with torch.random.fork_rng(devices=[]):
                y,r=paired_step(ag,s,g,head,extra,live,noise,i)
            r['norm_max_abs_error']=max(errors)
            r['m2_action_max_error']=float(np.max(np.abs(t[:,0]-b[:,0])))
            errs=[]
            for l,h in [(0,1),(0,2),(3,0)]:
                d=y[matched,l].astype('float64')-y[matched,h]
                old=check.loc[(i,f'U{l}-U{h}')]
                for k,value in [('accel_abs',abs(d[:,0]).mean()),('risk',d[:,3].mean()),('task',d[:,4].mean())]:
                    errs.append(abs(old[k]-value))
                    assert np.isclose(old[k],value,rtol=2e-5,atol=2e-7),(i,k,old[k],value)
                assert int((d[:,0]==0).sum())==int(old.accel_zero)
            r['m2_update_max_error']=max(errs)
            records.append(r)
            post_fixed.append(y[:len(fixed)])
            post_proxy.append(y[len(fixed):])
            if i%8==0:
                print('T1/T2',i,'/',N,flush=True)
    ag.model._pi.requires_grad_(False)
    # Scalar traces only. No parameters, momentum, full observations or embeddings.
    save('T12_checks',records)
    save('T12_fixed_ids',fixed)
    save('T12_proxy_ids',pd.concat(observations,ignore_index=True))
    temp=CACHE.with_suffix('.part')
    with temp.open('wb') as fp:
        np.savez_compressed(fp,fixed=np.column_stack([trace,baseline]),proxy=np.vstack(probes),
                            fixed_post=np.stack(post_fixed),proxy_post=np.concatenate(post_proxy))
    temp.replace(CACHE)


def average_weights(meta,idx):
    """Within each car, equal states. Within each scene, equal distinct cars."""
    car,inv,count=np.unique(meta['life'][idx],return_inverse=True,return_counts=True)
    scene,sc=np.unique(meta['scene'][idx],return_inverse=True)
    inv=inv.reshape(-1)
    sc=sc.reshape(-1)
    car_w=(1./count)[inv]
    return len(car),len(scene),car_w/len(car),car_w/np.bincount(sc,weights=car_w)[sc]/len(scene)


def subset(scopes, *, updates=False):
    for name,mask in scopes.items():
        if not updates or not name.startswith('pre_') or name in ('pre_all','pre_matched'):
            yield name,mask


def borders(a):
    sat=abs(a)>=.99
    return {'sat':sat,'pos':a>=.99,'neg':a<=-.99,'free':~sat,'all':np.ones(len(a),bool)}


def signals(t,path):
    if path=='full':
        return t[:,1],t[:,2]
    return t[:,1]-t[:,3],t[:,2]-t[:,4]


def ratio(gu,g):
    den=np.linalg.norm(g)
    return np.linalg.norm(gu)/den if den>EPS else np.nan


def fractions(meta,idx,flag):
    if not len(idx):
        return [np.nan]*3
    _,_,car,sc=average_weights(meta,idx)
    return flag[idx].mean(),car@flag[idx],sc@flag[idx]


def boundaries(meta,t,scopes,counts):
    a=t[:,0]
    for path in ('full','full-stop'):
        g,gu=signals(t,path)
        strong=abs(g)>EPS
        inward=strong&(a*g>0)
        outward=strong&(a*g<0)
        lost=strong&(abs(gu)<=EPS)
        for scope,chosen in subset(scopes):
            for bound,mask in borders(a).items():
                idx=np.flatnonzero(chosen&mask)
                v=idx[strong[idx]]
                m=idx[inward[idx]]
                q=idx[outward[idx]]
                row=dict(scope=scope,path=path,bound=bound,n=len(idx),
                         cars=len(np.unique(meta['life'][idx])),scenes=len(np.unique(meta['scene'][idx])),
                         weak=len(idx)-len(v),usable=len(v),inside=len(m),outside=len(q),
                         neutral=len(v)-len(m)-len(q),inside_cars=len(np.unique(meta['life'][m])),
                         inside_scenes=len(np.unique(meta['scene'][m])),lost_inside=int(lost[m].sum()),
                         lost_outside=int(lost[q].sum()),inside_ratio=ratio(gu[m],g[m]),
                         outside_ratio=ratio(gu[q],g[q]),usable_ratio=ratio(gu[v],g[v]))
                for key,ix,flag in [('inside',v,inward),('loss_in',m,lost),('loss_out',q,lost)]:
                    for suffix,value in zip(['frames','car','scene'],fractions(meta,ix,flag)):
                        row[f'{key}_{suffix}']=value
                counts.append(row)


def intervals(meta,t,scopes):
    """One joint scene resample for fixed windows. Repeated controls were collapsed."""
    a=t[:,0]
    g,gu=signals(t,'full')
    scene,idx=np.unique(meta['scene'],return_inverse=True)
    rng=np.random.default_rng(m2.SEED)
    # Noncontributing scenes have zero numerator and denominator in every ratio.
    assert len(scene)<=256
    cnt=rng.integers(256,size=(20000,256),dtype=np.int32)
    w=np.bincount((cnt+np.arange(len(cnt),dtype=np.int32)[:,None]*256).ravel(),
                  minlength=20000*256).reshape(-1,256)[:,:len(scene)].astype(float)
    rows=[]
    vals={}
    for k,scope in subset(scopes,updates=True):
        for bound in ['sat','pos','neg']:
            ix=scope&borders(a)[bound]&(abs(g)>EPS)
            n=ix&(g*a>0)
            flags=np.stack([np.bincount(idx.reshape(-1),weights=flag,minlength=len(scene))
                            for flag in (ix,n,n&(abs(gu)<=EPS))],1)
            sampled=np.vstack([flags.sum(0),w@flags])
            with np.errstate(divide='ignore',invalid='ignore'):
                for j,metric in enumerate(['inside','lost_inside']):
                    vals[k,bound,metric]=sampled[:,j+1]/sampled[:,j]
    for (k,bound,metric),r in list(vals.items()):
        if k=='pre_matched':
            vals['matched_minus_control',bound,metric]=r-vals['success_match',bound,metric]
    for (scope,bound,metric),r in vals.items():
        good=r[1:][np.isfinite(r[1:])]
        lo,hi=np.quantile(good,[.025,.975]) if len(good) else (np.nan,np.nan)
        rows.append(dict(scope=scope,bound=bound,metric=metric,point=r[0],lo=lo,hi=hi,draws=len(good)))
    save('T1_scene_intervals',rows)


def updates(meta,t,scopes,post,rows):
    # In the fixed set every state is queried under all 32 updates. Each Replay
    # action is queried under only the update using that sampled batch.
    proxy='replay' in scopes
    a=t[:,0]
    sat=borders(a)
    pairs=[(0,2,'full'),(0,1,'full-stop'),(0,1,'full'),(4,0,'full'),(3,4,'full'),(3,0,'full')]
    for l,r,path in pairs:
        g,_=signals(t,path)
        ok=abs(g)>EPS
        levels=dict(all=np.ones(len(a),bool),inside=ok&(a*g>0),outside=ok&(a*g<0),
                    weak=~ok,usable=ok)
        shift=post[...,l,:].astype('float64')-post[...,r,:]
        for scope,selected in subset(scopes,updates=True):
            for bound in ('sat','pos','neg','free','all'):
                for direct,d in levels.items():
                    if bound=='all' and direct!='all':
                        continue
                    if bound in ('pos','neg') and direct not in ('inside','outside'):
                        continue
                    if direct=='weak' and bound=='free':
                        continue
                    idx=np.flatnonzero(selected&sat[bound]&d)
                    if not len(idx):
                        continue
                    cars,scenes,cw,sw=average_weights(meta,idx)
                    if proxy:
                        bid=meta['batch'][idx]-1
                        # In-sample actions are never counted as independent held-out responses.
                        size=np.bincount(bid,minlength=N)
                        groups=np.flatnonzero(size)
                        def avg(x):
                            return np.bincount(bid,weights=x,minlength=N)[groups]/size[groups]
                        y=shift[idx]
                    else:
                        groups=np.flatnonzero(np.isfinite(shift[:,0,0]))
                        size=np.full(N,len(idx))
                        def avg(x):
                            return x.mean(1)
                        y=shift[groups][:,idx,:]
                    changes={}
                    for j,key in enumerate(FIELDS):
                        delta=y[...,j]
                        changes[key]=avg(delta)
                        changes[key+'_abs']=avg(abs(delta))
                    da=y[...,0]
                    for key,flag in [('same',da==0),('align',(da*g[idx]<0)&ok[idx]),
                                     ('oppose',(da*g[idx]>0)&ok[idx]),('valid_direction',np.broadcast_to(ok[idx],da.shape))]:
                        changes[key]=avg(flag)
                        if not proxy:
                            changes[key+'_car']=flag@cw
                            changes[key+'_scene']=flag@sw
                    if not proxy:
                        changes['a_abs_car']=abs(da)@cw
                        changes['a_abs_scene']=abs(da)@sw
                    if proxy:
                        good=np.isfinite(changes['a'])
                        groups=groups[good]
                        changes={k:v[good] for k,v in changes.items()}
                    for pos,b in enumerate(groups):
                        rows.append(dict(contrast=f'U{l}-U{r}',path=path,scope=scope,bound=bound,direction=direct,
                                         batch=b+1,n=size[b],scope_cars=cars,scope_scenes=scenes,
                                         **{k:val[pos] for k,val in changes.items()}))


def tabulate():
    counts=[]
    changes=[]
    with np.load(CACHE,allow_pickle=False) as src:
        for key in ('fixed','proxy'):
            df=pd.read_csv(HERE/f'T12_{key}_ids.csv',dtype={'scene':str})
            meta={name:df[name].to_numpy() for name in ('batch','scene','life')}
            t=src[key].astype('float64')
            assert len(t)==len(df)
            scopes={k:df[k].to_numpy(bool) for k in FIXED} if key=='fixed' else dict(replay=np.ones(len(df),bool))
            if key=='fixed':
                intervals(meta,t,scopes)
            boundaries(meta,t,scopes,counts)
            updates(meta,t,scopes,src[key+'_post'],changes)
    c=save('T1_boundaries',counts)
    u=pd.DataFrame(changes)
    for name,selector in [('T1',u.contrast.str.startswith('U0-')),('T2',~u.contrast.str.startswith('U0-'))]:
        sub=u[selector]
        save(name+'_updates',sub)
        dims=['scope','contrast','path','bound','direction']
        center=sub.groupby(dims).median(numeric_only=True).drop(columns='batch')
        fields=['a_abs','mu_abs','log_sigma_abs','risk','task','same','align']
        pool=sub.groupby(dims)[fields]
        for quantile,label in [(.1,'p10'),(.9,'p90')]:
            center=center.join(pool.quantile(quantile).add_suffix('_'+label))
        center['batches']=sub.groupby(dims).size()
        save(name+'_median',center.reset_index())
    return c,u,pd.read_csv(HERE/'T12_checks.csv')


def pick(frame,**filters):
    return frame.loc[np.logical_and.reduce([frame[k].to_numpy()==v for k,v in filters.items()])]


def show(x):
    return 'NA' if not np.isfinite(x) else f'{x:.3g}'


def pct(x):
    return 'NA' if not np.isfinite(x) else f'{x:.1%}'


def rate(n,d):
    return f'{n:,}/{d:,} ({n/d:.1%})' if d else 'NA'


def spread(q):
    return show(q.median())+' ['+show(q.quantile(.1))+', '+show(q.quantile(.9))+']' if len(q) else 'NA'


def write(name,lines):
    text='\n'.join(lines)+'\n'
    temp=HERE/(name+'.part')
    temp.write_text(text)
    temp.replace(HERE/(name+'.md'))
    print(lines[2],flush=True)


def t1(c,u,check):
    s=pick(c,scope='pre_all',path='full',bound='sat').iloc[0]
    q=pick(u,scope='pre_all',contrast='U0-U2',path='full',bound='sat',direction='inside')
    intervals_df=pd.read_csv(HERE/'T1_scene_intervals.csv')
    ci=pick(intervals_df,scope='pre_all',bound='sat',metric='inside').iloc[0]
    lines=['# T1　纵向饱和时，降低风险是否要求离开边界','',
           f'C_v12 D1 300K 首次事故前 1–5 步，在纵向饱和且有风险导数的动作中，{rate(s.inside,s.usable)} 的降风险方向朝内，'
           f'其中 {rate(s.lost_inside,s.inside)} 经 tanh 后转弱。U0 与 U2 在这些状态的纵向动作完全相同的比例为 {pct(q.same.median())}（32 批中位数）。方向来自模型，尚未验证真实避险效果。','',
           f'按车等权和先车后场景等权的向内比例依次为 {pct(s.inside_car)}、{pct(s.inside_scene)}。'
           f'按固定集 256 个原场景整体重采样 20,000 次，逐帧向内比例的 95% 区间为 [{pct(ci.lo)}, {pct(ci.hi)}]。'
           '以下窗口止于首次事故前一动作，覆盖 0.1–0.5 秒。无事故超时取末五动作。匹配复用 M2 的同一批成功对照，主表按真实场景、首生车、帧去重，避免反复匹配同一帧。','',
           '### 降风险方向与 tanh','',
           'a 为起点归一化纵向动作，g 为三步首次事故概率对 a 的导数。排除已终止、已有事故及起点权重为零的样本。|g|≤1e−7 单列为原弱，|a|≥0.99 视为饱和。'
           '降风险方向 d=−g，a·d<0 为向内，a·d>0 为向外。转弱指原有效导数经 tanh 后绝对值 ≤1e−7。范数比限向内子集，计算压缩前变量导数与动作导数的二范数之比。','',
           '| 窗口 | 饱和方向 | 场景 / 车 / 帧 | 原弱 | 向内 / 有效 | 向内转弱 / 向内 | 范数比 | 车等权向内 | 场景等权向内 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['pre_all','collision_pre','offroad_pre','timeout_last5','pre_matched','success_match','timeout_success_match','replay']:
        for bound in ['sat','pos','neg']:
            rec=pick(c,scope=name,bound=bound,path='full').iloc[0]
            lines.append(f'| {LABEL[name]} | {BNAME[bound]} | {rec.scenes:,} / {rec.cars:,} / {rec.n:,} | {rec.weak:,} | '
                         f'{rate(rec.inside,rec.usable)} | {rate(rec.lost_inside,rec.inside)} | {show(rec.inside_ratio)} | '
                         f'{pct(rec.inside_car)} | {pct(rec.inside_scene)} |')
    lines+=['','随机代理沿用 M2 的 32 批抽样及噪声，每个合法起点计一次抽样，重复抽中的起点可有不同噪声。此处按 Replay 的 episode 和 map_id 计车与地图，不能与固定集关联。'
            '固定集用确定性 Actor，后续想象也用均值动作。两种来源的相同车辆可在正负两类都出现。','',
            '![饱和时的降风险方向](T1.png)','',
            '### 同一 Adam 起点的一步对照','',
            'U0 使用完整联合梯度。U2 只去掉显式风险分子，分母保持不变。U1 只截断安全路径的后继隐状态导数。'
            'U0−U2 的预期方向为 −g。U0−U1 单独用 −(g_full−g_stop) 判断，仍按 1e−7 筛选。'
            '表中每行先固定更新前的状态、饱和与方向，再算同批两个方案的纵向动作差。完全不变按 FP32 精确相等。顺向、逆向和不变的分母均含不变样本。每列独立取批中位数，分位范围为 P10–P90。','',
            '| 窗口 | 对照 | 状态 | 方向 | 帧 | 绝对差均值 | 不变 | 顺向 | 逆向 | 车等权顺向 | 场景等权顺向 |',
            '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['pre_all','success_match','timeout_last5']:
        for contrast,path in [('U0-U2','full'),('U0-U1','full-stop')]:
            for bound,d in [('sat','inside'),('sat','outside'),('free','usable')]:
                q=pick(u,scope=name,contrast=contrast,path=path,bound=bound,direction=d)
                if len(q):
                    lines.append(f'| {LABEL[name]} | {contrast} | {BNAME[bound]} | {DNAME[d]} | {int(q.n.iloc[0])} | '
                                 f'{spread(q.a_abs)} | {pct(q.same.median())} | {pct(q["align"].median())} | '
                                 f'{pct(q.oppose.median())} | {pct(q.align_car.median())} | {pct(q.align_scene.median())} |')
    lines+=['','固定集只用于留出查询。Replay 另有按原噪声比较同批样本动作差的表，属于批内诊断。共同参数、转向及 Adam 动量都会影响一步变化，不能将动作方向理解为独立车辆的真实安全收益。','',
            f'复用原 M2 的 D1 300K 存档、首生隐状态、匹配与抽样。原表缺有符号导数和逐帧动作差，重建 32 批后，五类整网梯度范数最大偏差为 {check.norm_max_abs_error.max():.3g}，'
            f'匹配事故前动作绝对差及风险、任务均值差与 M2 的最大偏差为 {check.m2_update_max_error.max():.3g}。','',
            '[逐窗口含各偏移](T1_boundaries.csv) · [场景区间](T1_scene_intervals.csv) · [逐批](T1_updates.csv) · [跨批中位数](T1_median.csv) · [重算核对](T12_checks.csv)']
    write('T1',lines)


def t2(u,check):
    f=pick(u,scope='pre_all',bound='sat',direction='all')
    a=pick(f,contrast='U4-U0')
    b=pick(f,contrast='U3-U4')
    s=pick(f,contrast='U3-U0')
    free=pick(u,scope='pre_all',bound='free',direction='all',contrast='U3-U0')
    lines=['# T2　压缩后熵的梯度方向与强度','',
           f'C_v12 D1 300K 新旧熵的 Actor 梯度夹角中位数 {check.angle.median():.1f}°，新旧范数比中位数 {(check.new_norm/check.old_norm).median():.2f}。'
           f'事故前饱和状态上，只换方向和再恢复强度的纵向动作平均绝对差分别为 {show(a.a_abs.median())}、{show(b.a_abs.median())}。'
           f'直接换熵时，{pct(1-s.same.median())} 的饱和动作发生变化。以上为同批一步比较，未测闭环改善。','',
           'U0 沿用原 scaled_entropy。U3 使用同一高斯噪声和原动作维数缩放，加入稳定的 tanh 对数雅可比。'
           'U4 将新熵整网梯度乘上停止求导的旧范数与新范数之比，每批一个系数。所有方案共享同一份收益与风险梯度，熵缩放发生在合成、全局范数裁剪及 Adam 之前。'
           '每个批次和方案均重新恢复同一套参数、优化器超参数、步数和两阶动量。没有连续更新，U4 仅作离线判别。','',
           f'原熵和新熵整网梯度范数在 32 批的中位数 [P10, P90] 为 {spread(check.old_norm)}、{spread(check.new_norm)}，'
           f'含原熵系数，不含共同分母。梯度夹角为 {spread(check.angle)} 度，U4 缩放系数为 {spread(check.scale)}。'
           f'新范数 ≤1e−12 的批次为 {int(check.denominator_small.sum())}/{len(check)}，跳过这些批次的 U4。'
           f'U4 与旧梯度的最大范数差为 {show(abs(check.U4_entropy_norm-check.old_norm).max())}。','',
           'U4−U0 在等范数下改变方向，U3−U4 保留方向并改变强度，U3−U0 表示总变化。单个状态的有符号差可以相加，绝对值和中位数不能相加。下表列出批内平均绝对差的跨批中位数，风险和任务列为有符号均值差的跨批中位数。'
           'μ 为压缩前的纵向均值，logσ 为纵向对数标准差。风险与任务代理沿用 M2 的同一真实隐状态上的独立事故概率和折扣任务分，动作变化包括转向。这两个代理都没有真实反事实结局。','',
           '| 窗口 | 动作分层 | 梯度方向 | 对照 | 帧 | μ 绝对差 | logσ 绝对差 | 纵向绝对差 | 纵向不变 | 风险差 | 任务差 |',
           '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['pre_all','pre_matched','success_match']:
        for bound,d in [('sat','all'),('sat','inside'),('sat','outside'),('free','all')]:
            for contrast in ['U4-U0','U3-U4','U3-U0']:
                q=pick(u,scope=name,contrast=contrast,bound=bound,direction=d)
                if len(q):
                    lines.append(f'| {LABEL[name]} | {BNAME[bound]} | {DNAME[d]} | {contrast} | {int(q.n.iloc[0])} | '
                                 f'{show(q.mu_abs.median())} | {show(q.log_sigma_abs.median())} | {show(q.a_abs.median())} | '
                                 f'{pct(q.same.median())} | {show(q.risk.median())} | {show(q.task.median())} |')
    lines+=['','![同批相同状态下的熵替换](T2.png)','',
            f'直接换熵的 U3−U0 在事故前饱和与未饱和状态上，纵向平均绝对差分别为 {spread(s.a_abs)}、{spread(free.a_abs)}。'
            f'按车后按场景等权的纵向变化比例分别为 {pct(1-s.same_scene.median())} 和 {pct(1-free.same_scene.median())}。'
            '饱和状态上即使 μ 或 logσ 已变，FP32 下的 tanh 输出仍可能相同。这里的方向与强度对照只分解一次离线更新，无法确定持续训练后的事故率或通行能力。','',
            '[逐批有符号与绝对差](T2_updates.csv) · [中位数及分位数](T2_median.csv) · [熵与优化器核对](T12_checks.csv) · [T1 方法及边界定义](T1.md)']
    write('T2',lines)


def figures(c,u):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    labels=['Pre-incident','Pre-collision','Pre-offroad','Timeout','Matched safe','Replay']
    names=['pre_all','collision_pre','offroad_pre','timeout_last5','success_match','replay']
    fig,axs=plt.subplots(1,2,figsize=(9.5,4),sharey=True)
    for ax,sign,title in zip(axs,['pos','neg'],['Positive saturation','Negative saturation']):
        frame=pick(c,path='full',bound=sign).set_index('scope').loc[names]
        left=np.zeros(len(frame))
        for values,color,label in [(frame.lost_inside,'#ad4226','Inward, attenuated'),
                                   (frame.inside-frame.lost_inside,'#e8b06b','Inward, retained'),
                                   (frame.outside,'#367287','Outward')]:
            width=(values/frame.usable).to_numpy()
            ax.barh(labels,width,left=left,color=color,label=label,height=.64)
            left+=width
        ax.set(xlim=(0,1),title=title)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[['right','top','left']].set_visible(False)
    axs[0].invert_yaxis()
    fig.suptitle('D1 at 300K   |   Direction among saturated actions with a risk signal')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1))
    fig.savefig(HERE/'T1.png',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,4))
    for ax,key,title in zip(axs,['mu_abs','a_abs','same'],['Mean absolute Δμ','Mean absolute Δa','Action changed']):
        for j,bound in enumerate(['sat','free']):
            estimates=[]
            for pair in ['U4-U0','U3-U4','U3-U0']:
                q=pick(u,scope='pre_all',bound=bound,direction='all',contrast=pair)[key]
                estimates.append(np.quantile(1-q if key=='same' else q,[.1,.5,.9]))
            lo,med,hi=np.array(estimates).T
            ax.bar(np.arange(3)+.18*(2*j-1),med,.34,color=['#ad4226','#367287'][j],
                   label=['Saturated','Not saturated'][j],yerr=np.stack((med-lo,hi-med)),capsize=2)
        ax.set_xticks(range(3),['Direction','Scale','Total'])
        ax.set_title(title)
        ax.spines[['top','right']].set_visible(False)
        if key=='same':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0,1.05)
    fig.suptitle('D1 at 300K   |   Pre-incident states   ·   batch medians and 10th–90th percentiles')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1))
    fig.savefig(HERE/'T2.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    if not CACHE.exists():
        calculate()
    counts,changes,checks=tabulate()
    figures(counts,changes)
    t1(counts,changes,checks)
    t2(changes,checks)
