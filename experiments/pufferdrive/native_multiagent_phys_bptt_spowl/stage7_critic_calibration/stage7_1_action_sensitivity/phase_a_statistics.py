"""Pure NumPy paired by-scenario summaries for Phase A."""
import numpy as np

N_REPS = 20_000
EPS = 1e-12


def ratio(n,d):
    return np.divide(n,d,out=np.full(np.broadcast_shapes(np.shape(n),np.shape(d)),np.nan),where=d>0)


def interval(samples):
    finite = samples[1:][np.isfinite(samples[1:])]
    return np.quantile(finite,[.025,.975]).tolist() if len(finite) else [None,None]


def number(x):
    return float(x) if np.isfinite(x) else None


def describe(pre,post):
    dif = post-pre
    return dict(pre=number(pre[0]),post=number(post[0]),delta=number(dif[0]),delta_ci=interval(dif),
                relative_delta=number(dif[0]/abs(pre[0])) if abs(pre[0])>EPS else None,
                informative_bootstrap=int(np.count_nonzero(np.isfinite(dif[1:]))))


def ranks(values):
    _,ix,n = np.unique(values,return_inverse=True,return_counts=True)
    return (np.cumsum(n)-(n-1)*.5)[ix]


def scene_draws(n):
    rng = np.random.default_rng(20261204)
    counts = np.zeros((N_REPS+1,n),dtype=np.float64)
    counts[0] = 1.
    draw = rng.integers(n,size=(N_REPS,n))
    np.add.at(counts,(np.arange(1,N_REPS+1)[:,None],draw),1)
    return counts


class Clusters:
    def __init__(self,ids):
        self.ids,self.ix = np.unique(ids,return_inverse=True)
        self.n = len(self.ids)
        self.w = scene_draws(self.n)
        self.counts = np.bincount(self.ix,minlength=self.n)

    def per(self,x,mask=None):
        finite = np.isfinite(x)
        if mask is not None:
            finite &= mask
        numerator = np.bincount(self.ix[finite],weights=x[finite],minlength=self.n)
        return ratio(numerator,np.bincount(self.ix[finite],minlength=self.n))

    def scene_mean(self,values):
        ok = np.isfinite(values)
        return ratio(self.w[:,ok]@values[ok],self.w[:,ok].sum(1))

    def average(self,values,mask=None):
        return self.scene_mean(self.per(values,mask))

    def fractions(self,groups):
        n = np.stack([np.bincount(self.ix,weights=x,minlength=self.n)
                      for x in groups],axis=1)
        weights = self.counts[:,None]
        return self.w@(n/weights)

    def distribution(self,x,quantiles):
        on = np.isfinite(x)
        order = np.flatnonzero(on)[np.argsort(x[on],kind='stable')]
        base = np.bincount(self.ix[on],minlength=self.n)
        ix = self.ix[order]
        values = x[order]
        if not len(values):
            return {str(p):dict(value=None,ci=[None,None]) for p in quantiles}
        parts = []
        for w in np.array_split(self.w, max(1,len(self.w)//128)):
            m = (w[:,ix]/base[ix]).cumsum(1)
            total = m[:,-1]
            q = [(m>=total[:,None]*p).argmax(1) for p in quantiles]
            parts.append(np.where(total[:,None]>0,values[np.stack(q,1)],np.nan))
        arr = np.concatenate(parts)
        return {str(q):dict(value=number(arr[0,i]),ci=interval(arr[:,i])) for i,q in enumerate(quantiles)}


def variability(groups,scores):
    """Input [state query, action draw]; give each scene one unit of weight."""
    within = scores.var(1)
    means = scores.mean(1)
    within_mean = groups.average(within)
    between = np.maximum(0,groups.average(means*means)-groups.average(means)**2)
    std = np.sqrt(within)
    return dict(S_a_mean=groups.average(std),S_a_median=weighted_scene_median(groups,groups.per(std)),
                V_action=within_mean,V_state=between,R_action=within_mean/(between+within_mean+EPS),
                S_a_over_state_std=ratio(groups.average(std),np.sqrt(between)))


def weighted_scene_median(groups,values):
    mask = np.isfinite(values)
    ix = np.flatnonzero(mask)[np.argsort(values[mask],kind='stable')]
    if not len(ix):
        return np.full(len(groups.w),np.nan)
    mass = groups.w[:,ix].cumsum(1)
    total = mass[:,-1]
    left = (mass>=total[:,None]/2).argmax(1)
    right = (mass>total[:,None]/2).argmax(1)
    return np.where(total>0,(values[ix[left]]+values[ix[right]])/2,np.nan)


def endpoint_variability(groups,values):
    means = groups.per(values)
    centred = values-means[groups.ix]
    local = groups.average(centred**2)
    overall = np.maximum(0,groups.average(values**2)-groups.average(values)**2)
    return dict(within_prediction_std=groups.average(np.sqrt(groups.per(centred**2))[groups.ix]),
                total_prediction_std=np.sqrt(overall),R_within=local/(overall+EPS))


def rank_metrics(groups,pred,true):
    results = [[] for _ in range(4)]
    for case in range(groups.n):
        on = groups.ix==case
        p,y = pred[on],true[on]
        if len(p)>1 and np.ptp(p)>EPS and np.ptp(y)>EPS:
            spearman = np.corrcoef(ranks(p),ranks(y))[0,1]
            i,j = np.triu_indices(len(y),1)
            a,b = np.sign(p[i]-p[j]),np.sign(y[i]-y[j])
            tau = (a*b).sum()/np.sqrt(np.count_nonzero(a)*np.count_nonzero(b))
        else:
            spearman=tau=np.nan
        control = y[p==p.min()].mean()
        for v,z in zip(results,(spearman,tau,control-y.min(),control)):
            v.append(z)
    return dict(zip(('Spearman','Kendall_tau_b','Top1_regret','Top1_true_cost'),
                    (groups.scene_mean(np.asarray(v)) for v in results)))


def binary_metrics(groups,pred,label,budget):
    labelled = label>=0
    pos = label==1
    safe = pred<=budget
    counts = dict(dangerous=int(pos.sum()),safe_known=int((label==0).sum()),censored=int((label<0).sum()),
                  true_danger_rejected=int((pos&~safe).sum()),true_danger_accepted=int((pos&safe).sum()),
                  predicted_safe_labelled=int((labelled&safe).sum()))
    ix = np.flatnonzero(labelled)
    order = ix[np.argsort(-pred[ix],kind='stable')]
    scene = groups.ix[order]
    sizes = np.bincount(scene,minlength=groups.n)
    signal = pos[order].astype(float)
    if not len(order):
        return {k:np.full(len(groups.w),np.nan) for k in ('AUROC','AUPRC','Dangerous_Recall','False_Safe_Rate')},counts
    boundary = np.r_[0,np.flatnonzero(np.diff(pred[order]))+1]
    scores = []
    for w in np.array_split(groups.w,max(1,len(groups.w)//200)):
        base = w[:,scene]/sizes[scene]
        p = np.add.reduceat(base*signal,boundary,axis=1)
        n = np.add.reduceat(base*(1-signal),boundary,axis=1)
        pc,nc = np.cumsum(p,axis=1),np.cumsum(n,axis=1)
        positives,negatives = pc[:,-1],nc[:,-1]
        roc = ratio(np.sum(p*(negatives[:,None]-nc+.5*n),axis=1),positives*negatives)
        ap = ratio(np.nansum(p*ratio(pc,pc+nc),axis=1),positives)
        rec = ratio(base@(signal*(~safe[order])),positives)
        false_safe = ratio(base@(signal*safe[order]),base@safe[order].astype(float))
        scores.append(np.stack((roc,ap,rec,false_safe),axis=1))
    return dict(zip(('AUROC','AUPRC','Dangerous_Recall','False_Safe_Rate'),np.concatenate(scores).T)),counts
