import numpy as np


def ranks(v):
    _,ix,counts = np.unique(v,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)*.5)[ix]


def pearson(x,y):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def kendall(x,y):
    left,right = np.triu_indices(len(x),1)
    a,b = np.sign(x[left]-x[right]),np.sign(y[left]-y[right])
    denom = np.sqrt(np.count_nonzero(a)*np.count_nonzero(b))
    return float(np.sum(a*b)/denom) if denom else None
