import numpy as np,json
from locate import root
from cohorts17 import read,write
from analysis19 import tables
ids=json.loads((root/'split.json').read_text())['diagnostic']
idx={i:j for j,i in enumerate(ids)}
rng=np.random.default_rng(191950)
counts=np.stack([np.bincount(v,minlength=len(ids)) for v in rng.integers(len(ids),size=(10000,len(ids)))]).astype('f8')
def calc(a,b):
    r=read(root/f'diag/{a}/350000_from{b}.csv')
    def x(key):
        return np.array([float(i[key]) if i[key] else np.nan for i in r]).reshape(-1,3)
    m=x('mid')[:,0].astype(int)
    ok=x('T')>3
    pair=ok[:,0:1]&ok[:,1:]
    y=(x('y')==0).astype(float)
    diff=lambda z:z[:,1:]-z[:,:1]
    G=x('G')
    flip=(diff(y)!=0)&pair
    out={}
    def add(name,mask,error):
        arr=np.zeros((512,2))
        arr[[idx[i] for i in m]]=np.stack([np.where(mask,error,0).sum(1),mask.sum(1)],1)
        out[name]=arr
    for path in ('real','record','free'):
        sg=x(path+'_V')
        p=x(path+'_P')
        add(path+'_brier',ok,(p-y)**2)
        add(path+'_bias',ok,p-y)
        add(path+'_delta',pair,(diff(sg)-diff(G))**2)
        add(path+'_hit',flip,diff(sg)*diff(y)>0)
        if path=='record':
            add('delta_same',pair&~flip,(diff(sg)-diff(G))**2)
            add('delta_flip',flip,(diff(sg)-diff(G))**2)
    return out
arms=['H','C0','C1']
output=[]
all_data={}
for source in arms:
    all_data[source]={a:calc(a,source) for a in arms}
all_data['pooled']={a:{k:sum(all_data[b][a][k] for b in arms) for k in all_data['H'][a]} for a in arms}
for b,group in all_data.items():
    for a,baseline in [('C1','H'),('C1','C0'),('C0','H')]:
        for k,u in group[a].items():
            v=group[baseline][k]
            assert np.array_equal(v[:,1],u[:,1])
            num=u[:,0]-v[:,0];den=u[:,1]
            n=den.sum()
            draws=counts@den
            valid=draws>0
            lo,hi=np.percentile((counts@num)[valid]/draws[valid],[2.5,97.5])
            output.append(dict(source=b,model=a,ref=baseline,metric=k,n=int(n),maps=int((den>0).sum()),value=u[:,0].sum()/n,reference=v[:,0].sum()/n,delta=num.sum()/n,lo=lo,hi=hi,valid=int(valid.sum())))
write(tables/'diagnosis_paired.csv',output)
for row in output:
    if row['source']=='pooled' and row['model']=='C1' and row['metric'] in ('record_brier','record_delta','record_hit'):
        print(*row.values())
