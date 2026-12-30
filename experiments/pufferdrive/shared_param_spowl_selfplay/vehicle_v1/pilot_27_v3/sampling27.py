from common27 import *
sys.path.insert(0,str(H/'ref/v3'))
import updates_v3 as v3
init=rd(I/'ready.json')
sig=np.array(init['sigma']);directions=np.array(init['directions'])
cycle=rng(0,0,10).permutation(learn).tolist()

def census():
 a=read(I/'census.csv')
 assert len(a)==len(learn) and sha(I/'census.csv')==init['inputs'][str(I/'census.csv')]
 return {int(x['map_id']):dict(y=int(x['y']),ever=x['y']=='0',seen=0,main=0,fresh=0,frag=0,wide=0,changed=0) for x in a}

def choose_maps(hist,r):
 start=(r-1)*32;selected={cycle[(start+i)%len(cycle)]:'uniform' for i in range(32)}
 before=set(selected);short={}
 perm=rng(r,0,11).permutation(learn).tolist()
 def add(n,tag,pred,sort):
    choices=[m for m in perm if m not in selected and pred(hist[m])]
    chosen=sorted(choices,key=lambda m:sort(hist[m]))[:n]
    selected.update({m:tag for m in chosen});return n-len(chosen)
 short['never']=add(8,'never',lambda h:not h['ever'],lambda h:(not h['wide'],h['main']))
 short['lost']=add(8,'lost',lambda h:h['ever'] and h['y']!=0,lambda h:(not h['wide'],h['main']))
 short['fragile']=add(8,'fragile',lambda h:h['y']==0 and (h['frag'] or h['changed']),lambda h:(h['main'],-h['frag']))
 short['fresh']=add(8,'fresh',lambda h:h['y']==0 and h['fresh']>0,lambda h:(h['main']>=h['fresh']+1,-h['fresh'],h['main']))
 left=add(64-len(selected),'unsolved',lambda h:h['y']!=0,lambda h:(h['main'],h['seen']))
 if left:add(left,'fill',lambda h:True,lambda h:0)
 extra=[m for m in rng(r,0,12).permutation(learn).tolist() if m not in selected][:64]
 ids=list(selected)+extra
 assert len(set(ids))==len(ids)==128 and set(ids)<=pool
 return ids,selected,short

def ar(g):
 x=g.standard_normal((90,2))
 for i in range(1,90):x[i]=.88*x[i-1]+np.sqrt(1-.88**2)*x[i]
 return x*sig

def draw(m,r,y,c=None,rep=0,small=False):
 js=[]
 def pair(f,i,d=0,ref=0):
    g=rng(r,m,f,i,rep);v=ar(g);a=g.standard_normal()
    for s in (1,-1):js.append(dict(m=m,f=f,i=i,sign=s,ref=ref,d=np.asarray(d,'f'),noise=np.asarray(s*v,'f'),alpha=float(s*a)))
 for i in range(2):pair(20,i)
 if small:return js
 for i in range(4):pair(21,i,2*directions[i])
 if c is not None:
    assert y and c.shape==(90,2)
    # v3.tapes uses two independent Gaussian bands, in fixed pair order.
    for j,d in enumerate(v3.tapes(c,sig,[1,r,m,24,0,rep],mix=m in mix)):
        js.append(dict(m=m,f=24,i=j//2,sign=(-1)**j,d=.5*c,noise=d.astype('f'),alpha=0.,k=([0,0,.5,.25] if m in mix else [0]*4)[j]))
 elif y:
    for i,k in enumerate([20,26]):pair(22,i,0,k)
 else:
    for i in rng(r,m,25,0,rep).choice(4,2,replace=False):pair(23,int(i),2*directions[i])
 return js

def scored(center,branches,c=None):
 m=center['m'];y0=int(center['y']==0)
 assert len(branches)==16 and all(x['m']==m for x in branches)
 yy=np.array(score(branches))==0;weights=np.ones(16)
 for j,a in enumerate(branches):
    if c is not None and j>=12:
        w,grad=v3.residual_score(a['u'],a['mu'],c[:a['T']],sig,mix=m in mix)
        weights[j]=w
    else:_,grad=v3.op.path_score(a['u'],a['mu'],a['d'],sig)
    a['score']=grad
 coef=v3.coefficients(y0,yy[:4],yy[4:12],yy[12:],weights[12:])
 for j,a in enumerate(branches):
    a['j']=j;a['coef']=coef[j];a['w']=weights[j]
 S=int(yy[:4].sum());W=int(yy[4:].sum())
 chosen=None
 if not y0 and not S and W:
    val=lambda j:np.mean(((branches[j]['u']-branches[j]['mu'])/sig)**2)
    j=min(np.flatnonzero(yy),key=val);q=branches[j]
    chosen=dict(j=int(j),energy=float(val(j)),T=q['T'],c=np.pad(q['u']-q['mu'],((0,90-q['T']),(0,0))))
 return dict(m=m,S=S,W=W,successes=yy.astype(int).tolist(),eligible=c is not None,mix=m in mix,F=not(y0 or S or W),K=bool(y0),
     weights=weights[12:].tolist(),eligible_hit=int(yy[12:].sum()),w_hit=float(weights[12:]@yy[12:]),wide=bool(chosen),
     coefficient=coef.tolist(),nonzero=int(np.count_nonzero(coef))),chosen

def collect(fleet,p,r,hist,res):
 ids,sources,short=choose_maps(hist,r)
 starts=fleet.clean(p,ids,'center','anchor')
 if r==1:
    ref={int(x['map_id']):x for x in read(I/'census.csv')}
    assert all(x['trace']==ref[x['m']]['trace'] and x['y']==int(ref[x['m']]['y']) for x in starts)
 jobs=[];use={}
 for z in starts[:64]:
    m=z['m']
    if z['y'] and m in res:use[m]=res[m]['c']
    jobs.extend(draw(m,r,z['y'],use.get(m)))
 data=fleet.run(p,jobs,'sample','explore')
 info=[];new={}
 for i,x in enumerate(starts[:64]):
    m=x['m'];br=data[16*i:16*(i+1)]
    row,best=scored(x,br,use.get(m));a=hist[m]
    row.update(group='K' if x['y']==0 else ('R' if a['ever'] else 'N'),source=sources[m],center=x['y'],previous=a['y'],
        c_from=res[m]['r'] if m in use else 0)
    if best:
        new[m]=dict(r=r,**best);row.update(best=best['j'],energy=best['energy'])
    info.append(row)
 return ids,starts,jobs,data,info,new,short

def retain(h,res,starts,info,new,y,r):
 events=[]
 for i,x in enumerate(starts):
    m=x['m'];z=h[m]
    if i<64:
        a=info[i];z['main']=r
        if a['K']:z['frag']=16-a['S']-a['W']
        if a['wide']:
            res[m]=new[m];z['wide']=r
        if not x['y'] or a['S']:
            res.pop(m,None);z['wide']=0
        for tag in ['wide','eligible','S','W','F']:
            if a[tag] and tag not in z.get('first',{}):
                z.setdefault('first',{})[tag]=r
                if tag in ('wide','eligible'):events.append((tag,m))
    if y[i]==0 and (x['y']!=0 or z['y']!=0):
        z['fresh']=r
        events.append(('recover' if z['ever'] or x['y']==0 else 'new',m))
    if (z['y']==0)!=(x['y']==0) or (x['y']==0)!=(y[i]==0):z['changed']+=1
    z.update(ever=z['ever'] or x['y']==0 or y[i]==0,y=y[i],seen=r)
    if not y[i]:res.pop(m,None);z['wide']=0
 return events
