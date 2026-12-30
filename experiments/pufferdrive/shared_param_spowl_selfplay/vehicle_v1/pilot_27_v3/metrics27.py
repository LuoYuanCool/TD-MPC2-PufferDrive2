"""Independent read-only accounting: python -B metrics27.py [through]. No learner imports."""
import numpy as np
import csv,json,hashlib,sys,os
from collections import Counter,defaultdict
from pathlib import Path
base=Path(__file__).resolve().parent
if base.name=='src':base=base.parent
job=base/'job'
out=base/'analysis';out.mkdir(exist_ok=True)
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as stream:
    for b in iter(lambda:stream.read(2**20),b''):h.update(b)
 return h.hexdigest()
def save(name,arr,path=out):
 a=list(arr)
 if not a:return
 p=path/(name+'.csv');t=p.with_suffix('.tmp')
 with t.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in a for k in q)))
    w.writeheader();w.writerows(a)
 t.replace(p)
def key(r):return int(r['map_id']),r['scenario_id'],int(r['track_id'])
def ys(f):
 a=read(f);q={key(x):int(x.get('y',x.get('outcome'))) for x in a}
 assert len(q)==len(a) and all(y in range(4) for y in q.values())
 return q
def counts(y):
 a,b,c,d=np.bincount(list(y),minlength=4).tolist()
 return dict(n=len(y),success=a,rate=100*a/len(y) if len(y) else '',collision=b,offroad=c,acc=b+c,timeout=d)
def diff(a,b,F=None):
 f=np.zeros(len(a),bool) if F is None else F
 M=np.bincount(np.array(a)*4+np.array(b),minlength=16).reshape(4,4)
 p=M.sum(1);q=M.sum(0)
 return dict(net=q[0]-p[0],inc=q[1:3].sum()-p[1:3].sum(),gain=q[0]-M[0,0],lost=p[0]-M[0,0],
    old_inc=M[0,1]+M[0,2],old_timeout=M[0,3],new_inc=M[[0,3],1:3].sum(),cleared=M[[1,2],:][:,[0,3]].sum(),
    F_gain=sum(x==0 and z for x,z in zip(b,f)),F_timeout_inc=sum(x==3 and y in [1,2] and z for x,y,z in zip(a,b,f)),
    collision=q[1]-p[1],offroad=q[2]-p[2],timeout=q[3]-p[3],**{f'y{i}_{j}':M[i,j] for i in range(4) for j in range(4)})
def pairs(a,b,label,left,right):
 assert a.keys()==b.keys()
 kk=sorted(a);assert len(kk)==len({m[1] for m in kk})
 x=np.array([a[m] for m in kk]);y=np.array([b[m] for m in kk])
 d=np.stack([(y==0)*1-(x==0),np.isin(y,[1,2])*1-np.isin(x,[1,2])],1)
 values,c=np.unique(d,axis=0,return_counts=True)
 s=np.random.default_rng(271280).multinomial(len(kk),c/len(kk),size=10000)@values
 lo,hi=np.percentile(s,[2.5,97.5],axis=0)
 return dict(cohort=label,left=left,right=right,n=len(x),base=sum(x==0),now=sum(y==0),lo=lo[0],hi=hi[0],acc_lo=lo[1],acc_hi=hi[1],**diff(x,y))

def gate(cands,F):
 a=cands['origin']['y'];ok={};out=[]
 for n in ['G1','Gq','GM1','GMq']:
    b=cands[n];y=b['y']
    d=diff(a,y,np.r_[F,np.zeros(64,bool)])
    for k in ['net','inc','gain','lost','old_inc','old_timeout','new_inc','cleared','F_gain','F_timeout_inc','collision','offroad','timeout']:
        assert d[k]==b['stats']['all'][k]
    tie=d['net']==0 and d['inc']==0
    good=(b['rms']>0 and d['net']>=0 and d['inc']<=0 and (not tie or (n=='Gq' and b['pred']>0 and d['new_inc']==0)))
    assert good==(b['reason']=='eligible')
    if good:ok[n]=(-d['net'],d['inc'],d['new_inc'],d['old_inc'],d['F_timeout_inc'],d['lost'],b['rms'],n.startswith('GM'),n.endswith('1'))
    out.append(dict(candidate=n,rms=b['rms'],duplicate=n!=b['shared'],reason=b['reason'],pred=b['pred'],**d))
 best=lambda names:min((n for n in names if n in ok),key=ok.get,default='origin')
 return [best(ok),best(['G1','Gq']),best(['GM1','GMq'])],out

def kkt(b,lam):
 K,F=np.array(b['K']),np.array(b['F']);err=[]
 for name in ['G','GM','aug_no_M']:
    n=b['rankG'] if name=='G' else b['rankGM']
    H=np.array(b['H'])[:,:n];M=np.array(b['M'])[F,:n];z=np.array(b['pred'][name]['z'])
    assert (z[n:]==0).all() and np.all(H[F]==0) and np.all(np.isfinite(H))
    if not n:continue
    z=z[:n];hs=np.linalg.norm(H)/8
    h=H/hs if hs>1e-12 else H*0
    v=h.mean(0)-.1*z
    if name=='GM' and F.any():
        v+=.5*F.mean()*M.mean(0)/max(1e-4,np.linalg.norm(M)/np.sqrt(len(M)))
    if K.any():v-=lam*h[K].T@np.minimum(h[K]@z,0)/K.sum()
    err.append(float(np.linalg.norm(z-(z+v)/max(1,np.linalg.norm(z+v)))))
 return max(err,default=0.)

def gap(seq):
 ids=np.flatnonzero(seq)+1
 return (int(ids[0]) if len(ids) else '',int(ids[-1]) if len(ids) else '',max(np.diff(np.r_[0,ids,len(seq)+1]))-1)
def checked(k,r):
 root=job/k/f'{r:03d}';a=rd(root/'round.json');b=a['basis'];sel=a['selected']
 done=rd(root/'done.json')
 assert done['hashes']['round.json']==sha(root/'round.json')
 assert a['arm']==k and r==a['r']==done['r'] and a['lambda_keep']==(k=='B')
 assert len(set(a['ids']))==128 and len(a['info'])==64
 assert a['counts']['anchor']==128 and a['counts']['explore']==1024
 K=np.array(b['K']);F=np.array(b['F']);M=np.array(b['M']);Z=np.array(b['zeroH'])
 assert (F==np.array([t['F'] for t in a['info']])).all() and a['world']['F']==sum(F)
 if F.any():assert a['world']['forward_max']==0.
 c=a['candidates'];choices,cr=gate(c,F);n,g,m=choices
 assert [sel[x] for x in ('pick','G_only','GM_only')]==choices
 assert done['version']==a['version']==c[n]['hash'] and (n=='origin')==(a['version']==a['parent'])
 assert a['counts'].get('candidate',0)==128*(len({c[s]['hash'] for s in ['Gq','G1','GM1','GMq','origin']})-1)
 assert ((root/'shadow.json').is_file()==(r%16==0))
 y=np.array(c[n]['y']);x=np.array(c['origin']['y']);before=x[:64];after=y[:64];ix=np.array([i['eligible'] for i in a['info']])
 assert all(0<=j<=2.00000001 for row in a['info'] for j in row['weights'])
 assert (before==0).tolist()==K.tolist()
 for t in a['info']:
    expect=(np.array(t['successes'])-int(t['K']))*np.r_[[.75/4]*4,[.25/12]*8,.25/12*np.array(t['weights'])]
    assert np.allclose(expect,t['coefficient'],rtol=1e-10,atol=1e-14)
    assert (t['g']==0 if t['F'] else True) and (not t['mg'] or t['F'])
 sig=np.array([i['g'] for i in a['info']]);gain=(before!=0)&(after==0)
 zero=Z&K
 stat=diff(x,y,np.r_[F,np.zeros(64,bool)])
 for i in cr:i.update(arm=k,r=r,selected=i['candidate']==n)
 meta=dict(arm=k,r=r,pick=n,parent=a['parent'],version=a['version'],seconds=done['seconds'],zero_streak=a['zeros'],
     valid=n!='origin',tie_update=n!='origin' and stat['net']==stat['inc']==0,real_nonzero=sum(sig>0),N=b['groups']['N'],R=b['groups']['R'],K=sum(K),F=sum(F),
     eligible=sum(ix),mix=sum(t['eligible'] and t['mix'] for t in a['info']),width_only=sum(t['wide'] for t in a['info']),
     model_nonzero=b['model']['nonzero'],full_stop=a['world'].get('full_stop_angle'),roots=a['world']['roots'],
     rmsM=b['pre_rms'],gamma=b['gamma_eff'],rankG=b['rankG'],rankGM=b['rankGM'],H_zero=sum(Z),
     zeroK=sum(zero),zeroK_loss=sum(zero&(after!=0)),zeroK_acc=sum(zero&np.isin(after,[1,2])),
     k_loss=sum(K&(after!=0)),k_acc=sum(K&np.isin(after,[1,2])),
     explored=sum(~F&~K),explored_acquired=sum(gain&~F),F_gained_G=sum(F&(np.array(c[g]['y'][:64])==0)),
     gm_exclusive=sel['model_exclusive'],over_G=stat['net']-diff(x,c[g]['y'])['net'],
     model_changed_write=bool(n.startswith('GM') and b['same_step_G']['different']),
     lambda_changed_write=bool(k=='B' and n!='origin' and b['no_penalty']['different']),
     lambda_rms=b.get('no_penalty',{}).get('rms',0.),G_GM_rms=b['comparisons']['G_GM']['rms'],
     write_rms=c[n]['rms'],dEc=c[n].get('actual',[0,0])[0],dPi=c[n].get('actual',[0,0])[1],
     sat_long=a['saturation'][0],sat_turn=a['saturation'][1],G_top=b['G']['max_fraction'],M_top=b['model']['max_fraction'],
     G_norm=b['G']['norm'],M_norm=b['model']['norm'],KKT=kkt(b,int(k=='B')),mu_max=a['mu_diff'],peak=a['peak'],
     pred_center=a['world'].get('score'),norm_action=a['world'].get('grad_action',0),norm_mu=a['world'].get('grad_mu',0),**stat)
 assert meta['KKT']<1e-5,meta
 return a,meta,cr
def lifecycle(a,meta):
 b=a['basis'];t=a['info'];name=a['selected']['pick'];win='GM' if name.startswith('GM') else 'G'
 flag=meta['valid'];delta=a['candidates'][name]['stats']['all'] if flag else {}
 # Attribution of terms within the actual chosen basis, no optimizer or alternate simulation.
 for label,stat in b['effects'].items():
    samples={'N':meta['N'],'R':meta['R'],'K':meta['K'],'S':64,'W':64,'reference':64-meta['K']-meta['eligible'],
        'residual':meta['eligible'],'importance':meta['mix']}[label]
    changed=max(stat['G'],stat['GM'])>1e-10
    yield label,samples,stat['rows'],changed,flag and stat[win]>1e-10
 count=meta['F']
 yield 'M_basis',count,meta['model_nonzero'],b['comparisons']['G_GM']['actual_different'],meta['model_changed_write']
 yield 'M_term',count,meta['model_nonzero'],b['comparisons']['gamma']['actual_different'],win=='GM' and b.get('no_model_term',{}).get('different',False)
 if a['arm']=='B':
    affected=max(b['no_lambda'][n]['harm'] for n in ['G','GM'])
    yield 'hinge',meta['K'],affected,any(b['comparisons'][n+'_cost']['actual_different'] for n in ['G','GM']),meta['lambda_changed_write']

def stats(rmax):
 csvs=defaultdict(list);trajectories={}
 for arm in 'AB':
    latest=rd(job/'init/ready.json')['model'];runs=[];trajectory=[];follow={};mech=defaultdict(list)
    for r in range(1,rmax+1):
        a,m,cr=checked(arm,r);B=a['basis'];c=a['candidates'];sel=a['selected'];n=m['pick']
        runs.append(a);trajectory.append(m)
        assert a['parent']==latest;latest=a['version']
        csvs['rounds'].append(m);csvs['candidate'].extend(cr)
        csvs['budget'].append(dict(arm=arm,r=r,**a['counts']))
        for label,count,nz,d,w in lifecycle(a,m):
            mech[label].append((count,nz,d,w))
            why='applied' if w else 'no_sample' if not count else 'no_projected_signal' if not nz else 'same_direction' if not d else 'origin' if n=='origin' else 'not_selected_or_cancelled'
            csvs['mechanism_round'].append(dict(arm=arm,r=r,name=label,samples=count,signal_rows=nz,changes_proposal=d,affects_step=w,reason=why))
        for i,u in enumerate(a['ids']):
            x=dict(arm=arm,r=r,m=u,subset='main' if i<64 else 'extra',parent=a['parent'],chosen=n,final=c[n]['y'][i],
                **{k:c[k]['y'][i] for k in ['origin','G1','Gq','GM1','GMq']})
            if i<64:
                t=a['info'][i]
                for field in ('source','group','S','W','eligible','mix','F','K','wide','g','mg','zeroH','rms','real_dot','model_dot','c_from','eligible_hit','w_hit'):x[field]=t[field]
                x.update(w_min=min(t['weights']),w_max=max(t['weights']),map_net=int(x['final']==0)-int(x['origin']==0))
            csvs['candidate_cases'].append(x)
        for x in a['follow']:
            start,tag,u,lag,y,s=x;assert start+lag==r and lag in (1,4,16)
            assert (start,tag,u,lag) not in follow
            follow[start,tag,u,lag]=(y,s)
        if r%16==0:
            d=job/arm/f'{r:03d}';h=rd(d/'shadow.json');q=h['audit']
            assert len(q['origin'])==384 and all(len(v)==384 for v in q.values())
            assert q['actual']==[int(x['y']) for x in read(d/'audit.csv')]
            for k in ['G','GM','actual','NoM','Stop']:
                csvs['shadow'].append(dict(arm=arm,r=r,mode=k,candidate=h['modes'][k],**counts(q[k]),**{'delta_'+i:v for i,v in diff(q['origin'],q[k]).items()}))
            for k,z in h['matches'].items():
                entry=dict(arm=arm,r=r,mode=k,**z)
                if not z['zero']:entry.update(diff(q['A_match_'+k],q['B_match_'+k]))
                csvs['matched'].append(entry)
            for row in h['risk']:csvs['risk_check'].append(dict(arm=arm,r=r,**row))
    trajectories[arm]=runs
    for label,events in mech.items():
        for start,end in [(0,rmax)]+[(i,i+16) for i in range(0,rmax-15,16) if rmax>16]:
            v=events[start:end];record=dict(arm=arm,name=label,start=start+1,end=end,samples=sum(z[0] for z in v),signal_rows=sum(z[1] for z in v))
            for j,name in enumerate(['applicable','signal','proposal','step']):
                s=[int(e[j]>0) for e in v];first,last,empty=gap(s)
                record.update({name:sum(s),name+'_first':start+first if first else '',name+'_last':start+last if last else '',name+'_gap':empty})
            csvs['coverage'].append(record)
    for i in range(0,rmax,16):
        q=trajectory[i:i+16];c=Counter(x['pick'] for x in q)
        record=dict(arm=arm,start=i+1,end=i+len(q),**{k:c[k] for k in ['G1','Gq','GM1','GMq','origin']})
        for label in ['valid','tie_update','N','R','K','F','model_nonzero','gm_exclusive','eligible','mix','zeroK','zeroK_loss','zeroK_acc','net','inc','gain','lost','F_gain','F_gained_G','explored','explored_acquired','lambda_changed_write']:
            record[label]=sum(x[label] for x in q)
        csvs['blocks'].append(record)
    for a in runs:
        for tag,u in a['events']:
            r=a['r'];record=dict(arm=arm,start=r,tag=tag,m=u,arm_mix='mix' if u in MIX else 'center',
                gained_now=int(a['candidates']['origin']['y'][a['ids'].index(u)]!=0 and a['candidates'][a['selected']['pick']]['y'][a['ids'].index(u)]==0))
            for lag in (1,4,16):
                if r+lag>rmax:continue
                y,s=follow.pop((r,tag,u,lag))
                record['y'+str(lag)]=y;record['s'+str(lag)]=s
            csvs['follow'].append(record)
    assert not follow
    for tag in ['new','recover','wide','eligible']:
        for group in (['all','mix','center'] if tag in ('wide','eligible') else ['all']):
            a=[x for x in csvs['follow'] if x['arm']==arm and x['tag']==tag and (group=='all' or x['arm_mix']==group)]
            z=dict(arm=arm,tag=tag,group=group,total=len(a),unique=len(set(t['m'] for t in a)))
            for lag in (1,4,16):
                k='y'+str(lag);s='s'+str(lag);due=[q for q in a if k in q]
                z[k+'_n']=len(due);z[k+'_success']=sum(q[k]==0 for q in due)
                z[k+'_acc']=sum(q[k] in (1,2) for q in due);z[k+'_pending']=len(a)-len(due)
                if tag in ('wide','eligible'):z[s+'_success']=sum(q[s]>0 for q in due)
            z['all3']=sum(all(t['y'+str(j)]==0 for j in (1,4,16)) for t in due)
            csvs['persistence'].append(z)
 for a,b in zip(trajectories['A'],trajectories['B']):
    csvs['overlap'].append(dict(r=a['r'],main=len(set(a['ids'][:64])&set(b['ids'][:64])),extra=len(set(a['ids'][64:])&set(b['ids'][64:])),all=len(set(a['ids'])&set(b['ids']))))
 for name,rows in csvs.items():save(name,rows)
 print('Verified',rmax,'both arms, max KKT residual',max(x['KKT'] for x in csvs['rounds']))
 for q in csvs['blocks'][-1:]:print(q['arm'],q['start'],q['end'],q['valid'],q['net'],q['inc'])
 return csvs
MIX={int(x['map_id']) for x in read(job/'init/maps.csv') if x['source']=='mix'}
if __name__=='__main__':stats(int(sys.argv[1]) if len(sys.argv)>1 else 128)
