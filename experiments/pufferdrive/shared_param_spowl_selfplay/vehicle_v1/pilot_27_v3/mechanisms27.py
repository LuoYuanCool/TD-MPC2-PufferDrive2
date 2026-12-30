"""Offline diagnostic. Candidate ablations are within a common parent and round."""
from metrics27 import *
def nz(v):return np.linalg.norm(v)>0
def study(n):
 outtab=defaultdict(list)
 cases=read(out/'candidate_cases.csv');follow=read(out/'follow.csv');effects=read(out/'mechanism_round.csv')
 for k in 'AB':
    group=[t for t in cases if t['arm']==k];ft=[t for t in follow if t['arm']==k];rounds=[rd(job/k/f'{r:03}/round.json') for r in range(1,n+1)]
    raw=defaultdict(list);counts0=defaultdict(Counter)
    census={int(z['map_id']):int(z['y']) for z in read(job/'init/census.csv')}
    assert len(group)==n*128
    for x in group:
        x.update(r=int(x['r']),m=int(x['m']),final=int(x['final']),origin=int(x['origin']))
        raw[x['m']].append(x)
        t=counts0[x['m']];t['visits']+=1;t['origin_failed']+=int(x['origin']!=0)
        t['final_failed']+=int(x['final']!=0);t['main']+=int(x['subset']=='main');t['fresh']+=int(x['source']=='fresh')
        for name in ['Gq','G1','GMq','GM1']:
            t['lost_'+name]+=int(x['origin']==0 and int(x[name])!=0)
            t['gain_'+name]+=int(x['origin']!=0 and int(x[name])==0)
        t['forced_loss_all']+=int(x['origin']==0 and all(int(x[v])!=0 for v in ['Gq','G1','GMq','GM1']))
    for m,v in counts0.items():outtab['exposure'].append(dict(arm=k,m=m,census=census[m],**v))
    for tag,pred in [('main',lambda x:x['subset']=='main'),('extra',lambda x:x['subset']=='extra'),('uniform32',lambda x:x['source']=='uniform'),
            ('K',lambda x:x['K']=='True'),('K_zero',lambda x:x['K']=='True' and x['zeroH']=='True'),
            ('K_signal',lambda x:x['K']=='True' and x['zeroH']=='False'),('N',lambda x:x['group']=='N'),('R',lambda x:x['group']=='R'),
            ('F',lambda x:x['F']=='True'),('solution',lambda x:x['F']=='False' and x['K']=='False'),
            ('S_hit',lambda x:x['K']=='False' and int(x['S'] or 0)>0),('W_alone',lambda x:x['wide']=='True'),
            ('revisit',lambda x:x['eligible']=='True')]:
        z=[x for x in group if pred(x)]
        if not z:continue
        a=[x['origin'] for x in z]
        for name in ['final','Gq','G1','GMq','GM1','G_only','GM_only']:
            b=[int(x[rounds[x['r']-1]['selected'][name]]) if name.endswith('_only') else int(x[name]) for x in z]
            outtab['subgroups'].append(dict(arm=k,group=tag,candidate=name,N=len(a),unique=len({x['m'] for x in z}),base=a.count(0),now=b.count(0),unique_gains=len({x['m'] for x,y in zip(z,b) if x['origin']!=0 and not y}),
                unique_losses=len({x['m'] for x,y in zip(z,b) if not x['origin'] and y}),**diff(a,b)))
    for tag in ('eligible','wide'):
        unique=[t for t in ft if t['tag']==tag]
        assert len(unique)==len({q['m'] for q in unique})
        for t in unique:
            m=int(t['m']);start=int(t['start']);a=[x for x in raw[m] if x['r']>=start]
            hit=[x for x in a if x['eligible']=='True']
            first=hit[0] if hit else None
            if first is not None:
                rr=first['r'];e=next(t for t in ft if int(t['m'])==m and t['tag']=='eligible' and int(t['start'])==rr)
                S=[rr+lag for lag in (1,4,16) if int(e.get('s'+str(lag)) or 0)>0]
                OK=[rr+lag for lag in (1,4,16) if e['y'+str(lag)]=='0']
            else:S=[];OK=[];e=None
            arrivals=[x['r'] for x in a if x['final']==0]
            y16=t['y16']
            outtab['funnel_cases'].append(dict(arm=k,tag=tag,m=m,start=start,stratum=t['arm_mix'],revisited=int(bool(hit)),r_eligible=first['r'] if hit else '',
                hit_last4=int(bool(hit) and int(first['eligible_hit'])>0),has_s=int(bool(S)),S_first=min(S,default=''),a_follow=int(bool(OK)),
                s_then_a=int(bool(S and OK and min(S)<=max(OK))),then16=int(bool(S and e['y16']=='0')),
                autonomous_at16=int(y16=='0'),due16=int(bool(y16)),accepted_any=int(bool(arrivals)),accepted_first=min(arrivals,default=''),
                immediate=int(t['gained_now']),visits=len(hit),first_w=float(first['w_hit']) if first else '',
                real_signal=int(bool(hit) and float(first['g'])!=0)))
        for s in ['mix','center','all']:
            a=[t for t in outtab['funnel_cases'] if t['tag']==tag and t['arm']==k and (s=='all' or t['stratum']==s)]
            if a:outtab['funnel'].append(dict(arm=k,tag=tag,stratum=s,unique=len(a),**{f:sum(t[f] for t in a) for f in ['revisited','hit_last4','has_s','a_follow','s_then_a','then16','due16','autonomous_at16','accepted_any','immediate','visits','real_signal']}))
    for tag in ['new','recover','all']:
        for stream in ['direct','observed','both']:
            a=[x for x in ft if x['tag'] in ('new','recover') and (tag=='all' or x['tag']==tag) and (stream=='both' or int(x['gained_now'])==(stream=='direct'))]
            z=dict(arm=k,tag=tag,kind=stream,n=len(a),unique=len({x['m'] for x in a}))
            for i in (1,4,16):
                y=[x['y'+str(i)] for x in a if x.get('y'+str(i))]
                z.update({f'due{i}':len(y),f'passed{i}':y.count('0'),f'pending{i}':len(a)-len(y),f'accident{i}':y.count('1')+y.count('2')})
            z.update(stable3=sum(all(x.get('y'+str(j))=='0' for j in (1,4,16)) for x in a))
            outtab['follow_direct'].append(z)
    for g in rounds:
        b=g['basis'];c=g['candidates'];s=g['selected'];F=np.array(b['F']);K=np.array(b['K']);r=g['r']
        win=s['pick'];best_g=s['G_only'];best_m=s['GM_only']
        f=np.r_[F,np.zeros(64,bool)]
        assert np.array_equal([x['m'] for x in g['info']],g['ids'][:64])
        for name,orig,nxt in [('M_minus_G',best_g,best_m),('chosen_minus_G',best_g,win),('chosen_minus_GM',best_m,win),('chosen', 'origin',win)]:
            a=c[orig]['y'];y=c[nxt]['y'];d=diff(a,y,f)
            outtab['model_contribution'].append(dict(arm=k,r=r,comp=name,left=orig,right=nxt,**d))
        for h in ('G','GM'):
            a=np.array(b['pred'][h]['z']);bare=np.array(b['no_lambda'][h]['z']);dp=a@bare
            scale=dp/max(bare@bare,1.e-24);res=np.linalg.norm(a-scale*bare)/max(np.linalg.norm(a),1.e-12)
            outtab['cost'].append(dict(arm=k,r=r,mode=h,selected=win.startswith(h) and (h=='GM' or not win.startswith('GM')),harm=b['no_lambda'][h]['harm'],
                norm_lambda=np.linalg.norm(a),norm_bare=np.linalg.norm(bare),relative_orthogonal=res,projection=scale,
                shrink_only=0<=scale<1-1e-8 and res<=1e-6,**b['comparisons'][h+'_cost']))
        G=g['basis']['G'];M=g['basis']['model'];world=g['world']
        outtab['projection'].append(dict(arm=k,r=r,angle=b['model_real_angle'],G_half=G['halves_deg'],M_half=M['halves_deg'],G_without=G['without_top_deg'],M_without=M['without_top_deg'],
          raw=b['raw_norm'],preconditioned=b['adjusted'],hrms=b['H_rms'],mrms=b['pre_rms'],rankG=b['rankG'],rankGM=b['rankGM'],zeroF=sum(bool(x['F']) and not x['mg'] for x in g['info']),
          model_effect=b['comparisons']['gamma']['rms'],same_step=b['comparisons']['G_GM']['rms'],mu=world.get('grad_mu'),action=world.get('grad_action'),axis=world.get('per_axis'),stop_norm=world.get('stop_norm'),stop_angle=world.get('full_stop_angle'),future=world.get('future_mae'),sat=world.get('sat'),keepRMS=b.get('no_penalty',{}).get('rms'),G_rms=b.get('same_step_G',{}).get('rms')))
        for t in g['info']:
            if t['F'] and not t['mg']:outtab['zero_model'].append(dict(arm=k,r=r,m=t['m'],idx=g['ids'].index(t['m'])))
        for tag,v in b['effects'].items():
            l=np.array(v['H']);pr=l@np.array(b['pred']['GM' if win.startswith('GM') else 'G']['z'])
            if win=='origin':pr*=0.
            elif win.endswith('q'):pr*=.25
            outtab['effects'].append(dict(arm=k,r=r,mechanism=tag,rows=v['rows'],G=v['G'],GM=v['GM'],positive=(pr>0).sum(),negative=(pr<0).sum(),signed=pr.sum()))
        outtab['shortfall'].append(dict(arm=k,r=r,**g['short']))
        if win=='origin':
            lost=[m for m,y1,y2 in zip(g['ids'],c['origin']['y'],c['Gq']['y']) if y1==0 and y2]
            outtab['refusal'].append(dict(arm=k,r=r,streak=g['zeros'],max_saturation=g['saturation'][0],real=G['nonzero'],model=M['nonzero'],rank=b['rankGM'],unique=len({c[i]['hash'] for i in ['origin','Gq','G1','GMq','GM1']}),
                lost_on_Gq=lost,**{i:c[i]['reason'] for i in ('Gq','G1','GMq','GM1')}))
    for tag in ['M_minus_G','chosen_minus_G','chosen_minus_GM','chosen']:
        rows=[d for d in outtab['model_contribution'] if d['comp']==tag and d['arm']==k]
        outtab['contribution_summary'].append(dict(arm=k,comparison=tag,**{s:sum(x[s] for x in rows) for s in ['gain','lost','net','inc','timeout','old_inc','F_gain','F_timeout_inc','new_inc','cleared']}))
    for name in ('Gq','G1','GMq','GM1'):
        z=Counter(x['candidates'][name]['reason'] for x in rounds)
        outtab['rejection'].append(dict(arm=k,candidate=name,selected=sum(x['selected']['pick']==name for x in rounds),duplicate=sum(x['candidates'][name]['shared']!=name for x in rounds),**dict(z)))
    # Validation and rollout are distinct. A no-op must have no action difference.
    for g in rounds:
        c=g['candidates'];n0=g['selected']['pick'];same=c[n0]['y']==c['origin']['y'];st=c[n0]['T']==c['origin']['T']
        if n0=='origin':assert same and st and c[n0]['rms']==0
        keep=g['basis'].get('no_penalty',{})
        outtab['impact'].append(dict(arm=k,r=g['r'],pick=n0,writes=n0!='origin',actions=c[n0]['rms']>0,terminal_change=not same,duration_change=not st,
             success_change=any((y==0)!=(b==0) for y,b in zip(c[n0]['y'],c['origin']['y'])),control_rms=c[n0]['rms'],keep_rms=keep.get('rms',0),
             model_rms=g['basis'].get('same_step_G',{}).get('rms',0) if n0.startswith('GM') else 0))
    for name in sorted(set(t['name'] for t in effects if t['arm']==k)):
        z=[t for t in effects if t['arm']==k and t['name']==name]
        record=dict(arm=k,name=name,**dict(Counter(t['reason'] for t in z)))
        filtered=[x for t,x in zip(z,[x for x in outtab['impact'] if x['arm']==k],strict=True) if t['affects_step']=='True']
        record.update({f:sum(x[f] for x in filtered) for f in ['writes','actions','terminal_change','duration_change','success_change']})
        outtab['effects_observed'].append(record)
 for name,z in outtab.items():save(name,z)
if __name__=='__main__':study(int(sys.argv[1]) if len(sys.argv)>1 else 128)
