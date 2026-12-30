"""Count documented past RL overlap, never use any test outcome as an input."""
from panel21 import *
def sources():
 splits=get(R/'split.json')
 tr=read(R.parent/'manifests/train.csv')
 ids={int(x['map_id']):key(x) for x in tr if x['is_sdc']=='True' and x['starts_inside_goal_radius']=='False'}
 assert len(ids)==8721 and len(set(v[1] for v in ids.values()))==8721
 ext=read(R/'eval/rosters/replication.csv')
 assert len(ext)==3072 and not {k[1] for k in ids.values()}&{r['scenario_id'] for r in ext}
 sets={k:{ids[m] for m in v} for k,v in splits.items()}
 assert sum(map(len,sets.values()))==len(set.union(*sets.values()))==8721
 seen=[];history={}
 for name in ['common','D20','A','D']:
    src=base('D20' if name=='common' else name)/'pilot_01'/('common' if name=='common' else 'D')/'logs/episodes.jsonl'
    rolls=[r for r in lines(src) if r['world_steps']<=150000]
    maps={int(r['map_id']) for r in rolls}
    pairs={(r['map_id'],int(r['track_id'])) for r in rolls}
    for cohort in ['dev','diagnostic','confirm']:
        m=splits[cohort]
        seen.append(dict(interval=name,roster=cohort,n=len(m),map_overlap=len(maps.intersection(m)),target_overlap=sum((i,ids[i][2]) in pairs for i in m),completed_lives=len(rolls)))
    if name=='common':continue
    pool=R.parent/'pilot_20/bulk/D' if name=='D20' else R/'bulk'/name
    since=set();n=0;prior=set(get(out/'past.json')['past_success']);unique=set();labels=set()
    for k in range(100000,140000,1000):
        p=pool/f'pairs/{k}.json'
        trace=get(p.with_suffix('.trace.json'))
        for r in trace:
            assert ids[r['m']] in sets['uniform']
            n+=1
        for r in get(p)['pairs']:
            assert (r['m'],r['scenario'],r['track']) in sets['uniform']
            if r['side']=='rescue':
                unique.add(r['m']);labels.add(r['id'])
        since|={r['m'] for r in trace if r['how']=='auto' and r['y']==0}
    history[name]=dict(runs=n,rescue_pairs=len(labels),unique_rescue=len(unique),unique_old=len(unique&prior),new_to_memory=len(unique-prior),passed_without_assist=len(since))
 write(out/'overlap.csv',seen)
 dump('exposure.json',history)
 print('OVERLAP',seen,history)
def transitions():
 past=np.stack([ys('D20',k) for k in range(10000,100001,10000)],1)
 result=[];geo=[]
 roster=read(R/'eval/rosters/dev.csv')
 dist=np.array([float(x['initial_distance']) for x in roster])
 bear=np.array([float(x['bearing_deg']) for x in roster])
 for a in arms:
    known=(past==0).any(1);prev=past[:,-1];unstable=np.zeros(len(prev),bool)
    for node in range(110000,140001,10000):
        y=ys(a,node);win=y==0;miss=~win&(prev==0)
        result.append(dict(a=a,k=node,first=(win&~known).sum(),recovered=(win&known&(prev!=0)).sum(),lost=miss.sum(),loss_acc=(miss&acc(y)).sum(),loss_time=(miss&(y==3)).sum(),never=(~known&~win).sum(),ever_lost=(unstable|miss).sum()))
        prev=y;known|=win;unstable|=miss
        for tag,ix in [('long',dist>=30),('short_low',(dist<30)&(abs(bear)<25)),('short_high',(dist<30)&(abs(bear)>=25))]:
            geo.append(dict(a=a,k=node,subgroup=tag,**vals(y[ix])))
 write(out/'turnover.csv',result)
 write(out/'geometry.csv',geo)
if __name__=='__main__':sources();transitions()
