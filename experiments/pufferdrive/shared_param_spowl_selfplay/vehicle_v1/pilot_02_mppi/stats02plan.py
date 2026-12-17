"""Per-vehicle aggregation of actually executed replanning decisions, no new rollouts."""
from stats02 import *
def report():
    out=[]
    for data in sorted((ROOT/'eval').glob('*/*/*/*/planning.npz')):
        path=data.parent
        if '.tmp-' in path.name:continue
        g,u,c,m=path.parts[-4:]
        manifest=json.loads((ROOT.parent/'manifests'/(c+'.json')).read_text())
        df=pd.read_csv(path/'vehicles.csv',dtype={'scenario_id':str})
        ref=pd.read_csv(path.parent/'A_all/vehicles.csv',dtype={'scenario_id':str})
        assert df[KEY].equals(ref[KEY])
        with np.load(data) as p:
            key=np.array([a['scenario_id'] for a in manifest['scenes']])[p['lane']]
            assert (p['actor'].shape==p['executed'].shape)
            s=pd.DataFrame(dict(scenario_id=key,agent_slot=p['slot'],action_t=p['tick'],improvement=p['s_score']-p['base_s_score'],
                            dP=p['jp']-p['base_jp'],dR=p['r_score']-p['base_r_score'],changed=p['changed'],
                            steer=abs(p['actor'][:,1]-p['executed'][:,1]),accel=abs(p['actor'][:,0]-p['executed'][:,0]),
                            risk_increased=(p['jp']>p['base_jp'])&(p['s_score']>p['base_s_score']),
                            pooled_different=p['pool_diff'],score_gap=p['gap']))
        tags=['scenario_id','agent_slot']
        df['source_state']=np.argmax(ref[['safe_success','incident','dnf']].to_numpy(int),axis=1)
        df['end_state']=np.argmax(df[['safe_success','incident','dnf']].to_numpy(int),axis=1)
        df['long']=df.start_goal_distance>=100
        v=s.merge(df[tags+['track_id','source_state','end_state','first_event','first_incident_tick','long']],on=tags,validate='many_to_one')
        assert len(v)==len(s)
        for band,q in [('all',v),('long',v[v.long]),('before_exit',v[(v.first_event==2)&(v.first_incident_tick-v.action_t).between(0,5)])]:
            for (a,b),z in q.groupby(['source_state','end_state']):
                k=['improvement','dP','dR','changed','steer','accel','risk_increased','pooled_different','score_gap']
                h=z.groupby(KEY)[k].mean()
                out.append(dict(group=g,step=u,cohort=c,mode=m,band=band,source=O[a],destination=O[b],
                                cars=len(h),decisions=len(z),**h.mean().to_dict()))
    return pd.DataFrame(out)
if __name__=='__main__':
    report().to_csv(OUT/'plan_by_outcome.csv',index=False)
