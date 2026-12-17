"""Final cell count and pairing checks, only committed pilot_02 results."""
from stats02 import *
def verify():
    d=json.loads((ROOT/'budget.json').read_text())
    end=d['end']
    required=set()
    for phase in ('frozen','final'):
        for c in SETS:
            for g,j,m,s in collect(c,phase).values():required.add((g,j,c,m,s))
    for g in ['B','D','Dplus']:
        for c in SETS:
            required.add((g,300000,c,'A','all'))
            if g!='Dplus' and c!='fixed':
                for k in (280000,290000):required.add((g,k,c,'A','all'))
    for g in ('T0','T1'):
        for j in range(310000,end+1,10000):required.add((g,j,'fixed','A','all'))
    roster=[]; plans=[]
    for g,j,c,m,s in sorted(required):
        z,info,path=cell((g,j,m,s),c)
        z=z.reset_index()
        target=z.is_target if s=='target' else np.ones(len(z),bool)
        weights=np.where(z.first_incident_tick>=0,z.first_incident_tick+1,z.episode_length)
        calls=0 if m=='A' else int(weights[target].sum())
        assert info['planner'].get('n',0)==calls
        action=np.load(path/'actions.npy')
        assert action.shape==(256,90,32,2) and np.isfinite(action).all() and np.max(abs(action))<=1.
        if calls:
            with np.load(path/'planning.npz') as p:
                assert np.array_equal(p['executed'],action[p['lane'],p['tick'],p['slot']])
                lim=np.zeros((256,32),int)
                mf=json.loads((ROOT.parent/'manifests'/(c+'.json')).read_text())
                scene={s['scenario_id']:i for i,s in enumerate(mf['scenes'])}
                i=z.scenario_id.map(scene).to_numpy()
                lim[i[target],z.agent_slot[target]]=weights[target]
                idx=p['lane'],p['slot'],p['tick']
                count=np.zeros((256,32,90),int)
                np.add.at(count,idx,1)
                assert np.array_equal(count,(np.arange(90)<lim[...,None]))
                assert np.array_equal(p['changed'],abs(p['executed']-p['actor']).max(1)>1e-5)
                assert np.array_equal(p['accept'],p['valid']&(p['mean_score']>p['base_score']))
        roster.append(dict(group=g,step=j,cohort=c,mode=m,scope=s,n=len(z),safe=int(z.safe.sum()),incident=int(z.incident.sum()),
            dnf=int(z.dnf.sum()),planning=calls,replaced=info['planner'].get('replacements',0),seconds=info['seconds'],
            hash=info['identity']['weight_hash'],directory=str(path.relative_to(ROOT))))
    for g in ('T0','T1'):
        t=json.loads((ROOT/g/'logs/complete.json').read_text())
        assert t['gradient_updates']==end and t['new_updates']==end-300000
    pd.DataFrame(roster).to_csv(OUT/'evaluation_index.csv',index=False)
    print(len(roster),'completed cells with eligible intervals and execution verified')
if __name__=='__main__':verify()
