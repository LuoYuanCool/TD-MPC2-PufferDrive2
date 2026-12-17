"""Small consistency checks on saved tables. No collection or optimization."""
from base import *
import json
def table(name):return pd.read_csv(OUT/(name+'.csv'),dtype={'scenario_id':str})
spec=json.loads((OUT/'settings.json').read_text())
assert not any(json.loads((OUT/'smoke.json').read_text())['differences'].values())
c=table('archive_cars'); assert len(c)==5406 and not c.duplicated(['group','scenario_id','track_id']).any()
m=table('m1_cars')
assert len(m)==3604 and set(m.group)=={'D1','B1'}
q=m.merge(c,on=['group','scenario_id','track_id'],validate='one_to_one')
assert len(q)==3604 and (q.outcome.replace({'offroad':'incident','collision':'incident'})==q.cpu).all()
grad=table('m2_gradients')
b=grad[grad.source=='proxy']
assert (b.groupby(['model','step']).batch.nunique()==32).sum()==5
assert (grad.n+grad.excluded==grad.all_n).all() and (grad.weak_a+grad.usable==grad.n).all()
p=table('m2/paths')
assert p.forward_error.max()<1e-7 and (p.loc[(p.model=='D1')&(p.step==100000),'temporal_applied']==0).all()
adam=table('m2_adam')
assert (adam.groupby(['step','contrast','scope']).batch.nunique()==32).all()
assert len(table('m2/training'))==450
d=table('split')
assert d.scenario_id.nunique()==d.map_id.nunique()==2048
for cohort in ('fixed','independent','fresh'):
    assert not set(d.scenario_id).intersection(inputs.cars('D1',300000,cohort).index.get_level_values(0))
fit=table('m3_fit')
assert len(fit)==12 and fit.groupby('task').updates.nunique().eq(1).all()
assert fit.groupby('task').parameters.nunique().eq(1).all()
x=table('m3_probes');t=x[(x.task=='accident3')&(x.subset=='all')]
y=table('m3_paired');main=y[(y.task=='accident3')&(y.subset=='all')&(y.left=='P4')]
assert len(main)==6 and main.valid_draws.min()>0
for z in main.itertuples():
    r=t.set_index('group')[z.metric]
    assert abs((r[z.left]-r[z.right])-z.difference)<1e-9
assert (main.draws==np.where(main.metric=='auprc',spec['ap_draws'],spec['draws'])).all()
print('Validated first lives, split isolation, 160 proxy batches, gradients, Adam arms, 12 probe fits, paired scores.')
