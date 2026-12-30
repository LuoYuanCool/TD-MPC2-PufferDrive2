from setup28 import *
import inspect
e,a,r=setup()
print(inspect.getsource(type(a.model._dynamics.physical[-1])))
print(inspect.getsource(r._prepare_batch))
p=a.model._encoder['state'].physical
print(type(p),inspect.getsource(type(p).forward),inspect.getsource(type(p).__init__))
print('opt',[(g['lr'],len(g['params'])) for g in a.optim.param_groups],a.device,'bp',B_P)
print('buffer',r.capacity)
print('obs',e.actor_observations().shape)
print('collector',inspect.getsource(Collector.observe_and_commit)[:2550])
print(inspect.getsource(r.pop_outcome)[:730])
e.close()
