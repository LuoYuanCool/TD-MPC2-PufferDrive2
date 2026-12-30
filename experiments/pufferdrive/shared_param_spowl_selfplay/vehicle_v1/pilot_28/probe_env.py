import collect17 as s, numpy as np, torch
s.device='cpu'
e=s.environment([s.roster[0],s.roster[1]],str(s.Path(__file__).resolve().parent/'maps'))
try:
 x=e.actor_observations()[:,0]
 print(x.shape,x[0,:8],x[0,-5:])
 a=np.zeros((2,e.cap,2),'f')
 u=e.step_all_agents(a,np.ones(2,bool))
 for k,v in u.items():print(k,{l:(str(o.shape),o[0,0]) for l,o in v.items()} if isinstance(v,dict) else (getattr(v,'shape',None),str(v.flatten()[:2]) if isinstance(v,np.ndarray) else type(v)))
finally:e.close()
