import os,time,fcntl,sys
from prepare24 import *
from plan24 import RUN
def lock(name):
 l=open('logs/'+name+'.lock','a')
 fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return l
def sealed(f,obj):
 if Path(f).is_file():
    assert rd(f)==obj, 'version conflict '+str(f)
 else:write(f,obj)
def freeze(stage,paths):
 sealed('evidence/'+stage+'_lock.json',dict(run_id=RUN,recipe=sha('preregistration.json'),files={str(f):sha(f) for f in paths}))
def bad(v):
 return all(v[t][0]<=s-need and v[t][1]>=a+inc for t,s,a,need,inc in [('dev',v['Fdev'][0],v['Fdev'][1],39,24),('diagnostic',v['Fdiagnostic'][0],v['Fdiagnostic'][1],26,16)])
def stop(records):
 return all(k in records and bad(records[k]) and records[k].get('confirmed') for k in ('110000','120000'))
def can_start(busy,k,integrity,terminal):
 return not busy and integrity and not terminal and 100000<=k<140000 and k%16==0
def tests():
 v=dict(dev=[573,142],diagnostic=[378,93],Fdev=[612,118],Fdiagnostic=[404,77],confirmed=True)
 d={'110000':v,'120000':v}
 assert stop(d)
 for key,x in [('dev',[574,142]),('dev',[573,141]),('diagnostic',[379,93]),('diagnostic',[378,92]),('confirmed',False),('dev',[613,117])]:
    assert not stop(dict(d,**{'120000':{**v,key:x}}))
 assert not stop({'110000':v}) and not stop({'110000':{**v,'ci':[-1,1]},'120000':{**v,'dev':[646,108]}})
 assert can_start(False,100000,True,False)
 assert not any(can_start(*args) for args in [(True,100000,True,False),(False,100016,False,False),(False,140000,True,False),(False,101000,True,False),(False,120000,True,True)])
 sealed('evidence/control.json',dict(single=False,ci=False,weak_gain=False,confirmed_double=True,busy=False,corrupt=False,threshold_edges=True))
def register():
 tests();assert sha('pilot24_readout.py')=='90f8a26783ecfa9385d2bc5ebfe22df46ec309efb972130caace56baa38670ee'
 assert sha('rosters/probe.csv')=='fca380ef51ee973b80f4369c8be103ce5f1961d05d7463ca22dfb301c4912270'
 cfg=dict(run_id=RUN,parent=100000,arm='P24C',mode='D',U=False,E=False,RNG=dict(parent=1,master=20261224,plan=20261225,probe=20261226,refresh=20261227,search=20261228,probe_eval=20261229,bootstrap=20261224,env=20261119),
   P0=dict(arms=['A','B','C'],updates=512,maps=8,frames=8,lr=.0003,clip_axis=20/np.sqrt(2),future=[0,0,.25],eval=[256,512],diagnostic_only=True,training_handover='fixed subset of legal regressed histories, same trajectories for each arm'),
   data=dict(budget=696,new=144,explore_per_cycle=64,release=48,follow=32,search_max=1300,attempts=8,new_test=64,selection='one clean terminal trajectory per map, rank by 90% mix then actual help then index. no outcomes from eval',schedule='4/8 windows around handover interval, others rotate progression, equal map weights. current path overrides prior if successful, keep repeat separately',future=[1]*3+[.5]*3+[.25]*6),
   P1=dict(start=100001,end=140000,slots=2500,period=16,per_cycle=[62,63],threshold=56,alert_gap=64,clip_axis=.1/np.sqrt(2),retain=.05,future=.25,probe_effect='parameter > max(1e-9, 5*recomputed noise), action > 1e-6',ck=[100016,101008,102000,105008,110000,120000,130000,140000],obs=[101000,102000,105000,110000,120000,130000,140000],average=[[110000,120000,130000],[120000,130000,140000]],confirm=[130000,140000],fixed_avg=[80000,90000,100000]),
   stop=dict(require_both=[110000,120000],minimum_loss_accident_dev=[39,24],minimum_loss_accident_diagnostic=[26,16],reevaluate=True,default=140000,score_gate=False),
   original=Path('evidence/original_parent.sha').read_text(),files={f:sha(f) for f in ['control24.py','prepare24.py','plan24.py','pilot24_readout.py','rosters/probe.json','rosters/probe.csv','rosters/legal.json','rosters/split.csv','split.json','evidence/orig.sha','fast/parent.pt']})
 sealed('preregistration.json',cfg)
if __name__=='__main__':register()
