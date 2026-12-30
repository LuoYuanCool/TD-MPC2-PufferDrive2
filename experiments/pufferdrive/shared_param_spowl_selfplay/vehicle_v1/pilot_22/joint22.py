from gate22 import *
def early():
 verify()
 assert all(v['pass'] for v in J('evidence/singles.json').values())
 require(not Path('stage1_gate.json').exists(),'earlier veto')
 c,u,e=audit('UE',120000)
 s=single('UE',120000,c,e)
 tests={'UE_U':s['U'],'UE_E':s['E'],'harm_clear':not s['harm_review']}
 totals={}
 for mode,floor,req,cr,tm in [('raw',571,2506,560,68),('param',633,2644,450,40)]:
  for a in ('UE','F','U','E'):
   xx=[np.array([int(r['y']) for r in stats(a,mode,k)]) for k in (110000,120000)]
   totals[a+mode]=[int((x==0).sum()) for x in xx]
   if a=='UE':
    tests[mode+'_floor']=min(totals[a+mode])>=floor
    tests[mode+'_remaining']=sum(totals[a+mode])+2*768>=req and int(np.isin(xx,[1,2]).sum())<=cr and int((np.array(xx)==3).sum())<=tm
    if mode=='raw':
     old=np.array([[int(r['y']) for r in sorted(read(f'dev/D20/{k}.csv'),key=lambda r:int(r['map_id']))] for k in (80000,90000,100000)])
     stable=(old==0).all(0)
     never=np.ones(768,bool)
     for k in range(10000,100001,10000):
      never&=np.array([int(r['y']) for r in sorted(read(f'dev/D20/{k}.csv'),key=lambda r:int(r['map_id']))])!=0
     weak=~(stable|((old[1]==0)&(old[2]!=0)))
     assert stable.sum()==518 and weak.sum()==210 and never.sum()==33
     tests['old_acc_possible']=int((stable&np.isin(xx,[1,2]).any(0)).sum())<=65
     tests['weak_possible']=int((weak&(xx[1]==0)).sum())>=56
  totals['interaction_'+mode]=(np.array(totals['UE'+mode])-totals['U'+mode]-totals['E'+mode]+totals['F'+mode]).tolist()
 decision=all(tests.values())
 save('evidence/early.json',dict(tests=tests,panel=s,counts=totals,continue_only=decision))
 if not decision:
  paths=['preregistration.json','evidence/early.json','evidence/singles.json']+list(Path('scores/dev').rglob('*.csv'))+[f'{a}/data/events.jsonl' for a in ('U','F','E','UE')]
  save('stage1_gate.json',dict(status='FAIL' if not s['harm_review'] else 'INSUFFICIENT',first='4.4 / 7.7 UE at 120000',tests=tests,actual=totals,panel=s,singles=J('evidence/singles.json'),thresholds=J('preregistration.json'),confirm='sealed',formal=False,authorizes_training=False,input_hashes={str(f):H(f) for f in paths}))
  sys.exit(45)
if __name__=='__main__':
 if sys.argv[1]=='early':early()
 else:
  verify()
  assert not Path('stage1_gate.json').exists()
  assert J('evidence/singles.json')=={a:single(a,120000,*[z for n,z in enumerate(audit(a,120000)) if n!=1]) for a in ('U','E')}
  assert all(v['pass'] for v in J('evidence/singles.json').values())
  if sys.argv[1]=='140000':assert J('evidence/early.json')['continue_only']
  else:assert sys.argv[1]=='120000'
