from base25 import *
import platform
p=Path('preregistration.json')
assert not p.exists()
orig=[x.split()[0] for x in Path('evidence/original.sha').read_text().splitlines()]
for i,f in enumerate(['history/archive99.pt','history/100000.pt','split.json','rosters/legal.json','rosters/split.csv']):assert sha(f)==orig[i+1]
legal=rd('rosters/legal.json');ok=set(legal['train'])
assert len(ok)==5476 and all(not ok.intersection(legal[key]) for key in ['old','diagnosis','wire','search','probe'])
assert sha('policy_rule.py')=='b5cb2e266bf9b964a33481d13fef2717982d2d9066da4f342a779aa8056d848b'
assert sha('Pilot25_全局步表.csv')=='01198f5aaf0542afd6f4639f1d634db41c267edafadc6c325fc4ea25e8fb2a08'
g=dict(dev=[607,132],diagnostic=[385,101],confirmed=True)
assert stop({'110000':g,'120000':g}) and not stop({'110000':g}) and not stop({'110000':g,'120000':dict(g,dev=[608,132])})
write(p,dict(runs=['P25A-20261225-s1','P25B-20261225-s1'],parent=str(PARENT),input_sha=orig,seed=1,master=SEED,eval=20261119,start=100001,end=140000,slots=2500,guards_B=40000,shadow=256,original_actor=True,inherit='D,H3,PID,CE,pairs,F sparse,old entropy',disabled=['U','E','single-rescue','plan24'],source='legal 5476 only',data=dict(budget=[696,144],split=[40,56,48],batch=[8,8],max_per_quarter=1,anchors=[8,4,4],bystanders=8,follow=[1,5,10],priority='D top4 and T equal ranks',conditional=.25),A=['BCE2','SmoothL1(0.05)',.1/2**.5],B=dict(eps=.05,limits=[.003,.02,.01,.15],alpha=[1,.5,.25,0],calibration=[1,1.5,2],trigger='zero fraction >.2 or majority blocked on valid violation, only on wire',grid=['N','K','J','0.9J+0.1M','0.1M'],step=[1,.25],margin=.001,tail=.05),stop=dict(both=[110000,120000],recheck=g),dev=[102,105,110,120,130,140],diag=[110,120,130,140],extra=[115,125,135],confirm=[130,140],metrics='paired per map success and accidents, gain loss stable recovery, conversion, 10000 percentile bootstrap',alarm='all missed steps fatal; absent supply, rejected, 64-step gaps investigate',restart='latest valid whole boundary, no repeat',python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda))
ck=get(PARENT);h=get('history/archive99.pt');st=ck['extra20']
assert ck['gradient_updates']==100000==st['k'] and ck['replay']['total_rows']==499540 and st['count']['ranking']==1600 and st['last']==99961
assert ck['offsets']==rd('evidence/parent.json')['offsets']
w=policy_state(ck['model']);assert digest(w)==rd('evidence/point.json')['sha']
save('evidence/parent_policy.pt',w)
idx=rows('history/index.csv')
assert sha('history/index.csv')==rd('evidence/index.json')['manifest']
assert len(idx)==3979 and sum(int(r['n']) for r in idx)==179768
assert sum('tape' in r for r in h['hist'].values())==4750 and sum(len(r.get('tape',[])) for r in h['hist'].values())==219573
assert sum(r['layer']=='regressed' for r in idx)==133
mem=[v for m,v in h['mem'].items() if m in ok];assert (len(mem),sum(len(v['x']) for v in mem))==(696,3430)
for k in sorted({int(r['k']) for r in idx}):
 a=get(f'history/{k}.pt')
 b=get(f'../pilot_20/bulk/D/pairs/{k}.success.pt')
 assert set(a)=={int(r['map_id']) for r in idx if int(r['k'])==k} and set(a)<=ok
 for m,r in a.items():
    verifytraj(r)
    assert r['version']==k and np.array_equal(r['a'],h['hist'][m]['tape']) and np.array_equal(r['x'],b[m]['x']) and np.array_equal(r['a'],b[m]['a'])
write('evidence/index_verified.json',dict(policy=digest(w),count=len(idx),files=sha('evidence/files.sha')))
print('VERIFIED',len(idx),digest(w))
