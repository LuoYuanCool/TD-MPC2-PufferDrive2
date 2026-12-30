"""Positive allowlist. Never launch from a self-test, arithmetic screen or incomplete gate."""
from pathlib import Path
import json,time,hashlib,sys,os,copy
os.chdir(Path(__file__).resolve().parent)
id23='p23_20261224_100k_01'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def freeze(f,data):
    if Path(f).exists():assert read(f)==data;return
    with open(f,'x') as out:json.dump(data,out,indent=2)
def verify():
    p=read('preregistration.json')
    assert p['id']==id23 and all(sha(f)==h for f,h in p['files'].items())
    assert sha('preregistration.json')==Path('evidence/protocol.sha').read_text().strip()
    return p
def authorize(d,stage,h):
    try:
        ok=d['run_id']==id23 and d['version']==h and d['stage']==stage and d['decision']=='PASS' and d['complete'] and not d['duplicate']
        if stage=='P0':return ok and all(d[k]=='PASS' for k in 'ABCD')
        if stage!='120k':return False
        return ok and d['mode']=='raw' and d['sum']>=1293 and d['confirm'] and d['independent'] and d['diagnostic'] and d['ci_min']>0 and d['safe'] and d['checks'] and d['step']==120000 and d['arm']=='R'
    except KeyError:return False
def valid(e):
    # Necessary mechanism invariants on verified counters and provenance, never a training permit.
    return e['rank']>=240 and e['unique']>=10 and e['coverage']<e['L'] and e['auto'] and not e['future_value'] and not e['demo_ce'] and not e['shadow_commit'] and not e['reserved'] and e['actual'] and e['arm']=='R' and e['mode']=='D' and not e['U'] and not e['E'] and not e['repeat'] and e['cycles']==20
def selftest():
    p=dict(run_id=id23,version='test',stage='120k',decision='PASS',complete=True,duplicate=False,mode='raw',sum=1293,confirm=True,independent=True,diagnostic=True,ci_min=.0001,safe=True,checks=True,step=120000,arm='R')
    e=dict(rank=240,unique=10,coverage=1,L=3,auto=True,future_value=False,demo_ce=False,shadow_commit=False,reserved=False,actual=True,arm='R',mode='D',U=False,E=False,repeat=False,cycles=20)
    assert valid(e) and authorize(p,'120k','test')
    r={'missing':not authorize({},'120k','test')}
    for k,v in [('sum',1242),('sum',1292),('confirm',False),('independent',False),('mode','param'),('version','bad'),('duplicate',True),('complete',False),('run_id','old'),('ci_min',0),('stage','P0')]:
        r[k+str(v)]=not authorize({**p,k:v},'120k','test')
    for k,v in dict(rank=32,unique=1,coverage=3,auto=False,future_value=True,demo_ce=True,shadow_commit=True,reserved=True,actual=False,arm='F',mode='B',U=True,E=True,repeat=True,cycles=19).items():
        r[k]=not valid({**e,k:v})
    for k in 'ABCD':
        q=dict(p,stage='P0',A='PASS',B='PASS',C='PASS',D='PASS');q[k]='INSUFFICIENT'
        r['no_'+k]=not authorize(q,'P0','test')
    assert all(r.values())
    freeze('evidence/negative.json',dict(rejected=r,scope='controller predicates only',permit=False))
def register():
    selftest()
    if Path('preregistration.json').exists():verify();return
    cal=read('evidence/calibration.json')
    files=['native23.py','a23.py','lock23.py','pre23.py','worker22.py','collect17.py','cohorts17.py','proof.py','pilot22.py','extra20.py','P0/pilot_01/train.py','run.sh','cmd.sh','tables/pool.csv','rosters/p0.json','rosters/split.csv','excluded.txt','split.json','evidence/point.json','evidence/negative.json','evidence/parent.sha','evidence/upstream.sha','evidence/history23.json','evidence/screen_history.json','evidence/calibration.json','bulk/point.pt']
    p=dict(id=id23,clock=time.time(),files={x:sha(x) for x in files},policy=read('evidence/point.json')['sha'],
      streams=dict(pool=20261224,F_search=20261225,search='fixed',eval=20261226,assignment=20261227,bootstrap=20261224,native=20261119),
      R=dict(arm='R',group='D',MODE='D',U=False,E=False,allowed_if='all A B C D PASS, then same 100k, 100001 CE rank R, 101000 audit 101008 checkpoint, 110000/120000; 140000 only after all gates',rank_min=12,rank_gap=128,rank_window=120,rank_directions=20,actor_cap=.10,keep_cap=.05,actor_slots=16,actor_map_limit=4,per_map=4,split='first stratum 3:1 fixed map',total=696,new=144,F=600,screen=[1293,216,28,612,646,458,42,76],bootstrap=10000),
      A=dict(block=64,blocks=16,target=64,long_aim=32,min_long=24,min_over12=8,short_required=True,uniform='stratified training, old reopen up to 32 prioritizing regressed, then 24 original uniform near+wide, remainder trial. original offer order within blocks. no outcome reselection',history='99k only, historical old set regressed/switch/stable/recent + never and unseen. recent first>=90k',S='4 slots per block first 2 non-old then fill original order. descriptive only'),
      B=dict(primary='min(3,L-1)',secondary=[1,3,6],unreached='failure, autonomous',C='frozen suffix scales 0.90,0.75,1.10,0.5 then prefix 1,3 then delay and advance 1 holding edge',R='clip pi(obs)+residual. paired signs longitudinal 1, steering 3, joint 6, joint towards old at q for remaining. truncate to remaining, .18 each. reset at q, dedup actual paths',N=8,priority='primary before secondary. L>6 first. secondary fixed order, stop at 10500 total, reserve 1500 for D. cache identical jobs, charge each actual sim.'),
      C=dict(selection='clean then mix90, failures do not become labels. rank by mix success, incident, actual changes, deviation, index. first true difference must reproduce autonomous prefix, verify via recorded tape',test=['long','steer','delay','tracking'],amp=cal['amp'],at=cal['timing'],sign='map-seeded independent signs. single biased frame floor(timing*N), shift delay 1 no extension, one real signed calibration deviation at same time',strict='safe, less coverage than L and fewer actual changes than clean A1. also paired sensitivity vs perturbed A1',penalty='failure L+1 else actual changes',rule='long strict > B1 and C, accidents <= both and A1. actual penalty < A1. positive paired less assistance. clean and >=2/4 held out >=5 long incl >=2 over12. all multi positive net vs B1 and C. no budget-only gains',budget='per map lower actual C/R candidate+mix frames with complete prefix; online R slots at min(144,696-base), report base526/534/600. max 4 per block, no S.'),
      D=dict(controls=['off','A0','A1','R'],beta=.05,base='same restored F 100001 pre-Actor Adam with post-WM encoding, clipped base then limited rescue then original keep',diag='first vs all identical, one per new label. primary only. S review separately. off vs fixed factor and recomputed factor, common inputs and same two disjoint calibration background maps',threshold='each needed axis >=3 unique maps with finite nonzero grad, parameter>max(1e-9,5*noise), MAE gain>max(1e-6,5*noise) vs joint deletion and axis deletion. axis mean MAE no worse. exact saturated >=90% of long-axis errors>.1 is FAIL. repeated new accidents on off-successful maps replicated twice are veto'),
      limit=12000,wire=66,missing='insufficient supply/missing evidence -> INSUFFICIENT. stop on failed gate, no retries except code fault. freeze each executable stage hash before its first run.')
    freeze('preregistration.json',p);Path('evidence/protocol.sha').write_text(sha('preregistration.json'))
if __name__=='__main__':register()
