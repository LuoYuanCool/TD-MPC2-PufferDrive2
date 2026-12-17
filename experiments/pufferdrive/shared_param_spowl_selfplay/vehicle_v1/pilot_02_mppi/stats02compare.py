import stats02 as s
from stats02 import *
from report02 import diff,flows,abstable,view
from stats02status import stamp
stamp()
k=json.load(open('budget.json'))['end']
avail=[c for c in SETS if (ROOT/'eval/T1'/str(k)/c/'A_all/summary.json').exists()]
s.SETS=avail
s.collect=lambda c,phase:{g+'A':(g,k,'A','all') for g in ('T0','T1')}
s.contrasts=lambda phase,c:['T1A-T0A']
d,p,t,cost=s.summary('T_actor')
print(diff(p)); print(diff(p,pop='long'));print(flows(t))
