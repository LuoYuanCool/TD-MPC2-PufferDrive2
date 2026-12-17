from stats02 import *
from report02 import diff,flows,abstable,view
from stats02status import stamp
import stats02 as mod
stamp()
avail=[c for c in SETS if (ROOT/'eval/D/300000'/c/'S_all/summary.json').exists()]
mod.SETS=avail
mod.collect=lambda c,phase:{'DA':('D',300000,'A','all'),'DS':('D',300000,'S','all')}
mod.contrasts=lambda phase,c:['DS-DA']
d,p,t,cost=mod.summary('D300')
print(diff(p));print(diff(p,pop='long')); print(flows(t))
