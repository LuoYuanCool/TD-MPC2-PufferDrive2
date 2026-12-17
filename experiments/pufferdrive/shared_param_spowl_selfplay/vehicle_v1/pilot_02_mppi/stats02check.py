import stats02 as s
from report02 import *
def main():
    rows={}; info={}
    c='fixed'
    for k in ('D','B'):
        for mode in 'ASR':
            path=ROOT/'eval'/k/'300000'/c/(mode+'_all')/'summary.json'
            if not path.exists():continue
            rows[k+mode]=(k,300000,mode,'all')
    s.SETS=['fixed']
    s.collect=lambda c,phase:rows
    s.contrasts=lambda phase,c:[name+'-DA' for name in rows if name!='DA']
    d,p,t,ct=s.summary('ongoing')
    print(diff(p))
    print(flows(t))
    print(abstable(view(d)))
    if len(rows)>2:print(duration('ongoing',ct)[:420])
if __name__=='__main__':main()
