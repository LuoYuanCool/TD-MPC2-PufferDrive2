"""Exploratory two-segment interventions on unsolved maps, no change to the Actor."""
from roll07 import ROOT,load,cases,grid,roll
import sys, csv, numpy as np
from itertools import product

def main(width):
    with (ROOT/'scores.csv').open() as f:
        solved={int(r['mid']) for r in csv.DictReader(f) if int(r['y'])==0}
    data=cases()
    ag,cfg,_=load('ema')
    ids=sorted(data.keys()-solved)
    pool=[(i,np.repeat(np.stack((a,b)),width,axis=0)) for i,(a,b) in enumerate(product(grid,repeat=2))]
    with (ROOT/f'two{width}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mid','span','a1','s1','a2','s2','y','end','closest'])
        for m in ids:
            wins=0
            for start in range(0,len(pool),100):
                sub=pool[start:start+100]
                x=roll(ag,cfg,[(m,0,2*width,sub)],data)
                wins+=int((x['y']==0).sum())
                for i,(_,a) in enumerate(sub):
                    w.writerow([m,width,*a[0],*a[-1],x['y'][i],x['end'][i],x['closest'][i]])
            f.flush()
            print(width,m,wins)
if __name__=='__main__':main(int(sys.argv[1]))
