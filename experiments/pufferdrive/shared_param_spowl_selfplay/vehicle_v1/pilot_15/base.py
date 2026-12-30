import sys
from sim15 import *
names=sys.argv[1:]
path=OUT/'base'
path.mkdir(exist_ok=True)
rows=read(OUT/'train.csv')
for name in names:
    ag=load([name])
    out=simulate(rows,ag,path,name,1)
    write(path/(name+'.csv'),[dict(r,y=y,end=e) for r,y,e in zip(rows,out['y'],out['end'])])
    save(path/(name+'.npz'),out)
    del ag
