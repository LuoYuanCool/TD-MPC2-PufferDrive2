import sys
from sim15 import *
name=sys.argv[1]
path=OUT/name
raw=read(OUT/'base'/f'{name}.csv')
allfail=np.ones(len(raw),bool)
key=lambda r:(r['map_id'],r['scenario_id'],r['track_id'])
for model in TCH:
    t=read(OUT/'base'/f'{model}.csv')
    assert list(map(key,t))==list(map(key,raw))
    allfail &= [v['y']!='0' for v in t]
pairs={}
for m in ('hist','random','matched','multi','single'):
    root=path/m
    tracks=np.load(root/'actions.npy')
    for j,r in enumerate(read(root/'rows.csv')):
        i=int(r['idx'])
        assert key(r)==key(raw[i])
        r['allfail']=int(allfail[i])
        rank=int(r['rank'])
        pairs[i,m,rank]=(r,tracks[j])
        if m=='multi' and r['teacher']=='D300':
            pairs[i,'single',rank]=dict(r,method='single'),tracks[j]
        if m=='random' and int(r['h']) in (6,15):
            pairs[i,'matched',rank]=dict(r,method='matched'),tracks[j]
allrows=[pairs[j][0] for j in sorted(pairs)]
fail=[i for i,r in enumerate(raw) if int(r['y'])]
for m in ['random','matched','single','multi','hist']:
    part=[r for r in allrows if r['method']==m]
    win=[r for r in part if r['y']=='0']
    print(m,len(part),len(win),len(set(r['map_id'] for r in win)),sum(int(r['end']) for r in part))
    if m!='hist':assert len(part)==12*len(fail)
write(path/'candidates.csv',allrows)
selected=[]
actions=[]
for i in fail:
    success=[pairs[i,'multi',r] for r in range(12) if pairs[i,'multi',r][0]['y']=='0']
    if not success:continue
    def size(r):return min(int(r['h']),int(r['end'])-int(r['start']))
    r,tape=max(success,key=lambda item:(int(item[0]['hand']),size(item[0]),-int(item[0]['rank'])))
    assert int(r['changed'])==1
    selected.append(dict(r,T=size(r)))
    actions.append(tape)
write(path/'chosen.csv',selected)
np.save(path/'tape.npy',np.stack(actions))
