from base26 import *
from cohorts17 import initial,key
import concurrent.futures
index={k[0]:k for k in [key(r) for r in rows('rosters/split.csv')]}
pool=set(rd('rosters/legal.json')['train']);assert len(pool)==5476
folder=HOME/'maps'
def readmap(m):
 p=folder/f'map_{m:03d}.bin'
 if m in index:
    z=initial(folder,m);assert (m,z['scenario_id'],z['track_id'])==index[m]
 return p.name,sha(p)
with concurrent.futures.ThreadPoolExecutor(4) as ex:
 files=dict(ex.map(readmap,range(10000)))
write('P26B/proof/maps.json',files)
write('P26B/proof/maplock.json',dict(verified=len(index),count=len(files),legal=len(pool),contract=sha('contract.json'),maps=sha('P26B/proof/maps.json')))
print('MAPS OK',len(index),len(files))
