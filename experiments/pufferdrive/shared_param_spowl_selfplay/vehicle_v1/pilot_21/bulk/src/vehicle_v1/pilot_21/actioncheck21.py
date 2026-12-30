"""Packet-level evidence audit. Score actions rather than assuming a logit move can clear tanh saturation."""
from panel21 import *
from worker import torchload,hasher
from joint_readout import logits
from check21 import sha
import time
def audit(a,k):
  dest=out/'actionchecks'/a
  dest.mkdir(parents=True,exist_ok=True)
  fp=dest/f'{k}.json'
  data=R/f'{a}/data/{k}.json'
  raw=get(data);path=R/raw['packet']
  if fp.exists():
    assert get(fp)['source']==sha(data)
    return
  pkt=torchload(path)
  meta=get(path.with_suffix('.json'));tr=get(path.with_suffix('.trace.json'))
  assert pkt['sha']==meta['sha']==raw['rows'][0]['sha'] and pkt['k']==meta['k']==k
  dig={r['hash'] for r in tr}
  auto={r['m']:r for r in tr if r['how']=='auto'}
  pool=set(get(R/'split.json')['uniform'])
  for p in pkt['pairs']:
    assert p['sha']==meta['sha'] and p['m'] in auto and p['m'] in pool
    assert p['id']==str(k)+'.'+str(p['m'])+'.'+hasher(p['x'][-1],p['good'],p['bad'])[:16]
    assert set(p['ends'])<=dig and len(p['prefix'])==p['t'] and p['autowin']==(p['side']=='break' and p['ends'][0]==auto[p['m']]['hash'])
  hs=set()
  rows=[]
  if a=='D':
    gmap={g['m']:g for g in pkt['guards']}
    for g in pkt['guards']:
      assert g['m'] in pool and set(g['hashes'])<=dig and auto[g['m']]['hash']==g['hashes'][0] and g['sha']==meta['sha']
    for g in pkt['segments'].values():
      assert g['m'] in pool and set(g['hashes'])<=dig and auto[g['m']]['hash']==g['hashes'][0]
      assert g['sha']==meta['sha'] and np.array_equal(g['a'],g['tape'][np.array(g['indices'])-g['l']])
    for r in raw['rows']:
      if not r.get('joint'):continue
      n=r['entries']
      rng=np.random.default_rng(2026122600+r['step']-1)
      guards=[pkt['guards'][j] for j in rng.permutation(len(pkt['guards']))[:64]]
      assert [p['m'] for p in guards]==r['guard_ids']
      bg=pkt['bg'][rng.choice(len(pkt['bg']),16,replace=False)]
      batch=([pkt['segments'][r['mid']]['x'][0]] if n else [])+[p['x'] for p in guards]+list(bg)
      assert hasher(np.stack(batch))==r['raw_sha']
      x=np.array(r['actions']);x0,x1=x[2:]
      if n:
        goal=pkt['segments'][r['mid']]['a'][0]
        assert abs(np.linalg.norm(x1[0]-goal)-r['distance1'])<5e-6 and abs(np.linalg.norm(x0[0]-goal)-r['distance0'])<5e-6
        assert bool(r['closer'])==bool(r['distance1']<r['distance0']-1e-8 and r['accepted'])
      for i in r['selected']:
          g=guards[i];v=g['bad']-g['good']
          norm=np.linalg.norm(v)
          z=(x[:,n+i]-g['good'])@(v/norm)
          direction=logits(g['bad'])-logits(g['good'])
          dist=np.linalg.norm(direction)
          u=(logits(x[:,n+i])-logits(g['good']))@(direction/dist)
          rows.append(dict(step=r['step'],m=g['m'],origin=g['source'],batch_protection=r['protect_effective'],
             anchor_delta=z[0],encoder_delta=z[1],candidate=z[2],final=z[3],threshold=norm*.25,clipped0=u[2],clipped1=u[3],
             clipped_tol=dist*.25,change=float(np.linalg.norm(x0[n+i]-x1[n+i])),saturated=int(np.any(np.abs(x0[n+i])>=.999))))
    if rows:write(fp.with_suffix('.csv'),rows)
  evidence=dict(arm=a,k=k,source=sha(data),packet=sha(path),trace=sha(path.with_suffix('.trace.json')),meta=sha(path.with_suffix('.json')),pairs=len(pkt['pairs']),frames=len(rows))
  fp.write_text(json.dumps(evidence))
  print('PASS_PACKET',a,k,len(rows))
def watch():
  import fcntl
  lock=(R/'logs/packet.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while not (R/'logs/stop').exists():
    for a in ('D','A'):
      p=R/f'{a}/pilot_01/D/logs/last_boundary.json'
      if p.exists():
        for k in range(100000,get(p)['step']-999,1000):
          audit(a,k)
    if (R/'logs/phase').read_text().strip()=='stage1_analysis':break
    time.sleep(50)
if __name__=='__main__':watch()
