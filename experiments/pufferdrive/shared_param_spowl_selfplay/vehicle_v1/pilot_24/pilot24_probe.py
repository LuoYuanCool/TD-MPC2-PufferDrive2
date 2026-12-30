"""Print the P0 512-map roster and an input manifest, without evaluating a policy.
Use the original project interpreter. Run in the server pilot_23 directory.
The pilot_23 snapshot must correspond to Pilot20-D 99k and Pilot22's split.
"""
from pathlib import Path
import json, torch, hashlib, csv
from collections import Counter

def need(cond,reason):
    if not cond: raise ValueError(reason)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def make():
    packet='bulk/D20/pairs/99000.pt'
    digests={f:sha(f) for f in (packet,'rosters/p0.json','rosters/split.csv','split.json','tables/native.csv')}
    need(digests[packet]=='84c0a751618bf45122227b2570e5860a18a7b79c6dd5a097c20f0dfd1a775ce3','packet')
    need(digests['split.json']=='2226987a037e1e7b48e5aa9a1f6f910024b09e0e03b3c33dd9f6fd247e48d54f','split')
    need(digests['rosters/p0.json']=='f9f988a2e2995cd96f280a8efc0976ac0e51ccd4ae9d351721225b670381fea3','previous roster')
    packet_data=torch.load(packet,map_location='cpu',mmap=True,weights_only=False)
    hist=packet_data['hist']
    need(packet_data['k']==99000,'version')
    old=json.loads(Path('rosters/p0.json').read_text())
    split=json.loads(Path('split.json').read_text())
    pool=set(split['uniform'])
    with open('rosters/split.csv',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['pool']=='uniform']
    lookup={int(r['map_id']):r for r in rows}
    need(set(lookup)==pool and len(pool)==len(rows)==len({r['scenario_id'] for r in rows})==6673,'uniform')
    need(all(pool.isdisjoint(split[s]) for s in ['initial','dev','diagnostic','confirm']),'pool overlap')
    need(digests['tables/native.csv']=='b18288a6d1f5261efafbf37571f83e0c2301e6f65d03d6ec00454c8f4a05ae8a','native records')
    # Only map IDs actually used in P23 are screened out. Ignore its scores.
    with open('tables/native.csv',encoding='utf-8-sig') as f:
        used={int(t['map_id']) for t in csv.DictReader(f)}
    need(len(used)==466 and set(old['wire'])<=used,'native scope')
    ignore=used|set(old['excluded'])
    def layer(m):
        h=hist.get(m)
        if not h:return 'first'
        if 'tape' not in h:return 'never'
        if h['y']:return 'regressed'
        if h['first']>=90000:return 'recent'
        return 'switch' if h['switches'] else 'stable'
    names=[('first',64),('never',64),('regressed',64),('switch',64),('recent',128),('stable',128)]
    group=dict(first='unmastered',never='unmastered',regressed='unstable',switch='unstable',recent='recent',stable='stable')
    counts=Counter(layer(m) for m in pool-ignore)
    roster=[]
    for key,n in names:
        ids=[m for m in pool-ignore if layer(m)==key]
        ids.sort(key=lambda m:hashlib.sha256(f'Pilot24|20261224|{key}|{m}'.encode('ascii')).digest())
        need(len(ids)>=n,'insufficient '+key)
        for m in ids[:n]:
            r=lookup[m]
            roster.append(dict(map_id=m,scenario_id=r['scenario_id'],track_id=int(r['track_id']),layer=key,stratum=group[key]))
    need(len({x['scenario_id'] for x in roster})==512,'not unique')
    return dict(descriptive_only=True,authorizes_training=False,input_sha256=digests,available={k:counts[k] for k,n in names},roster=roster)

if __name__=='__main__':
    print(json.dumps(make(),ensure_ascii=True,separators=(',',':')))
