from pathlib import Path
import csv,collections,json
results=Path('实验结果')
r8=next(results.glob('*Pilot08*'))
r9=next(results.glob('*Pilot09*'))
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return {(r['scenario_id'],r['track_id']):r for r in csv.DictReader(f)}
old=read(r8/'paired.csv');cur=read(r9/'test_paired.csv')
assert old.keys()==cur.keys() and all(old[k]['350K_ema']==v['A'] for k,v in cur.items())
groups={'all':list(old),'small':[k for k in old if abs(float(old[k]['bearing_deg']))<25],'large':[k for k in old if abs(float(old[k]['bearing_deg']))>=25],'old35':[k for k in old if old[k]['pilot07_35']=='1'],'common61':[k for k in old if old[k]['common7']=='1']}
for cohort in ('fixed','independent','fresh'):groups[cohort]=[k for k in old if old[k]['cohort']==cohort]
def report(source,arms):
 out=[]
 for grp,keys in groups.items():
  for arm in arms:
   y=collections.Counter(int(source[k][arm]) for k in keys)
   gain=sum(int(cur[k]['A'])!=0 and source[k][arm]=='0' for k in keys)
   lost=sum(int(cur[k]['A'])==0 and source[k][arm]!='0' for k in keys)
   out.append(dict(group=grp,n=len(keys),arm=arm,safe=y[0],collision=y[1],offroad=y[2],timeout=y[3],gain=gain,lost=lost,net=gain-lost))
 return out
rows=report(cur,['A','B32','C32','D32','E32'])
for g,ks in groups.items():
 print(g,len(ks),[(e['safe'],e['net']) for e in rows if e['group']==g])
print('E transition counts',sorted(collections.Counter((v['A'],v['E32']) for v in cur.values()).items()))
if (r9/'test_seeds.csv').exists():
 s=read(r9/'test_seeds.csv')
 assert set(s)==set(old)
 rows+=report(s,['D910','E910','D911','E911'])
 for g,ks in groups.items():
  print(g,[(e['arm'],e['safe'],e['net']) for e in rows if e['group']==g and e['arm'].startswith('E')])
 with open(r9/'subgroups.csv','w',newline='',encoding='utf-8-sig') as out:
  w=csv.DictWriter(out,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
