"""Local descriptive analysis only. Use with the archived Pilot20-23 folders."""
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parent
import numpy as np
import pandas as pd


def read(f):
    return pd.read_csv(f,dtype={"scenario_id":str})

p20=root/'2026-12-23_Pilot20_持续学习与95目标复核'
p21=root/'2026-12-23_Pilot21_估值与实际控车瓶颈复核'
p22=root/'2026-12-24_Pilot22_成功率瓶颈与控车目标复核'
p23=root/'2026-12-24_Pilot23_自主状态重求解与撤助实测'/'server'
idx=['map_id','scenario_id','track_id']
base=read(p20/'逐场跨节点记录.csv').set_index(idx)
assert base.index.is_unique and len(base)==768 and (base.D100==0).sum()==646
c21=read(p21/'冻结交叉逐图.csv')
c22=read(p22/'parts.csv').query("pool=='dev' and mode=='raw'")
panels={}
for arm,data,flag in [('D20',c21,'OOO'),('21A',c21,'AAA'),('21D',c21,'DDD'),('22F',c22,'F'),('22U',c22,'U'),('22E',c22,'E')]:
    t=data[data.arm==flag].pivot(index=idx,columns='k',values='y').reindex(base.index)
    assert not t.isna().any().any() and t.isin(range(4)).all().all()
    if arm=='D20':
        assert np.array_equal(t[[110000,120000]].values,base[['D110','D120']].values)
        assert np.array_equal(t[[110000,120000]].values,c22[c22.arm=='D20'].pivot(index=idx,columns='k',values='y').reindex(base.index).values)
    panels[arm]=t[[110000,120000]]==0
    print(arm,len(t),t.eq(0).sum().sum(),t[[110000,120000]].eq(0).sum().to_list())
parent=base.D100==0
prev=base[[f'D{i}' for i in range(10,100,10)]].eq(0).sum(axis=1)
byarm=pd.DataFrame({k:v.all(axis=1) for k,v in panels.items()})
anyarm=pd.DataFrame({k:v.any(axis=1) for k,v in panels.items()})
summary=[]
for k,v in panels.items():
    both,one=v.all(axis=1),v.any(axis=1)
    summary.append(dict(分支=k,两个节点总成功=v.sum().sum(),原成功两次均过=(parent&both).sum(),原成功至少丢一次=(parent&~both).sum(),原成功两次均失=(parent&~one).sum(),原败两次均过=(~parent&both).sum(),其中九个早期节点未过=(~parent&both&prev.eq(0)).sum(),原败至少过一次=(~parent&one).sum(),两次均过合计=both.sum()))
summary=pd.DataFrame(summary)
print(summary.to_string(index=False))
layer=pd.DataFrame(dict(父模型成功=parent,早期通过数=prev,后续至少一次=anyarm.any(axis=1),后续至少一臂连过=byarm.any(axis=1),后续全部节点通过=byarm.all(axis=1),后续连过分支数=byarm.sum(axis=1),后续曾过分支数=anyarm.sum(axis=1)))
print(layer.groupby(['父模型成功',layer.早期通过数.gt(0)]).agg(n=('早期通过数','size'),any=('后续至少一次','sum'),both=('后续至少一臂连过','sum'),all=('后续全部节点通过','sum')))
print('unions', (parent|anyarm.any(axis=1)).sum(),(parent|byarm.any(axis=1)).sum())
print(layer.groupby(['父模型成功','后续连过分支数']).size())
print('20D 100k + 50-140k coverage')
count=base[[f'D{i}' for i in range(50,150,10)]].eq(0).sum(axis=1)
print(pd.crosstab(parent,count))
# Compare candidate actions from identical autonomous entry. No new simulation or chain of actions is executed.
z=np.load(p23/'archive/controls.npz',allow_pickle=False)
idxs={r.decode():i for i,r in enumerate(z['id'])}
start=np.r_[0,z['T'].cumsum()]
A=z['executed']
P=z['policy']
def get(key):
    i=idxs[key]
    return A[start[i]:start[i+1]],P[start[i]:start[i+1]]
tr=read(p23/'tables/candidates.csv').query("primary==1 and L>6 and clean==1 and method in ['R','C','B1']")
rows=[]
for m,grp in tr.groupby('map_id'):
    g=grp.drop_duplicates('id')
    v=[get(r.id) for r in g.itertuples()]
    assert (g.q==3).all() and all(np.array_equal(v[0][0][:3],x[:3]) and np.array_equal(v[0][1][:4],p[:4]) for x,p in v)
    a=np.stack([x[3] for x,p in v])
    dv=np.ptp(a,axis=0)
    rows.append(dict(map_id=m,成功分支数=len(g),同入口纵向动作跨度=dv[0],同入口转向动作跨度=dv[1],转向跨度超018=int(dv[1]>.180001),纵向跨度超05=int(dv[0]>.500001)))
overlap=pd.DataFrame(rows)
print('same entry',len(overlap),overlap.query("成功分支数>=2").sum().to_dict())
print('switch candidates',overlap.query('同入口纵向动作跨度>1').shape)
a=overlap[overlap['成功分支数']>=2]
print('eligible shared entry',len(a),'steer>.18',a['转向跨度超018'].sum())
snapshot=layer.groupby(['父模型成功',layer.早期通过数.gt(0).rename('10k到90k曾通过')]).agg(地图数=('早期通过数','size'),后续至少一次=('后续至少一次','sum'),同一分支两次均过=('后续至少一臂连过','sum'),后续六臂全部节点通过=('后续全部节点通过','sum'))
for frame,name in [(summary,'六分支保持与新增'),(snapshot.reset_index(),'四层开发图变化'),(overlap,'同一入口成功动作差异')]:
    frame.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
