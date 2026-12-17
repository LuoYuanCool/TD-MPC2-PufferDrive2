"""Render progress only from committed cells and append-only run records."""
from stats02 import *
from report02 import md,save
from zoneinfo import ZoneInfo
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
def stamp():
    status=['# vehicle_v1 第二轮 · Seed 1','',datetime.now(ZoneInfo('Asia/Shanghai')).strftime('北京时间 %Y-%m-%d %H时%M分')+'，仅记录已写入结果的节点。正式训练和恢复短测分开计数。','']
    plan=read(ROOT/'budget.json')
    if not plan:status+=['冻结闭环对照进行中。恢复短测通过，预算待 11 格冻结评估完成后锁定。','']
    else:status+=[f"三套冻结对照已核定终点 {plan['end']//1000}K。见 [冻结结果](frozen_report.md) 和 [预算](budget.json)。",'']
    total=0; groups=[]
    for k in ('T0','T1'):
        path=ROOT/k/'logs'
        rows=[]
        if (path/'training.jsonl').exists():
            for line in open(path/'training.jsonl'):
                if line.endswith('\n'):rows.append(json.loads(line))
        obj=read(path/'complete.json') or (rows[-1] if rows else {})
        upd=obj.get('gradient_updates',300000)
        total+=upd-300000
        ck=sorted((ROOT/k/'checkpoints').glob('resume-*.pt'))
        current='完成' if (path/'complete.json').exists() else '已有分支日志' if (path/'collection.jsonl').exists() else '待运行'
        groups.append([k,current,upd,upd-300000,obj.get('new_agent_transitions','—'),ck[-1].name if ck else '父断点'])
    status+=[f'新增正式更新 {total:,}，按每 2,000 次持久化记录和结束标记统计。','',md(['分支','状态','绝对更新','新增更新','新增车辆步','最新完整节点'],groups)]
    rows=[]
    for p in sorted((ROOT/'eval').glob('*/*/*/*/summary.json'),key=lambda p:p.stat().st_mtime):
        if '.tmp-' in str(p):continue
        d=read(p)
        x=d['summaries']['all_agents']
        a=d['planner']
        rows.append([*p.parts[-5:-1],str(x['n_safe_success'])+'/'+str(x['n_vehicles']),x['n_incident'],x['n_dnf'],a.get('replacements',0),round(d['seconds'],1)])
    status+=['## 已完成闭环','',md(['模型','节点','清单','策略','无事故到达','事故','无事故超时','动作改变','秒'],rows)]
    for name in ('reports/engineering.md','timeline.md','dplus_check.md','intervention.md','train_report.md','REPORT.md'):
        if (ROOT/name).exists():status+=['- ['+name+']('+name+')']
    save('STATUS.md','\n'.join(status)+'\n')
if __name__=='__main__':stamp()
