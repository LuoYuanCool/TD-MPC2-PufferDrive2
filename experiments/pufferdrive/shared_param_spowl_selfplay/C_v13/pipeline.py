"""One task dispatched by watch.py. Only the active group owns the device."""
from pathlib import Path
from datetime import datetime
import csv, json, os, subprocess, sys, time

ROOT=Path(__file__).resolve().parent
logs=ROOT/'logs'
spec=json.loads((ROOT/'configs/experiment.json').read_text())
order=spec['training_order']

def read(p):
    return json.loads(p.read_text())

def publish(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(p)

def when():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def run(task,*cmd):
    start=time.monotonic()
    p=subprocess.Popen(cmd,cwd=ROOT)
    job=dict(task=task,command=cmd,parent=os.getpid(),pid=p.pid,started=when())
    def record():
        publish(logs/'active.json',job)
        with (logs/'jobs.jsonl').open('a') as f:print(json.dumps(job),file=f)
        print(job,flush=True)
    record()
    code=p.wait()
    job.update(ended=when(),code=code,seconds=time.monotonic()-start)
    record()
    if code:raise subprocess.CalledProcessError(code,cmd)

def validate(group):
    g=ROOT/group
    x=read(g/'logs/complete.json')
    assert x['new_updates']==x['gradient_updates']==x['readout_updates']==300000 and x['route']==group
    assert x['total_world_steps']==310000
    ck=g/'checkpoints'
    assert all((ck/f'resume-{k:08d}.pt').is_file() for k in (100000,200000,300000))
    assert (ck/'final.pt').is_file()
    for k in spec['milestones']:
        assert (ck/f'step-{k:08d}.pt').is_file()
        for c in (['fixed','fresh','independent'] if k==300000 else ['fixed']):
            folder=(g/'evaluations' if c=='fixed' else ROOT/c/group)/str(k)
            row=read(folder/'default_actor.json')
            assert (row['experiment'],row['group'],row['step'],row['cohort'])==('C_v13',group,k,c)
            assert all((folder/f'default_actor_{suffix}.csv').is_file() for suffix in ('targets','all_vehicles'))

def rows(name):
    with (ROOT/name).open() as f:yield from csv.DictReader(f)

def finish():
    for g in order:validate(g)
    run('finish','./cpu.sh','post.py','finish')
    curves=[r for r in rows('learning_curve.csv') if r['experiment']=='C_v13' and r['scope']=='all_agents' and r['band']=='all']
    assert len(curves)==204 and sum(r['cohort']=='fixed' for r in curves)==192
    assert all(int(r['n'])==1802 and int(r['n_long'])==272 for r in curves if r['cohort']=='fixed')
    grad=list(rows('gradient_metrics.csv'))
    assert len(grad)==900 and {(r['model'],int(r['step'])) for r in grad}=={(g,k) for g in order for k in range(2000,300001,2000)}
    pairs=[r for r in rows('paired.csv') if r['kind']=='endpoint' and r['cohort']=='fixed' and r['scope']=='all_agents' and r['band']=='all']
    assert len(pairs)==16 and all(r['available']=='True' and int(float(r['safe_success_draws']))==20000 for r in pairs)
    assert len({(r['experiment'],r['model'],r['step']) for r in rows('common_states.csv')})==36
    assert all((ROOT/f).is_file() for f in ['T1.md','T2.md','COMMON.md','GRADIENTS.md','SEED1.md','REPORT_CV13.md','DRIVING.md','figures/gradients.png','figures/driving.png','figures/common_states.png'])
    publish(ROOT/'reports/finished.json',dict(time=when(),groups=order,updates=1800000,fixed=192,rechecks=12,gradients=len(grad),bootstrap=20000))

def main(task):
    assert int((logs/'watch.pid').read_text())==os.getppid()
    assert (ROOT/'READY').exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    if task=='gpu_test':
        run(task,sys.executable,'-B','-u','short_test.py')
        test=read(ROOT/'reports/short_test.json')
        assert test['formal_updates']==0 and test['resume_action_and_batch_match']
    elif task in order:
        assert (ROOT/'reports/short_test.json').is_file()
        run(task,sys.executable,'-B','-u','train.py','--group',task)
        validate(task)
    elif task=='finish':finish()
    else:raise ValueError(task)

if __name__=='__main__':main(sys.argv[1])
