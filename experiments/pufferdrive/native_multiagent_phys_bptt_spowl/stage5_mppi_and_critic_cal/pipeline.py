"""Resume by completed scene block. Stage transitions depend on artifacts and Gate A."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import time
import fcntl
from base import OUT,read,save
from summarize_stage import requested

def run(name,args,gpu=0):
    print('start',name,time.strftime('%F %T'),flush=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TORCHINDUCTOR_COMPILE_THREADS='2')
    with (OUT/'logs'/f'{name}.log').open('a') as f:
        subprocess.run(['bash','worker.sh',*map(str,args)],stdout=f,stderr=subprocess.STDOUT,cwd=OUT,env=env,check=True)
    print('finish',name,time.strftime('%F %T'),flush=True)

def eval_task(tag,gpu):
    if tag=='a1_actor_h3' or tag=='post_actor_h3':phase,kind,h=tag.split('_')
    else:phase,kind,h=tag.split('_')
    for attempt in range(3):
        folder=OUT/'data'/tag
        if len(list(folder.glob('*.json')))==16:return
        run('closed_'+tag,['closed_loop.py',phase,kind,h[1:]],gpu)
        if len(list(folder.glob('*.json')))<16:time.sleep(45)
    if len(list(folder.glob('*.json')))!=16:raise RuntimeError(f'incomplete closed loop {tag}')

def pool(tasks,fn):
    with ThreadPoolExecutor(max_workers=2) as workers:
        def lane(gpu):
            for k in tasks[gpu::2]:fn(k,gpu)
        handles=[workers.submit(lane,g) for g in range(2)]
        for h in handles:h.result()

def main():
    lock=(OUT/'logs/pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'REPORT_STAGE5_MPPI_CRITIC.md').is_file():return
    live=['stage5_ph0','stage5_ph1','stage5_i5','stage5_p1h5','stage5_ph1pre3','stage5_ph1pre5','stage5_imp','stage5_actor']
    tags=requested(False)
    status=OUT/'results/status.json'
    while True:
        counts={tag:len(list((OUT/'data'/tag).glob('*.json')))*16 for tag in tags}
        save(status,dict(phase='A1 and A2-Pre',completed_scenarios=counts,actor_updates=0))
        if min(counts.values())>=256:break
        if not any(subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0 for name in live):break
        time.sleep(45)
    pool(tags,eval_task)
    run('summary_pre',['summarize_stage.py'])
    for name,script,artifact in [('B1_collect','collect_cal.py','collection.json'),('B2_critic','values.py','gate_a.json')]:
        save(status,dict(phase=name,actor_updates=0))
        if not (OUT/'results'/artifact).is_file():run(name,[script],1)
    save(status,dict(phase='Planner-Terminal Audit',actor_updates=0))
    with ThreadPoolExecutor(2) as ex:
        jobs=[ex.submit(run,name,[script],gpu) for name,script,artifact,gpu in [('terminal_audit','terminal_audit.py','planner_terminal_audit.json',1),('cal_val_drift','heldout_endpoints.py','cal_val_input_drift.json',0)] if not (OUT/'results'/artifact).exists()]
        for j in jobs:j.result()
    passed=read(OUT/'results/gate_a.json')['passed']
    if passed:
        save(status,dict(phase='Gate B and A2-Post',actor_updates=0))
        run('gate_b_offline',['gate_b.py','offline'],0)
        run('gate_b_plan',['gate_b.py','plan'],0)
        pool(list(range(4)),lambda k,gpu:run('gate_b_native_'+str(k),['gate_b.py','native','--worker',k,'--jobs',4],gpu))
        run('gate_b_stats',['gate_b.py','stats'])
        pool([x for x in requested(True) if x.startswith('post_')],eval_task)
    run('report',['summarize_stage.py','--report']+(['--post'] if passed else []))
    save(status,dict(phase='complete',gate_A=passed,actor_updates=0))

if __name__=='__main__':
    try:main()
    except Exception as err:
        save(OUT/'results/pipeline_error.json',dict(error=str(err)))
        raise

