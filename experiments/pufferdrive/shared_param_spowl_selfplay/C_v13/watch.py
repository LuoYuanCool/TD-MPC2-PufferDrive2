"""Single detached coordinator. All CUDA work stays in one child tree."""
import fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime
root=Path(__file__).resolve().parent
old=root.parent/'C_v12'
logs=root/'logs'
lock=(logs/'watch.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
(logs/'watch.pid').write_text(str(os.getpid())+'\n')
order='D1 B1 B2 D2 D3 B3'.split()
v12=json.loads((old/'configs/experiment.json').read_text())['training_order']
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
def timestamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')
def publish(p,x):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2))
    q.replace(p)
def gpu(query,fields):
    return subprocess.check_output(['nvidia-smi','-i','0','--query-'+query+'='+fields,'--format=csv,noheader,nounits'],text=True,timeout=15).strip()
def probe():
    info=gpu('gpu','uuid,memory.used,utilization.gpu')
    device,used,util=map(str.strip,info.split(','))
    if device!='GPU-bb5138c2-a687-fffd-5731-2e707d1cfd97':raise RuntimeError('GPU 0 identity changed')
    pids=gpu('compute-apps','pid').splitlines()
    return dict(gpu=0,uuid=device,used_MiB=int(used),util=int(util),pids=pids)
def old_status():
    missing=[]
    for g in v12:
        end=read(old/g/'logs/complete.json')
        if end.get('gradient_updates')!=300000 or end.get('new_updates')!=300000:missing.append(g)
    f=(old/'logs/pipeline.lock').stat()
    active=any(line.split()[5].split(':')[-1]==str(f.st_ino) and
               int(line.split()[5].split(':')[0],16)==os.major(f.st_dev) and
               int(line.split()[5].split(':')[1],16)==os.minor(f.st_dev)
               for line in Path('/proc/locks').read_text().splitlines() if '->' not in line and 'FLOCK' in line)
    with (old/'logs/pipeline.log').open('rb') as log:
        log.seek(max(0,log.seek(0,2)-16384))
        last=log.read().decode(errors='replace').strip().splitlines()
    reported=any(row.startswith('C_v12 report complete') for row in last)
    return dict(pending=missing,locked=active,reported=reported,latest=last[-1] if last else '',released=not missing and not active and reported)
def run():
    idle=0; proc=None; previous=None; deadline=0; stage=''; failed=False
    while True:
        try:
            now=time.time()
            if proc and proc.poll() is not None:
                failed=proc.returncode!=0
                print(timestamp(),stage,'exit',proc.returncode)
                proc=None; idle=0
            before=old_status()
            info=probe()
            ready=(root/'reports/cpu_pass.json').exists() and (root/'READY').exists()
            free=not info['pids'] and info['used_MiB']<1024 and info['util']<10
            idle=idle+1 if free and before['released'] and ready and not proc else 0
            if not proc:
                todo=[g for g in order if not (root/g/'logs/complete.json').exists()]
                if failed:
                    stage='任务异常退出，保留日志和完整断点'
                    if (logs/'retry').exists():
                        (logs/'retry').rename(logs/('retried-'+str(int(now))))
                        failed=False
                elif (root/'reports/finished.json').exists():stage='全部完成'
                elif not before['released']:stage='等待 C_v12 正常结束' if before['locked'] else '等待核实 C_v12 是否恢复，禁止接管'
                elif not ready:stage='等待代码与 CPU 短测'
                elif idle<2 and todo:stage='等待 GPU 0 连续两次空闲'
                else:
                    task='gpu_test' if not (root/'reports/short_test.json').exists() else (todo[0] if todo else 'finish')
                    stage='GPU 短测' if task=='gpu_test' else '最终汇总' if task=='finish' else task+' 训练进程'
                    with (logs/'pipeline.log').open('a') as log:
                        proc=subprocess.Popen(['./run.sh','pipeline.py',task],stdout=log,stderr=subprocess.STDOUT,
                             env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),pass_fds=(lock.fileno(),))
                    print(timestamp(),stage,'PID',proc.pid,flush=True)
            state=dict(time=timestamp(),pid=os.getpid(),child=proc.pid if proc else None,stage=stage,order=order,
                gpu=info,cv12=before,cpu_ready=ready,short_test=(root/'reports/short_test.json').exists())
            publish(logs/'state.json',state)
            key=(stage,state['child'],ready,tuple(before['pending']),tuple(info['pids']),
                 tuple((root/p).stat().st_mtime_ns if (root/p).exists() else 0 for p in
                  ['T1.md','T2.md','COMMON.md','DRIVING.md','learning_curve.csv','reports/short_test.json','reports/finished.json']))
            if previous!=key or now>=deadline:
                if previous!=key:print(timestamp(),stage,info,before['pending'])
                subprocess.run(['./cpu.sh','status.py'],check=True)
                previous=key;deadline=now+300
            if stage=='全部完成':break
        except Exception:
            idle=0
            traceback.print_exc()
        time.sleep(30)
if __name__=='__main__':run()
