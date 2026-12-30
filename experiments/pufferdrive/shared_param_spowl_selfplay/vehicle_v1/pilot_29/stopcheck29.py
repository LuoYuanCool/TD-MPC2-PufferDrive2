"""Read-only stop receipt. No environment, GPU allocation or optimizer construction."""
from setup29 import *
import subprocess, fcntl
def check_closed():
    tr=json.loads((J/'train.json').read_text())
    assert (J/'STOP').exists() and tr['stage']=='stopped'
    assert not (J/'proof/final.json').exists()
    locks={}
    for n in ['train','supervise','sample','eval','observe','drift']:
        with (J/f'{n}.lock').open() as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks[n]='unlocked'
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).split()
    assert str(tr['pid']) not in gpu
    assert not Path(f"/proc/{tr['pid']}").exists()
    ft=J/'ck/latest.json';ck=json.loads(ft.read_text())
    assert ck['reason']=='user_stop' and ck['run']==tr['run']==RUN
    k=tr['k'];assert k==ck['k']==212000 and ck['world']==k+10000
    f=J/'ck'/ck['file'];assert f.stat().st_size==ck['size']
    assert sha(f)==ck['sha']
    s=torch.load(f,map_location='cpu',mmap=True,weights_only=False)
    assert 'anchor' not in s and s['run']==RUN and s['k']==k==int(s['model']['actor_update_count'])
    assert s['world']==ck['world'] and s['global_cursor']==ck['cursor']==0 and s['batch'] is None
    assert s['ema'] is None and s['flags'] is None
    assert s['steps']==ck['clock'] and s['steps']['base_applied']==k and s['readout']['updates']==k
    for opt in ['optim','pi_optim']:
        o=s[opt]
        assert len(o['state'])==sum(len(g['params']) for g in o['param_groups'])
        assert all(int(z['step'])==k and 'exp_avg' in z and 'exp_avg_sq' in z for z in o['state'].values())
    r=s['replay']
    assert all(len(z)==min(r['capacity'],r['total_rows']) for z in r['fields'].values())
    assert all(n in s and s[n] is not None for n in ('env','col','rng','learner','scale','ordinary','memory'))
    assert all(n in s['rng'] for n in ('cuda_rng','torch_rng','numpy_rng','python_rng','libc'))
    assert s['offsets']==ck['offsets']
    for n,length in s['offsets'].items():
        p=J/'logs'/n
        assert (p.stat().st_size if p.exists() else 0)==length
    a,d=get_actor(k)
    assert d==s['actor']==ck['actor']
    for name,v in a.state_dict().items():
        key=name.replace('e.','_encoder.state.',1) if name.startswith('e.') else name.replace('head.','_pi.',1)
        assert torch.equal(s['model'][key],v),name
    mem=s['memory']
    assert max(mem['uses'].values())<=6 and max(mem['contents'].values())<=6
    assert json.loads(ft.read_text())==ck
    report=dict(run=RUN,closed=tr,checked=time.ctime(),ck=ck,free_locks=locks,gpu_released=True,actor_exact=d,
        optimizer_sizes={n:len(s[n]['state']) for n in ('optim','pi_optim')},replay_total=r['total_rows'],capacity=r['capacity'],
        actor_file_sha=sha(J/f'snap/{k}.pt'),last_eval_file_sha=sha(J/'snap/210000.pt'),committed=sha(J/'logs/committed.csv'),
        effects=mem['effects'],ce_trajectories=s['ordinary'].count,archive=mem['archive'],max_reuse=max(mem['uses'].values()))
    atom(J/'proof/stopped_verified.json',report,True)
    print('STOP VERIFIED',k,ck['sha'],d,r['total_rows'],locks)
if __name__=='__main__':check_closed()
