"""Run only after both fixed end conditions. SHA + preregistration lock precedes all confirm reads."""
from sim25 import *
from eval25 import online
def main():
    l=lock('confirmation')
    arms={}
    for a in ('P25A','P25B'):
        u=HOME/a
        done=rd(u/'evidence/latest.json')
        if (u/'evidence/stop.json').exists():
            assert stop(rd(u/'evidence/stop.json'))
            continue
        assert done['step']==140000 and rd(u/'evidence/eval_end.json')['k']==140000
        assert rd(u/'audit/140000.json')['k']==140000 and not rd(u/'evidence/review.json')['stop']
        arms[a]={}
        for k in [130000,140000]:
            f=u/f'fast/online/{k}.pt';v=get(f)
            assert v['sha']==digest(v['model']) and v['k']==k and v['run']==done['run_id']
            arms[a][str(k)]=dict(sha=sha(f),version=v['sha'])
    if not arms:return
    spec=dict(arms=arms,scenarios=[ident(m) for m in rd('split.json')['confirm']],references=['P','AVG'],stats='paired maps numpy default_rng(20261225),10000 percentiles',code=sha(__file__),inference=sha(HOME/'sim25.py'),initial=sha(HOME/'preregistration.json'),no_tuning=True)
    assert len(spec['scenarios'])==512
    dest=HOME/'evidence/final_lock.json'
    if dest.exists():assert rd(dest)==spec
    else:write(dest,spec)
    if ARM not in arms:return
    dst=Path('evidence/final_lock.json')
    if not dst.exists():write(dst,spec)
    assert rd(dst)==spec
    for k in [130000,140000]:
        r=ev('confirm',ARM,k,online(k),False)
        assert r['version']==arms[ARM][str(k)]['version']
    write('evidence/confirm_end.json',dict(lock=sha(dest),arm=ARM,finished=time.time()))
if __name__=='__main__':main()
