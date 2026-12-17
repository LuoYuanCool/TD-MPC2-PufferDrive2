from eval02 import *
import gc,fcntl
def jobs(phase):
    if phase=='frozen':
        for c in orig.COHORTS:
            for m in ('A','S'):yield 'D',300000,c,m,'all'
        yield 'D',300000,'fixed','R','all'
        for m in ('A','R','S'):yield 'B',300000,'fixed',m,'all'
        yield 'D',300000,'fixed','S','target'
    elif phase=='history':
        for g in ('B','Dplus'):
            for c in orig.COHORTS:
                if g=='Dplus' or c!='fixed':yield g,300000,c,'A','all'
        for g in ('B','D'):
            for k in (280000,290000):
                for c in ('independent','fresh'):
                    assert not (orig.folder(g,k,c)/'default_actor_all_vehicles.csv').exists()
                    yield g,k,c,'A','all'
    elif phase=='final':
        k=json.loads((ROOT/'budget.json').read_text())['end']
        for c in orig.COHORTS:
            for g in ('T0','T1'):
                for m in ('A','S'):yield g,k,c,m,'all'
    else:raise ValueError(phase)
if __name__=='__main__':
    for phase in sys.argv[1:]:
        with open(ROOT/'logs'/(phase+'.lock'),'w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert json.loads((ROOT/'configs/frozen.json').read_text())['files']==files()
            assert json.loads((ROOT/'reports/preflight.json').read_text())['code']==files()
            for job in jobs(phase):
                print('start',job,flush=True)
                run(*job)
                gc.collect()
            print('FINISHED',phase)
