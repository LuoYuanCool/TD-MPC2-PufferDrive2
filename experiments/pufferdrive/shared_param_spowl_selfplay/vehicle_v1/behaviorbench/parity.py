"""Compare official rollout logs to uncached evaluator calls on real split cases 0 and 1."""
from evaluate import one,A,U,B,TRAFFIC,NAMES,sha
import os,sys,json,time,argparse,torch,multiprocessing as mp,fcntl
d=A/'results/official/pilot29'
audit=A/'parity'
cases=(0,1)
def ref(args):
    sp,tt=args
    one(tt,A/'official',sp,audit/sp,cases)
def compare():
    ignore={'total_time_s','planning_time_ms'}
    checks=[]
    def read(f):
        return {int(r['map_id']):{k:v for k,v in r.items() if k not in ignore} for line in f.read_text().splitlines() if (r:=json.loads(line))}
    for sp in NAMES:
        for tt in TRAFFIC:
            base=read(audit/sp/f'{tt}.jsonl')
            res=read(d/sp/'part_0_100'/f'{tt}.jsonl')
            for i in cases:
                assert base[i]==res[i],(sp,tt,i,[k for k in base[i] if base[i][k]!=res[i][k]])
                checks.append(dict(split=sp,traffic=tt,case_id=i,steps=base[i]['num_steps'],score=base[i]['eq1_x100']))
    assert len(checks)==32
    (d/'parity.json').write_text(json.dumps(dict(identical=len(checks),ignored=sorted(ignore),tests=checks),indent=2))
    print('All 32 reference evaluations match, excluding timing fields only.')
def main():
    os.environ['BB_FAST']='0'
    ap=argparse.ArgumentParser()
    ap.add_argument('--compare',action='store_true')
    args=ap.parse_args()
    if args.compare:return compare()
    assert json.loads((A/'official/verified.json').read_text())['pairs']==2000
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    audit.mkdir(exist_ok=True)
    lock=(audit/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with mp.get_context('fork').Pool(3,maxtasksperchild=4) as pool:
        list(pool.imap_unordered(ref,[(sp,tt) for sp in NAMES for tt in TRAFFIC]))
    print('32 reference evaluations complete')
if __name__=='__main__':main()
