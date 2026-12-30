TOTAL=350000
D_END=226224
BUDGET=dict(base=96,search=144,model=128,handoff=128,feedback=64,extra=40)
FOLLOW=(1000,3000,10000,30000)
SHARES=dict(E=dict(new=.010,old=.005,response=.010),H=dict(new=.040,old=.020,response=.030),F=dict(wm=.050))
def clock(s):
    assert 1<=s<=TOTAL
    return ((s-1)//1000*1000,(s-1)%16)
import csv,json,math
from collections import Counter
RUNTIME='wm_commit readout_commit main3 entropy_calls pi_commit guard_call new_try old_try response_try F_try'.split()
SOURCES=[g+'_'+t for g,h in SHARES.items() for t in h]
METRIC='E_move H_move F_move act_change diff_change limiter_action E_base H_base F_base new_maps old_maps response_maps F_rows guard_old guard_pairs'.split()+[x+'_'+z for x in SOURCES for z in ('grad','add','clipped')]
COLUMNS=['step','packet_start','cursor','stage','batch','lr','lam','alpha_E','alpha_H','full_score','check_score','check_error','shortened','forwards','guard_n','F_coverage','new_rows','old_rows','response_rows']+RUNTIME+METRIC
def check(path,final=False):
    out=Counter();n=0
    for n,v in enumerate(csv.DictReader(open(path)),1):
        b,q=clock(n)
        assert n==int(v['step']) and b==int(v['packet_start']) and q==int(v['cursor'])
        assert all(int(v[k])==1 for k in RUNTIME) and int(v['guard_n'])>0
        assert 0<=float(v['check_score'])<=1.00001 and float(v['check_error'])<=2e-6
        for tag in ('E','H'):
            a=float(v['alpha_'+tag]);d=float(v[tag+'_move'])
            assert 0<=a<=1 and math.isfinite(d) and not (a==0 and d>0)
            out[tag+'_zero']+=int(d==0)
        for name in METRIC:out[name]+=float(v[name] or 0)>0
        for name in RUNTIME:out[name]+=int(v[name])
    if final:assert n==TOTAL
    return dict(steps=n,nonzero=out,next=clock(n+1) if n<TOTAL else None)
if __name__=='__main__':
    import sys
    print(json.dumps(check(sys.argv[1],'--final' in sys.argv)))
