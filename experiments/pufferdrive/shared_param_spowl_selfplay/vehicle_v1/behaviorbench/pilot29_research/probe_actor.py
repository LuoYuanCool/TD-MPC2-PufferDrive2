"""Frozen Pilot29 CPU probes. Reads only original packet data and verified export."""
from pathlib import Path
import hashlib,json,os,csv
import torch,numpy as np
Z=Path(__file__).resolve().parent
B=Z.parent
P=B.parent/'pilot_29'
J=P/'job'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for ch in iter(lambda:f.read(8<<20),b''):h.update(ch)
    return h.hexdigest()
def js(p):return json.loads(p.read_text())
def save(n,d):
    (Z/n).write_text(json.dumps(d,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
def inputs():
    torch.set_num_threads(1)
    meta=js(B/'export_check.json')
    p=J/'packet/raw_130000.pt'
    config=js(p.with_name('130000.json'))
    legal={int(r['map_id']) for r in csv.DictReader((J/'proof/pool.csv').open())}
    assert config['actor']==meta['state_sha256'] and sha(p)==config['raw_sha']
    assert sha(B/'pilot29_130k.ts')==meta['torchscript_sha256']
    model=torch.jit.load(str(B/'pilot29_130k.ts'),map_location='cpu').eval()
    rows=torch.load(p,weights_only=False,map_location='cpu')[:config['ledger']['online']]
    assert len(rows)==len({r['m'] for r in rows})==96 and all(r['m'] in legal for r in rows)
    assert all(r['j']['src']=='C' and r['j'].keys()=={'m','src'} for r in rows)
    assert sum(r['y']==0 for r in rows)==config['center']
    return model,rows,config
def stats(x):
    return dict(mean=x.mean(0).tolist(),p50=x.median(0).values.tolist(),p95=torch.quantile(x,.95,dim=0).tolist())
@torch.inference_mode()
def probe():
    model,rows,cfg=inputs()
    x=torch.from_numpy(np.concatenate([r['x'] for r in rows]))
    a=torch.from_numpy(np.concatenate([r['a'] for r in rows]))
    assert x.shape[1]==1126 and torch.all(x[:,1121:1124]==1)
    act=model(x)
    mu=model.actor(x)
    assert torch.equal(act,mu.tanh())
    out=dict(actor=cfg['actor'],raw_packet=cfg['raw_sha'],maps=len(rows),passes=cfg['center'],frames=len(x),scope='130k training packet, factual frames only, batched CPU',baseline_max_abs=float(abs(act-a).max()),saturated_abs_ge_099=(abs(act)>=.99).float().mean(0).tolist(),abs_mu=stats(mu.abs()),exact_abs_1=(abs(act)==1).float().mean(0).tolist(),slope_lt_1e_5=((1-act.square())<1e-5).float().mean(0).tolist())
    out['axis_preference_sweep']={}
    for i,(lo,hi) in enumerate([(.7,1.3),(.5,1.5),(.7,1.3)]):
        def at(w):
            z=x.clone()
            z[:,1121+i]=w
            return model(z)
        h,l=at(hi),at(lo)
        d=abs(h-l)
        out['axis_preference_sweep'][i]=dict(low=lo,high=hi,abs_change=stats(d),change_gt_005=(d>.05).float().mean(0).tolist(),hi_minus_lo=(h-l).mean(0).tolist())
    out['post_tanh_vs_logit']={}
    for delta in [.1,.25,1.]:
        toward_zero=abs(act-(mu-mu.sign()*delta).tanh())
        out['post_tanh_vs_logit'][delta]=dict(inward_logit_change=stats(toward_zero),unchanged=(toward_zero==0).float().mean(0).tolist())
    save('actor_probe.json',out)
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':probe()
