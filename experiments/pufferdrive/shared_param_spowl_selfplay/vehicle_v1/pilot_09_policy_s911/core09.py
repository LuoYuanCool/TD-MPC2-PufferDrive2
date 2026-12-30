"""Shared deterministic inference math for Pilot 09. The reference dict is immutable."""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
P05=ROOT.parent/'pilot_05_ego'
P08=ROOT.parent/'pilot_08_avc'
PARENT=P05/'R0-LR/checkpoints/inference-ema-00350000.pt'
TRAIN=P08/'data/train.npz'
DEV=P08/'data/dev.npz'
MAN=ROOT.parent/'manifests'
def get(p):
    return torch.load(p,weights_only=True,map_location='cpu',mmap=True)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def safe(p,write):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with open(tmp,'wb') as handle:write(handle)
    tmp.replace(p)
def dump(p,s):safe(p,lambda f:f.write((json.dumps(s,ensure_ascii=False,indent=2)+'\n').encode()))
def load(p):return json.loads(Path(p).read_text())
def save(p,s):safe(p,lambda f:torch.save(s,f))
def table(p,rows):
    import io
    b=io.StringIO()
    writer=csv.DictWriter(b,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    safe(p,lambda f:f.write(b.getvalue().encode()))
def parent():return get(PARENT)['model']
def head(w):return {k:v for k,v in w.items() if k.startswith('_pi.')}
def lin(x,w,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
def ln(x,w,k):return F.layer_norm(x,(x.shape[-1],),w[k+'.ln.weight'],w[k+'.ln.bias'])
def mu(x,w):
    for k in ('_pi.0','_pi.1'):x=F.mish(ln(lin(x,w,k),w,k))
    return lin(x,w,'_pi.2')[:,:2]
def pi(x,w):return mu(x,w).tanh()
def classifier(rows):
    return np.bincount(np.asarray(rows,dtype=int),minlength=4).tolist()
