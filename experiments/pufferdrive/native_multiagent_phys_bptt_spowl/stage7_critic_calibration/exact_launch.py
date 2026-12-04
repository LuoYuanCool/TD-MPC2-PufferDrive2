"""Redirect output from a single archived 16-scene block; use the historical planning code."""
import argparse
import torch
from replay_h5 import six, five, OUT, load_models, setup, install
p=argparse.ArgumentParser()
p.add_argument('kind');p.add_argument('offset',type=int);p.add_argument('stage',type=int);p.add_argument('label')
args=p.parse_args()
a,n=load_models(False)
torch.set_float32_matmul_precision('high')
part=six.group_list('history')[args.offset:args.offset+16]
dest=OUT/'stage6_1'/args.label;dest.mkdir(exist_ok=True)
f=dest/f'{args.offset:03d}.json'
if args.stage==6:
    setup(a,args.kind,'A',5)
    six.evaluate(a,n,'history',part,args.kind,'A',5,args.offset,f)
else:
    install(a,args.kind,True,5)
    six.write(f,five.group(a,n,'pre',args.kind,5,args.offset,[r['map_id'] for r in part]))
