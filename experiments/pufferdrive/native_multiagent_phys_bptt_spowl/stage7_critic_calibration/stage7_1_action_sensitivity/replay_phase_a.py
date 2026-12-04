"""Reconstruct the archived candidate inputs without proposing new actions or updating weights."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import argparse
import itertools
import json
import sys
from unittest.mock import patch

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
STAGE = OUT.parent
sys.path.insert(0,str(STAGE))
from stage7_audit import (GAMMA, SEED, CKPT, KINDS, encode, fork, imagine, open_batch, observed_step,
                          mean, snapshot, restore, history_np, head_values)
from archive61 import read, write
from common.world_model import WorldModel
from common import layers
from spowl_agent import StructuredSPOWL, StructuredStateEncoder, cost_network, configuration, layout_for_loading
from setup4 import MODE, SOURCE
from train_offline import parameters
from experiment_io import physical
from graybox import assemble, history_next
import mixed_env


class Frozen:
    predictions = StructuredSPOWL.predictions
    cost_values = StructuredSPOWL.cost_values

    def __init__(self,cfg,device,layout,state):
        self.cfg,self.device = cfg,device
        self.discount,self.cost_discount = .95,.997
        model = self.model = WorldModel(cfg)
        model._encoder['state'] = StructuredStateEncoder(layout,model._encoder['state'][-1])
        model.cost_heads = layers.Ensemble([cost_network(cfg) for _ in range(5)])
        model.cost_values = layers.Ensemble([cost_network(cfg) for _ in range(5)])
        model.target_cost_values = deepcopy(model.cost_values)
        for key in ('lagrange_multiplier','penalty_multiplier','cost_limit','actor_update_count'):
            model.register_buffer(key,state[key].detach().cpu().clone())
        model.to(device)
        model.load_state_dict(state,strict=True)
        model.requires_grad_(False).eval()
        assert not any(p.requires_grad for p in model.parameters())
        assert not any(m.training for m in model.modules())


def build(device):
    cfg,_ = configuration()
    source = torch.load(SOURCE,mmap=True,map_location='cpu',weights_only=False)
    assert source['step']==10_000_000
    layout = layout_for_loading(source['native_layout'])
    post = torch.load(CKPT,map_location='cpu',weights_only=True)
    assert post['epoch']==2 and post['critic_updates']==3636
    before = Frozen(cfg,device,layout,source['model'])
    after = Frozen(cfg,device,layout,post['model'])
    before.physical = physical(read(STAGE.parent/'configs/calibrated_phys_params.json'),device)
    partner = parameters(MODE)
    f = STAGE.parent/'stage1_partner_dynamics/checkpoints'/f'{MODE}.pt'
    partner.load_state_dict(torch.load(f,map_location='cpu',weights_only=True)['model'])
    partner.to(device).eval().requires_grad_(False)

    if device.type=='cpu':
        phys = before.physical

        def p0(x,a):
            return phys.step(x,a)[:2]

        def step1(x,a,b,y,s):
            p,v,_ = assemble(phys,x,a,b,y,s)
            valid = p[:,8:225].unflatten(-1,(31,7))[...,3]>1e-6
            past = history_next(b,y,s,x[:,8:225].unflatten(-1,(31,7))[...,6])
            return p,v,torch.where(valid[...,None],past,0.)

        def learn(x,past,valid,mover):
            return partner(*phys.split(x),past,valid,mover)[:3]

        before.candidate_kernels = (p0,step1,learn,phys.costs)
    return before,after,partner,layout


class TorchAllocation:
    """Route just the legacy MixedBatch LSTM allocation to the CPU."""
    def __init__(self,device):
        self.device = device

    def __getattr__(self,key):
        return getattr(torch,key)

    def zeros(self,*args,**kwargs):
        kwargs['device'] = self.device
        return torch.zeros(*args,**kwargs)


def background_for_cpu(layout):
    base = mixed_env.continuous_ppo.TanhDrive(layout,**mixed_env.NATIVE_CONFIG['policy'])
    model = mixed_env.Recurrent(layout,base,**mixed_env.NATIVE_CONFIG['rnn'])
    checkpoint = torch.load(mixed_env.PPO_CHECKPOINT,mmap=True,map_location='cpu',weights_only=False)
    assert checkpoint['agent_steps']==2_000_158_720
    model.load_state_dict(checkpoint['model'])
    return model.eval().requires_grad_(False)


def packets(rows,lanes):
    for _,group in itertools.groupby(rows,key=lambda item:(item[1]['horizon'],item[1]['generator'])):
        packet = []
        last = -1
        for index,row in group:
            lane = lanes[row['scenario_id']]
            if lane <= last:
                yield packet
                packet = []
            packet.append((index,row,lane))
            last = lane
        if packet:
            yield packet


def to_numpy(t):
    return t.detach().cpu().numpy()


@torch.no_grad()
def replay(pre,post,net,layout,manifest,offset,rows):
    lanes = {r['scenario_id']:i for i,r in enumerate(manifest)}
    subjects = {r['scenario_id'] for _,r in rows}
    run_cpu = pre.device.type=='cpu'
    bg = background_for_cpu(layout) if run_cpu else None
    with patch.object(mixed_env,'torch',TorchAllocation(pre.device) if run_cpu else torch):
        env = open_batch(pre,manifest,SEED+20000+offset,bg)
    try:
        active = np.array([r['scenario_id'] in subjects for r in manifest])
        for _ in range(5):
            old = env.obs.copy()
            previous = to_numpy(mean(pre,encode(pre,env.obs)))
            _,_,term,trunc,_ = observed_step(env,previous,active)
            active &= ~(term|trunc)
        if sum(active)!=len(subjects):
            raise RuntimeError(f'snapshot lane terminated during warmup at offset {offset}')
        obs = env.obs.copy()
        hist,mask = history_np(old,obs,previous,active)
        snap = snapshot(env)
        if run_cpu:
            # On CPU .cpu().numpy() is a view of the live LSTM state.
            for lane in snap[0]:
                for key in ('h','c'):
                    lane[key] = lane[key].copy()
        z0 = encode(pre,obs)
        ref = mean(pre,z0)
        arrays = []
        def errors(version,kind,field,actual,packet):
            archived = np.asarray([r['scores'][version][kind][field] for _,r,_ in packet])
            take = np.asarray([lane for _,_,lane in packet])
            return np.abs(to_numpy(actual)[take]-archived)

        for packet in packets(rows,lanes):
            k = packet[0][1]['horizon']
            actions = np.zeros((env.size,k,2),np.float32)
            on = np.zeros(env.size,dtype=bool)
            for _,row,lane in packet:
                assert active[lane]
                actions[lane] = row['prefix']
                on[lane] = True
            a = torch.as_tensor(actions,device=pre.device)
            delta = {}
            flag = np.zeros(env.size,bool)
            if k==1:
                for version,agent in [('pre',pre),('post',post)]:
                    delta[version+'/K1'] = errors(version,'implicit','sequence',head_values(agent,z0,a[:,0]),packet)
                real = torch.zeros_like(z0)
                actual_control = torch.zeros_like(ref)
                imagined = [torch.zeros_like(z0) for _ in KINDS]
                label_diff = np.zeros((env.size,3,2))
            else:
                restore(env,snap)
                finite,prefix,tail,real,flag,length,timeout = fork(pre,env,on,actions)
                actual_control = mean(pre,real)
                imagined = [imagine(pre,net,m,obs,hist,mask,previous,active,actions)[0] for m in KINDS]
                label_diff = np.stack((finite,finite+tail,prefix),axis=1)
                for version,agent in [('pre',pre),('post',post)]:
                    for m,z in zip(KINDS,imagined,strict=True):
                        # Use the archived real-endpoint action for both real and predicted states.
                        for name,z_in,control in [('real_endpoint',real,actual_control),
                                                  ('same_action_endpoint',z,actual_control),
                                                  ('endpoint',z,mean(pre,z))]:
                            delta[version+'/'+m+'/'+name] = errors(version,m,name,head_values(agent,z_in,control),packet)
            for j,(index,row,lane) in enumerate(packet):
                if k!=1:
                    stored = np.asarray([row[m] for m in ('observed_value','common_value','prefix_contribution')])
                    label_error = np.max(np.abs(label_diff[lane]-stored),axis=0)
                    outcome_match = bool(timeout[lane]==row['timeout'] and length[lane]==row['length']
                                         and flag[lane]==row['has_terminal_endpoint'])
                else:
                    label_error = np.zeros(2)
                    outcome_match = True  # labels stay archived; K1 has no terminal tensor to reconstruct
                arrays.append(dict(index=index,z0=to_numpy(z0[lane]),actor0=to_numpy(ref[lane]),real=to_numpy(real[lane]),
                                   real_valid=bool(flag[lane]),action_real=to_numpy(actual_control[lane]),
                                   pred=np.stack([to_numpy(z[lane]) for z in imagined]),label_error=label_error,
                                   outcome_match=outcome_match,score_errors={m:v[j].tolist() for m,v in delta.items()}))
        return arrays
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args = parser.parse_args()
    device = torch.device(args.device)
    dest = args.output_dir
    dest.mkdir(parents=True,exist_ok=True)
    torch.backends.cudnn.benchmark = device.type=='cuda' 
    torch.set_num_threads(4 if device.type=='cpu' else 1)
    torch.set_float32_matmul_precision('highest')
    pre,post,net,layout = build(device)
    plan = read(STAGE/'configs/cal_split.json')['cal_audit']
    all_rows = []
    results = []
    for f in sorted((STAGE/'data/planner_audit').glob('*.json')):
        offset = int(f.stem)
        rows = [(len(all_rows)+i,dict(r,archive_file=f.name,archive_row=j))
                for i,(j,r) in enumerate((j,r) for j,r in enumerate(read(f)['rows']) if r['horizon'] in (1,3,5))]
        all_rows.extend(r for _,r in rows)
        block = replay(pre,post,net,layout,plan[offset:offset+16],offset,rows)
        results.extend(block)
        print(f.name,'candidates',len(block),'max score error',max(max(max(e) for e in a['score_errors'].values()) for a in block),
              'outcome mismatches',sum(not a['outcome_match'] for a in block),flush=True)
    counts = {h:sum(r['horizon']==h for r in all_rows) for h in (1,3,5)}
    assert counts=={1:548,3:571,5:574} and len({r['scenario_id'] for r in all_rows})==48
    results.sort(key=lambda a:a['index'])
    assert [r['index'] for r in results]==list(range(len(all_rows)))
    keys = ('index','z0','actor0','real','real_valid','action_real','pred','label_error','outcome_match')
    np.savez_compressed(dest/'replayed_candidate_tensors.npz',**{k:np.stack([a[k] for a in results]) for k in keys})
    write(dest/'replayed_candidate_index.json',all_rows)
    checks = []
    by_score = defaultdict(list)
    for a,r in zip(results,all_rows,strict=True):
        for name,error in a['score_errors'].items():
            by_score[f"{r['horizon']}/{name}"].append(error)
        checks.append(dict(index=a['index'],score_errors=a['score_errors']))
    write(dest/'replay_alignment.json',dict(device=str(device),counts=counts,threshold=.0001,
          maximum={k:np.max(v,axis=0).tolist() for k,v in by_score.items()},
          ninety_ninth={k:np.percentile(v,99,axis=0).tolist() for k,v in by_score.items()},
          max_outcome_label_error=np.max([a['label_error'] for a in results],axis=0).tolist(),
          outcome_mismatch_indices=[a['index'] for a in results if not a['outcome_match']],raw=checks))


if __name__=='__main__':
    main()
