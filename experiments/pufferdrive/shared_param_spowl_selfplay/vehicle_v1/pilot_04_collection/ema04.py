"""FP32 inference-only moving average of the two live policy modules."""
import torch
from pathlib import Path
from time import perf_counter

START, HALF = 330000, 2000
BETA = 2.0 ** (-1.0 / HALF)
EXPERIMENT = 'vehicle_v1/pilot_04_collection'


def live(model):
    params = {}
    for prefix, module in (('_encoder.state',model._encoder['state']),('_pi',model._pi)):
        for name,p in module.named_parameters(prefix=prefix):
            if p.requires_grad and p.is_floating_point():
                assert name not in params
                params[name] = p
    for prefix in ('_encoder.state.physical.', '_encoder.state.behavior.', '_pi.'):
        assert any(k.startswith(prefix) for k in params), prefix
    assert len(set(map(id,params.values()))) == len(params)
    return params


class Average:
    def __init__(self, state, restored):
        self.group = state.route
        self.online = live(state.ag.model)
        expected = state.imported['parameters']
        assert set(self.online) == set(expected['model.0']+expected['actor.0'])
        self.names = list(self.online)
        self.step, self.count, self.shadow = state.updates, 0, None
        self.seconds = self.io_seconds = 0.
        self.events = []
        self.modules = {}
        for prefix, module in (('_encoder.state',state.ag.model._encoder['state']),('_pi',state.ag.model._pi)):
            sizes = {k:p.numel() for k,p in self.online.items() if k.startswith(prefix+'.')}
            self.modules[prefix] = dict(module=type(module).__qualname__, parameters=sizes,
                                         count=sum(sizes.values()))
            print(self.group, 'EMA TRACKING',prefix,self.modules[prefix],flush=True)
        if restored is not None:
            for k,v in self.identity().items():
                assert restored[k] == v, (k,v)
            self.seconds, self.io_seconds = restored['seconds'],restored['io_seconds']
            self.count = restored['ema_count']
            if self.step>=START:
                self.shadow = {k:v.to(self.online[k].device,copy=True) for k,v in restored['shadow'].items()}
                self.validate()
            else:
                assert self.count==0 and restored['shadow'] is None
        elif self.step==START:
            self.initialize()
        else:
            assert self.step < START

    def identity(self):
        return dict(group=self.group,experiment=EXPERIMENT,start=START,half_life=HALF,beta=BETA,
                    step=self.step,keys=self.names)

    def validate(self):
        assert self.count == self.step-START and list(self.shadow)==self.names
        for k,p in self.online.items():
            t=self.shadow[k]
            assert p.shape == t.shape and t.device==p.device and t.dtype==torch.float32
            assert not t.requires_grad and p.data_ptr()!=t.data_ptr()
            assert torch.isfinite(t).all()

    @torch.no_grad()
    def initialize(self):
        assert self.shadow is None and self.step==START and self.count==0
        self.shadow={k:p.detach().float().clone() for k,p in self.online.items()}
        self.validate()

    @torch.no_grad()
    def updated(self, step):
        assert step == self.step+1
        self.step=step
        if step<START:
            assert self.shadow is None and self.count==0
        elif step==START:
            self.initialize()
        else:
            assert self.shadow is not None and self.count==step-START-1
            start,end=torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            torch._foreach_lerp_(list(self.shadow.values()),[p.detach().float() for p in self.online.values()],1.-BETA)
            end.record()
            self.events.append((start,end))
            self.count+=1
            if len(self.events)>=256:
                self.flush()

    def flush(self):
        if self.events:
            self.events[-1][1].synchronize()
            self.seconds+=sum(a.elapsed_time(b) for a,b in self.events)*.001
            self.events.clear()

    def pack(self):
        self.flush()
        return dict(**self.identity(),shadow=self.shadow,ema_count=self.count,seconds=self.seconds,
                    io_seconds=self.io_seconds)

    def save(self, state):
        """Only a sidecar. Never assign shadow tensors into a learner."""
        from train02 import base,check_equal
        t=perf_counter()
        assert self.step==state.updates
        self.validate()
        path=state.out/'checkpoints'/f'ema-{self.step:08d}.pt'
        packed=self.pack()
        if path.exists():
            previous=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
            for k in (*self.identity(),'ema_count','shadow'):
                check_equal(previous[k],packed[k],k)
        else:
            base.atomic_torch_save(packed,path)
        if self.step==START:
            # Keep exactly the same real observations for raw/EMA checks throughout this branch.
            env=state.env
            obs=torch.as_tensor(env.actor_observations()[env.active_mask.astype(bool)]).detach().cpu().clone()
            assert obs.ndim==2 and obs.shape[-1]==1126 and len(obs)>0 and torch.isfinite(obs).all()
            obs_path=path.with_name('obs-00330000.pt')
            if obs_path.exists():
                check_equal(torch.load(obs_path,map_location='cpu',weights_only=True),obs,'observations')
            else:
                base.atomic_torch_save(obs,obs_path)
        self.io_seconds+=perf_counter()-t
