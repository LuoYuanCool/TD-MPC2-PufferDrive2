"""Experiment-local entry points into the fixed native environment and learner."""
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

A = Path(__file__).resolve().parent
PPR = A.parent / "ppr_v1"
sys.path.insert(0, str(PPR))
from settings import BASE, NATIVE, IDS, OFFLINE, atomic_json, atomic_csv, torch, np
from mixed_env import rng_copy
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from omegaconf import OmegaConf
from trainer.pufferdrive import BatchedTDMPC2, atomic_save, write_jsonl
import validation

def config(root, *, ppr=False):
    source = read(PPR/"configs/resolved.json")["tdmpc2"] if ppr else BASE
    return cfg_to_dataclass(OmegaConf.create(dict(source,work_dir=str(root),drive_output=str(root))))

def initialize():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    set_seed(BASE["seed"])

def read(path):
    return json.loads(path.read_text())

def load(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=False)

def rng_state():
    return {"torch_rng":torch.get_rng_state(), "cuda_rng":torch.cuda.get_rng_state(),
            "numpy_rng":np.random.get_state(), "python_rng":random.getstate(), "libc":rng_copy()}

def restore_rng(s):
    torch.set_rng_state(s["torch_rng"])
    torch.cuda.set_rng_state(s["cuda_rng"])
    np.random.set_state(s["numpy_rng"])
    random.setstate(s["python_rng"])
    rng_copy(s["libc"])

def evaluate(root, agent, cfg, network, label, axis, value, statistics):
    dest = root/"evaluations"/(label+".json")
    if dest.exists():
        return read(dest)["metrics"]
    atomic_json(root/"configs/validation-map-ids.json",IDS)
    saved = rng_state()
    try:
        with patch.object(validation,"ROOT",root), patch.object(validation,"validation_path",lambda _: dest), \
             patch.object(validation,"ensure_curve",lambda: None), patch.object(agent.cfg,"mpc",statistics=="MPPI"):
            validation.evaluate(agent,cfg,network,value)
    finally:
        restore_rng(saved)
    out=read(dest)
    out.pop("ego_steps")
    out.update({axis:value,"policy":statistics})
    if axis=="offline_updates":out.update(training_ego_steps=100000,cumulative_updates=100000+value)
    if out["evaluation_seed"]!=BASE["drive_eval_seed"] or [r["map_id"] for r in out["scenarios"]]!=IDS:
        raise RuntimeError("Native validation protocol differs")
    if out["metrics"]["outside_scenarios"]!=224:raise RuntimeError("Unexpected outside population")
    atomic_json(dest,out)
    return out["metrics"]

def state_dict(agent):
    return dict(model=agent.model.state_dict(),optimizer=agent.optim.state_dict(),
                policy_optimizer=agent.pi_optim.state_dict(),scale=agent.scale.state_dict())

def restore_agent(agent,s):
    agent.load(s)
    for k,instance in (("optimizer",agent.optim),("policy_optimizer",agent.pi_optim),("scale",agent.scale)):
        if k in s:instance.load_state_dict(s[k])

