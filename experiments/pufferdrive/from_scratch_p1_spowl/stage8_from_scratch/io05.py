"""Paths, frozen seed-one assets, and atomic output for this run."""
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STEP0 = HERE.parent / "step0_gate"
STAGE8 = HERE
MASTER = STAGE8 / "checkpoints/master_init_seed1.pt"
PROTOCOL = json.loads((HERE.parent / "step0_5_verification/protocol.json").read_text())
sys.path.append(str(HERE.parent / "step0_5_verification"))
sys.path.insert(0, str(STEP0))
import assets


def atomic(path, write, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temp = Path(file.name)
        try:
            write(file)
            file.flush()
            os.fsync(file.fileno())
            if immutable:
                os.link(temp, path)
            else:
                os.replace(temp, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temp.unlink(missing_ok=True)


def dump(name, value, *, immutable=False):
    path = HERE / "reports" / name
    payload = json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    atomic(path, lambda f: f.write(payload.encode()), immutable=immutable)


def seed_one(horizon):
    assets.audit_cache()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(3)
    saved = assets.saved_replay()
    old_seed = assets.SEED
    try:
        assets.SEED = 1
        random.seed(1)
        np.random.seed(1)
        agent = assets.master_agent(saved, horizon)
    finally:
        assets.SEED = old_seed

    if not MASTER.exists():
        state = dict(seed=1, purpose="Untrained immutable v2.2 initialization",
                     model=agent.model.state_dict(), optimizer=agent.optim.state_dict(),
                     pi_optimizer=agent.pi_optim.state_dict(), scale=agent.scale.state_dict(),
                     config=dict(vars(agent.cfg)),
                     native_layout=saved["native_layout"], safe=agent.safe,
                     rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                              torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))
        atomic(MASTER, lambda f: torch.save(state, f), immutable=True)
        MASTER.chmod(0o444)
    initial = torch.load(MASTER, map_location="cpu", weights_only=False)
    assert initial["seed"] == 1 and not initial["optimizer"]["state"] and not initial["pi_optimizer"]["state"]
    agent.model.load_state_dict(initial["model"], strict=True)
    agent.optim.load_state_dict(initial["optimizer"])
    agent.pi_optim.load_state_dict(initial["pi_optimizer"])
    agent.scale.load_state_dict(initial["scale"])
    return agent
