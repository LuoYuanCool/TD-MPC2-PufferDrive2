"""Re-evaluate saved native-reward weights on DDR-v1's exact validation protocol."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tdmpc2"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".inductor-cache"))
os.environ.setdefault("TORCHDYNAMO_INLINE_INBUILT_NN_MODULES", "1")
os.environ.setdefault("LAZY_LEGACY_OP", "0")

import torch
from omegaconf import OmegaConf
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from trainer.pufferdrive import BatchedTDMPC2, evaluate_agent, validation_ids
from trainer.pufferdrive_reward_log import write_validation


def main():
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    config = json.loads((HERE / "configs/tdmpc2-seed-1.json").read_text())
    cfg = cfg_to_dataclass(OmegaConf.create(config))
    original = HERE.parent / "migration_fixed/h3-10000000-steps"
    ids = validation_ids(cfg)
    assert ids == json.loads((original / "configs/validation-map-ids.json").read_text())
    archived = json.loads((original / "configs/tdmpc2-seed-1.json").read_text())
    changed = {k for k in archived if archived[k] != config.get(k)}
    if changed - {"drive_output", "work_dir"}:
        raise ValueError(f"Native baseline config mismatch in {changed}")
    set_seed(cfg.seed)
    agent = BatchedTDMPC2(cfg, cfg.drive_envs)
    checkpoints = original / "checkpoints/tdmpc2-seed-1"
    for step in cfg.drive_eval_steps:
        dest = HERE / "evaluations" / f"native-step-{step:08d}.json"
        source = checkpoints / ("final.pt" if step == cfg.steps else f"step-{step:08d}.pt")
        if not source.exists():
            if step == cfg.steps:
                raise FileNotFoundError(source)
            print(f"No archived native-weight checkpoint at {step:,}", flush=True)
            continue
        if dest.exists():
            continue
        payload = torch.load(source, map_location="cpu", weights_only=False)
        assert payload["step"] == step
        agent.load(payload)
        # Only observations enter the policy. Collect native metrics at all checkpoints
        # and also read DDR contributions for matched driving behaviour.
        rows = evaluate_agent(agent, cfg, ids, record_actions=step == cfg.steps)
        assert len(rows) == len(ids) and {r["map_id"] for r in rows} == set(ids)
        write_validation(dest, step, rows, "native-trained-evaluated-with-both-rewards")
        print(
            f"Native trained {step:,}: {len(rows)} fixed maps, {sum(r['success'] for r in rows):g} arrivals",
            flush=True,
        )


if __name__ == "__main__":
    main()
