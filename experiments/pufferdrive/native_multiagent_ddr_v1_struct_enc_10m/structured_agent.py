"""Single-frame P1 feature extractor at the TD-MPC2 encoder interface."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
FLAT = ROOT.parent / "native_multiagent_ddr_v1"
sys.path.insert(0, str(FLAT))
from native_reward_env import DenseBatch, PARAMS
from offline_common import (BatchedTDMPC2, OmegaConf, atomic_json, cfg_to_dataclass,
                            initialize, load, read, torch)
from common import init, layers
from mixed_env import NATIVE_CONFIG, continuous_ppo
from gymnasium.spaces import Box
import numpy as np

MILESTONES = (500_000, 1_000_000, 2_000_000, 5_000_000, 8_000_000, 10_000_000)
FULL_STEPS = {2_000_000, 5_000_000, 8_000_000, 10_000_000}
CK = ROOT / "checkpoints"
RESUME = CK / "resume.pt"
VERSION = "native-ddr-v1-p1-structured-encoder-10m-v1"
SOURCE = FLAT / "configs" / "extension.json"
LAYOUT_FIELDS = ("ego_features", "max_partner_objects", "partner_features",
                 "max_road_objects", "road_features")


def configuration():
    baseline = read(SOURCE)
    parameters = read(PARAMS)
    if parameters != baseline["original_ddr_parameters"] or len(parameters) != 29:
        raise ValueError("The DDR parameters differ from the original run")
    values = dict(baseline["tdmpc2"], work_dir=str(ROOT), drive_output=str(ROOT),
                  drive_eval_steps=list(MILESTONES))
    return cfg_to_dataclass(OmegaConf.create(values)), values


def layout_of(driver):
    return dict(**{name: int(getattr(driver, name)) for name in LAYOUT_FIELDS},
                obs_dim=int(driver.single_observation_space.shape[0]),
                action_dim=int(driver.single_action_space.shape[0]))


def layout_for_loading(spec):
    # Only official Drive's static tensor layout is needed to construct the encoder.
    return SimpleNamespace(**{k: spec[k] for k in LAYOUT_FIELDS},
                           single_observation_space=Box(-np.inf, np.inf, (spec["obs_dim"],), np.float32),
                           single_action_space=Box(-1, 1, (spec["action_dim"],), np.float32))


class StructuredStateEncoder(continuous_ppo.TanhDrive):
    """Inherit the exact P1 encode_observations including slicing, pooling and fusion."""

    def __init__(self, driver, projection):
        super().__init__(driver, **NATIVE_CONFIG["policy"])
        del self.actor, self.value_fn, self.log_std
        # Apply native TD-MPC2 initialization to new linear layers. The original
        # freshly initialized TD latent projection already has its native initializer.
        self.apply(init.weight_init)
        self.projection = projection

    def forward(self, obs):
        leading = obs.shape[:-1]
        embedding = self.encode_observations(obs.reshape(-1, obs.shape[-1]))
        return self.projection(embedding).reshape(*leading, self.projection.out_features)


def make_agent(cfg, driver, *, training):
    agent = BatchedTDMPC2(cfg, cfg.drive_envs)
    flat = agent.model._encoder["state"]
    projection = flat[-1]
    if (not isinstance(projection, layers.NormedLinear) or
            not isinstance(projection.act, layers.SimNorm) or
            (projection.in_features, projection.out_features, projection.act.dim) != (256, 512, 8)):
        raise ValueError("Unexpected native latent projection")
    # Preserve the baseline random initialization of all downstream weights and
    # the RNG states used for Replay, exploration and MPPI.
    with torch.random.fork_rng(devices=[]):
        encoder = StructuredStateEncoder(driver, projection).to(agent.device)
    agent.model._encoder["state"] = encoder
    group = agent.optim.param_groups[0]
    if agent.optim.state or {id(p) for p in group["params"]} != {id(p) for p in flat.parameters()}:
        raise RuntimeError("Expected a fresh native encoder Adam parameter group")
    group["params"] = list(encoder.parameters())
    ids = [id(p) for opt in (agent.optim, agent.pi_optim)
           for g in opt.param_groups for p in g["params"]]
    trainable = {id(p) for p in agent.model._encoder.parameters() if p.requires_grad}
    if (len(set(ids)) != len(ids) or trainable != {id(p) for p in group["params"]}
            or group["lr"] != cfg.lr * cfg.enc_lr_scale):
        raise RuntimeError("Duplicate, omitted or incorrectly scaled encoder parameters")
    agent.model.eval()
    if training:
        # Only planner graph capture is disabled; keep the native captured Adam/update.
        agent.batch_plan = torch.compile(agent._plan_batch, options={"triton.cudagraphs": False})
    return agent


@torch.no_grad()
def check_shapes(agent, cfg, native_obs):
    enc = agent.model._encoder["state"]
    base = torch.as_tensor(native_obs, device=agent.device)
    three_d = base.repeat(cfg.horizon + 1, (cfg.batch_size + len(base)-1)//len(base), 1)[:, :cfg.batch_size]
    result = {}
    for label, obs in (("2d", base), ("3d", three_d)):
        shapes = {"input": list(obs.shape)}
        lead = list(obs.shape[:-1])

        def before_fusion(module, inputs):
            # Official ordering in the actual concatenated tensor after entity pooling.
            ego, road, partner = inputs[0].split(64, dim=-1)
            for name, block in (("ego", ego), ("road", road), ("other_vehicles", partner)):
                shapes[name] = lead + [block.shape[-1]]

        def before_projection(module, inputs):
            shapes["fused"] = lead + [inputs[0].shape[-1]]

        with enc.shared_embedding.register_forward_pre_hook(before_fusion), enc.projection.register_forward_pre_hook(before_projection):
            z = agent.model.encode(obs, None)
        shapes["latent"] = list(z.shape)
        if (any(shapes[name] != lead+[64] for name in ("ego", "road", "other_vehicles"))
                or shapes["fused"] != lead+[256] or list(z.shape) != lead+[512]
                or not torch.allclose(z.reshape(-1, 8).sum(-1), torch.ones_like(z.reshape(-1, 8)[:,0]), atol=2e-6)):
            raise ValueError(f"Structured encoder shapes or SimNorm differ: {shapes}")
        result[label] = shapes
    result.update(encoder_parameters=sum(p.numel() for p in enc.parameters()),
                  adam_encoder_parameters=sum(p.numel() for p in agent.optim.param_groups[0]["params"]),
                  encoder_lr=agent.optim.param_groups[0]["lr"], enc_lr_scale=cfg.enc_lr_scale,
                  native_grad_clip_norm=cfg.grad_clip_norm)
    return result
