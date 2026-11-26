"""Use P0's exact training/validation entry points, supplying only the feedforward target policy."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
P0=HERE.parent/"native_multiagent_ppo_ddr_v1_10m"
sys.path.insert(0,str(P0))
import reward_protocol
import train_ddr
import protocol_native as native
import recurrent_ppo
from common import layers
import torch
from torch import nn

ARCHITECTURES={
    "p1":"official three structured 64-d encoders and 192-to-256 embedding, then Linear(256,256) + ReLU; no recurrent state",
    "p2":"unmodified TD-MPC2 state encoder: raw 1121 -> Linear(256)/LayerNorm/Mish -> Linear(512)/LayerNorm/SimNorm(8); direct PPO mean and value heads"
}


def ppo_init(module):
    if isinstance(module,nn.Linear):
        nn.init.orthogonal_(module.weight)
        nn.init.zeros_(module.bias)


class FlatDrive(nn.Module):
    decode_actions=native.continuous_ppo.TanhDrive.decode_actions

    def __init__(self,driver):
        super().__init__()
        cfg=native.read(native.DDR/"configs/resolved.json")["tdmpc2"]
        assert driver.single_observation_space.shape==tuple(cfg["obs_shape"]["state"])
        self.encoder=layers.enc(SimpleNamespace(**cfg),out={})["state"]
        assert len(self.encoder)==2 and self.encoder[0].out_features==256 and self.encoder[1].out_features==512
        assert isinstance(self.encoder[0].act,nn.Mish) and isinstance(self.encoder[1].act,layers.SimNorm)
        width=cfg["latent_dim"]
        cfg_ppo=native.NATIVE_CONFIG["policy"]
        self.actor=nn.Linear(width,2);self.value_fn=nn.Linear(width,1)
        self.min_log_std=cfg_ppo["min_log_std"];self.max_log_std=cfg_ppo["max_log_std"]
        self.log_std=nn.Parameter(torch.full((2,),cfg_ppo["initial_log_std"]))
        self.apply(ppo_init)

    def encode_observations(self,obs):
        return self.encoder(obs)


class FeedForwardTarget(nn.Module):
    # The unchanged P0 collector stores empty (N,0) h/c for this stateless policy.
    hidden_size=0

    def __init__(self,driver,variant):
        super().__init__()
        if variant=="p1":
            # Same fresh initialization as P0 for every retained encoder and head tensor.
            self.policy=native.target_network(driver).policy
            self.feedforward=nn.Sequential(nn.Linear(256,256),nn.ReLU())
            self.feedforward.apply(ppo_init)
        elif variant=="p2":
            self.policy=FlatDrive(driver)
            self.feedforward=nn.Identity()
        else:raise ValueError(variant)

    def forward_eval(self,obs,state=None):
        hidden=self.feedforward(self.policy.encode_observations(obs))
        return self.policy.decode_actions(hidden)


def single_frame_outputs(model,obs,h,c,ends):
    assert h.shape[-1]==c.shape[-1]==0
    distribution,value=model.forward_eval(obs.reshape(-1,obs.shape[-1]))
    return distribution,value.flatten()


def train(root,variant):
    def target(driver):
        return FeedForwardTarget(driver,variant).to(native.DEVICE)
    def spec(env):
        values=reward_protocol.config(env)
        return dict(values,policy_class=ARCHITECTURES[variant],architecture=variant,rnn=None,
                    policy=dict(architecture=ARCHITECTURES[variant],hidden_state_size=0,
                                log_std_init=native.NATIVE_CONFIG["policy"]["initial_log_std"],
                                log_std_min=native.NATIVE_CONFIG["policy"]["min_log_std"],log_std_max=native.NATIVE_CONFIG["policy"]["max_log_std"]),
                    reference_training=str(P0),initializer="PPO orthogonal linear weights, zero biases; learned state-independent log_std")
    with patch.object(reward_protocol,"ROOT",root),patch.object(train_ddr,"ROOT",root), \
         patch.object(train_ddr,"target_network",target),patch.object(train_ddr,"config",spec), \
         patch.object(recurrent_ppo,"recurrent_outputs",single_frame_outputs):
        return train_ddr.main()
