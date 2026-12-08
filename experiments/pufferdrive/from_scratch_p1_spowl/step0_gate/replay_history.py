"""Replay windows carry real neighboring history without changing native labels."""
import numpy as np
from tensordict import TensorDict
import torch
from spowl_agent import CostReplay
from replay4 import history_np


class HistoryCostReplay(CostReplay):
    extra = ('partner_history','partner_has','prev_action','has_prev')

    def add(self,td):
        missing = set(self.extra)-set(td.keys())
        if missing == set(self.extra):
            return self.add_native(td)
        if missing:
            raise ValueError(f'Native replay episode is missing history fields: {missing}')
        super().add(td)

    def add_native(self,td):
        obs = td['obs'].cpu().numpy()
        action = td['action'].cpu().numpy()
        n = len(td)
        has_predecessor = np.arange(n)>0
        past = np.zeros((n,31,4),np.float32)
        has = np.zeros((n,31),bool)
        past[1:], has[1:] = history_np(obs[:-1],obs[1:],action[1:],has_predecessor[1:])
        previous = np.zeros((n,2),np.float32)
        previous[1:] = action[1:]
        fields = dict(partner_history=past,partner_has=has,prev_action=previous,has_prev=has_predecessor)
        td = td.update({k:torch.from_numpy(v).to(td['obs'].device) for k,v in fields.items()})
        self.add(td)

    def packed_window(self,td):
        obs,action,reward,labels,_ = self._prepare_batch(td)
        data = TensorDict({'obs':obs,'partner_history':td['partner_history'].to(obs.device),
                           'partner_has':td['partner_has'].to(obs.device),
                           'prev_action':td['prev_action'].to(obs.device),
                           'has_prev':td['has_prev'].to(obs.device)},batch_size=obs.shape[:2])
        return data,action,reward,labels
