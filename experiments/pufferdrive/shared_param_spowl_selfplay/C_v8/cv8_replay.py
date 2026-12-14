"""Single-use CV7 episode queue. Fixed-reference weighting changes only the loss weights."""
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'C_v6'),str(ROOT.parent)]
from C_v7.cv7_replay import Replay as OutcomeReplay, Collector

L_REF = 831766 / 23130

class Replay(OutcomeReplay):
    def __init__(self, cfg, recent_rows, total_steps, mode, *, device=None):
        # All modes use the same CV7-D trajectory schema and consumption order.
        super().__init__(cfg,recent_rows,total_steps,"D",device=device)
        self.fixed_length = mode == "fixed_length"

    def pop_outcome(self,world_steps,remaining_updates):
        self.joint = None
        if self.queue:
            n=(len(self.queue)+remaining_updates-1)//remaining_updates
            lengths=[len(self.queue[i][2]) for i in range(n)]
            failures=[int(self.queue[i][2][0]) if self.queue[i][2][0]>=90 else -1 for i in range(n)]
        out=super().pop_outcome(world_steps,remaining_updates)
        if out is not None:
            if self.fixed_length:
                out[-1].fill_(1./(n*L_REF))
            self.joint=dict(lengths=lengths,classes=failures,weight_sum=float(out[-1].sum()))
        return out
