"""C_v4 replay with complete-episode, type-specific accident onset labels for branch C."""
from collections import Counter
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from C_v4.replay import GlobalRecentReplay


def event_starts(raw):
    if raw.ndim != 1 or len(raw) < 2 or raw[0] != 0:
        raise ValueError("Expected a whole first-life episode with an initial zero event placeholder")
    labels = raw.clone()
    labels[1:] = torch.where(raw[1:] != raw[:-1], raw[1:], 0)
    return labels


class BranchReplay(GlobalRecentReplay):
    def __init__(self, cfg, recent_rows, cost_kind, *, device=None):
        super().__init__(cfg, recent_rows=recent_rows, device=device)
        if cost_kind not in ("frame", "event"):
            raise ValueError(f"Unknown accident cost {cost_kind}")
        self.cost_kind = cost_kind
        self.totals = Counter()
        self.episode_histograms = {"frame_cost": Counter(), "event_cost": Counter()}

    def add(self, td):
        # CostReplay and the recent-window empirical budget both read the same event
        # field. Keep the unaltered native classes alongside the training classes.
        td = td.clone(recurse=False)
        native = td["event"]
        starts = event_starts(native)
        td["native_event"] = native
        if self.cost_kind == "event":
            td["event"] = starts
        super().add(td)
        collisions, offroads = int((native == 1).sum()), int((native == 2).sum())
        collision_onsets, offroad_onsets = int((starts == 1).sum()), int((starts == 2).sum())
        self.totals.update(transitions=len(td)-1, episodes=1, collision_frames=collisions, offroad_frames=offroads,
                           collision_events=collision_onsets, offroad_events=offroad_onsets)
        self.episode_histograms["frame_cost"][collisions + offroads] += 1
        self.episode_histograms["event_cost"][collision_onsets + offroad_onsets] += 1

    def save_state(self):
        state = super().save_state()
        state.update(cost_kind=self.cost_kind, cost_totals=dict(self.totals),
                     episode_cost_histograms={k: dict(v) for k, v in self.episode_histograms.items()})
        return state

    def restore(self, state):
        if state["cost_kind"] != self.cost_kind:
            raise ValueError("Checkpoint replay cost semantics differ from this branch")
        super().restore(state)
        self.totals = Counter(state["cost_totals"])
        self.episode_histograms = {k: Counter(v) for k, v in state["episode_cost_histograms"].items()}
