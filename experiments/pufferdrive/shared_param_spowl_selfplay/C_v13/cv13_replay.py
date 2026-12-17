"""C_v13 first-life eligibility and vehicle feedback from an empty replay."""
from collections import deque
from types import SimpleNamespace

import torch
from C_v9.cv9_model import cv4, options
from C_v9.cv9_replay import Replay as V9Replay, V8Replay, Collector
from common_sp import WARMUP_WORLD_STEPS

B_P = 154 / 2048
START = cv4.SAFETY_START
WINDOW = options["pid_vehicles"]
assert (START, cv4.SAFETY_FULL, cv4.BUDGET_END, WINDOW, WARMUP_WORLD_STEPS) == (
    100_000, 500_000, 5_000_000, 2048, 10_000)


class Replay(V9Replay):
    """The V7 eligibility test controls *both* V9 queues and the PID inputs."""

    def add(self, td):
        t = td["collection_world_step"]
        qualified = int(t[0]) >= WARMUP_WORLD_STEPS
        prior = len(self.queue)
        assert prior == len(self.full)
        if not qualified:
            # V8 -> V7 stores the trajectory, increments the appropriate exclusion
            # count, and skips outcome supervision. Do not call V9's unconditional add.
            V8Replay.add(self, td)
            assert len(self.queue) == prior
            return
        assert int(t[1]) > WARMUP_WORLD_STEPS
        super().add(td)
        assert len(self.queue) == len(self.full) == prior + 1
        assert self.counts["formal"] == self.mc["completed"]
        # Replay's monotone episode number is also the identity in episodes.jsonl.
        # Stamp both entries at append time, then strip only on verified consumption.
        uid = self.num_eps - 1
        self.queue[-1] = (*self.queue[-1], uid)
        self.full[-1] = (*self.full[-1], uid)
        assert self.pending[-1] == float(self.full[-1][2][0])

    def pop_outcome(self, world_steps, remaining_updates):
        assert len(self.queue) == len(self.full)
        n = (len(self.queue) + remaining_updates - 1) // remaining_updates
        for i in range(n):
            t, s = self.queue[i], self.full[i]
            assert t[-1] == s[-1] and t[-1] > self.mc.get("last_consumed_id", -1)
            assert torch.equal(t[1], s[1][:len(t[1])])
            self.mc["last_consumed_id"] = t[-1]
            self.queue[i], self.full[i] = t[:-1], s[:-1]
        result = super().pop_outcome(world_steps, remaining_updates)
        assert self.counts["vehicles"] == self.mc["vehicles"]
        assert self.mc["completed"] - self.mc["vehicles"] == len(self.queue)
        return result


def _totals():
    return dict(n=0, active=0, sum_lam=0., peak=0., first_active=0, observed=0,
                violations=0, sum_violation=0., sum_excess=0., sum_physical_excess=0.)


def _count(t, v, k):
    t["n"] += 1
    lam = v["lambda_eff"]
    t["active"] += int(lam > 0.)
    if lam > 0. and not t["first_active"]:
        t["first_active"] = k
    t["peak"] = max(lam, t["peak"])
    t["sum_lam"] += lam
    if v["vehicles"]:
        diff = v["violation"]
        t["observed"] += 1
        t["violations"] += int(diff > 0)
        t["sum_violation"] += diff
        t["sum_excess"] += max(0., diff)
        t["sum_physical_excess"] += B_P * max(0., diff)


class VehiclePID:
    """Apply the existing normalized V9 PID once per fresh vector collection.

    The common budget advances on the absolute update clock. lambda_eff,
    feedback_d_k, beta and at refer to the last vehicle refresh.
    """

    def __init__(self, ag, cal, history):
        assert ag.constrain_p and cal["b_P"] == B_P and not history
        self.scale = B_P
        self.use_p = True
        self.window = deque(maxlen=WINDOW)
        self.controller = cv4.base.PIDLagrangianState(1., -1., cv4.BUDGET_END - START + 1)
        self.calibration = None
        self.total, self.post_total = _totals(), _totals()
        self.readings = dict(vehicles=0, refreshes=0, at=0, q_obs=0., p_obs=0., feedback=0.,
                             d_k=1., feedback_d_k=1., ema_cost=1., e=0., I=0., D=0.,
                             lam_k=0., lambda_pid=0., lambda_eff=0., beta=0., nominal_beta=0.,
                             violation=0., window_n=0, pid_refreshes=0)

    @staticmethod
    def budget(k):
        return 1. - .5 * max(0, k - START) / (cv4.BUDGET_END - START)

    def refresh(self, fresh, k):
        if not fresh:
            return
        v = self.readings
        assert k == self.total["n"] + 1 and k > v["at"]
        self.window.extend(fresh)
        q = sum(self.window) / len(self.window)
        p = sum(x > 0 for x in self.window) / len(self.window)
        feedback = p / self.scale
        if k > START:
            assert self.calibration is not None
            state = self.controller.step(feedback, k - START)
            raw, beta = state["lam_k"], cv4.beta(k)
            assert state["d_k"] == self.budget(k)
            state.pop("cost_batch")
            v.update(state)
            v.update(lambda_pid=raw, lambda_eff=raw * beta, lam_k=raw * beta, beta=beta,
                     pid_refreshes=v["pid_refreshes"] + 1)
        v.update(vehicles=v["vehicles"] + len(fresh), refreshes=v["refreshes"] + 1,
                 at=k, q_obs=q, p_obs=p, feedback=feedback, window_n=len(self.window),
                 d_k=self.budget(k), feedback_d_k=self.budget(k),
                 nominal_beta=cv4.beta(k), violation=feedback - self.budget(k))
        fresh.clear()

    def _initialize_feedback(self):
        assert self.calibration is None and len(self.window) == WINDOW
        v, c = self.readings, self.controller
        assert c.c_emp == 1. and c.I == 0. and not c.k_updates
        f = v["feedback"]
        c.ema_cost = c.prev_ema_cost = f
        c.last_e = f - 1.
        v.update(ema_cost=f, e=c.last_e)
        self.calibration = dict(step=START, c_emp=c.c_emp, b_P=B_P, window=WINDOW,
                                incidents=sum(x > 0 for x in self.window), p_obs=v["p_obs"],
                                q_obs=v["q_obs"], feedback=f, ema_cost=f, prev_ema_cost=f,
                                e=c.last_e, I=c.I, last_feedback_at=v["at"], vehicles=v["vehicles"])

    def step(self):
        k = self.total["n"] + 1
        if k == START:
            self._initialize_feedback()
        v = self.readings
        v.update(d_k=self.budget(k), nominal_beta=cv4.beta(k))
        v["violation"] = v["feedback"] - v["d_k"] if v["vehicles"] else 0.
        _count(self.total, v, k)
        if k > START:
            _count(self.post_total, v, k)
        return v

    def state_dict(self):
        return dict(controller=self.controller.state_dict(), readings=self.readings.copy(),
                    window=list(self.window), total=self.total.copy(), post_total=self.post_total.copy(),
                    calibration=self.calibration)

    def load_state_dict(self, state):
        self.controller.load_state_dict(state["controller"])
        self.readings = state["readings"].copy()
        self.window = deque(state["window"], maxlen=WINDOW)
        self.total, self.post_total = state["total"].copy(), state["post_total"].copy()
        self.calibration = state["calibration"]
        assert self.controller.c_emp == 1. and self.readings["window_n"] == len(self.window)
        assert self.post_total["n"] == max(0, self.total["n"] - START)
        assert (self.calibration is not None) == (self.total["n"] >= START)


def short_checks():
    """Disposable CPU replay with warm, crossing, brief and post-incident lives."""
    from tensordict import TensorDict
    cfg = SimpleNamespace(seed=1, horizon=3, buffer_size=128, steps=128,
                          batch_size=4, multitask=False, drive_envs=16)
    rep = Replay(cfg, 64, 90, "fixed_length", device="cpu")

    def append(start, events):
        n = len(events) + 1
        term = torch.zeros(n)
        term[0], term[-1] = float("nan"), 1.
        td = TensorDict(dict(
            obs=torch.zeros(n, 7), condition=torch.ones(n, 3), map_id=torch.ones(n).long(),
            reward=torch.zeros(n), action=torch.ones(n, 2) * rep.num_eps / 10.,
            r_goal=torch.zeros(n), m_i=torch.ones(n), terminated=term,
            truncated=torch.zeros(n).bool(), time_limit=torch.zeros(n).bool(),
            collection_world_step=start + 16 * torch.arange(n),
            task_clock=torch.stack([1. - torch.arange(n) / 90., torch.ones(n)], -1),
            event=torch.tensor([0, *events])), batch_size=(n,))
        rep.add(td)

    append(9952, [0, 0, 0])
    append(9984, [1, 0])
    assert rep.num_eps == 2 and not (rep.full or rep.queue or rep.pending)
    assert rep.counts["warmup"] == rep.counts["crossing"] == 1
    assert rep.sample_updates(1)["event"].shape == (1, 4, 4)
    append(10000, [1, 0, 2])
    append(10016, [0, 0])
    append(10032, [2])
    assert list(y > 0 for y in rep.pending) == [True, False, True]
    first, second = rep.pop_outcome(10048, 2), rep.pop_outcome(10048, 1)
    assert first[0][2].tolist() == [90, 1, 0] and second[0][2].tolist() == [91]
    assert len(first[1][2]) == 5 and len(second[1][2]) == 1
    assert rep.mc["actions"] == 6 and rep.counts["actions"] == 4
    assert rep.pop_outcome(10048, 1) is None and not (rep.queue or rep.full)

    # Exercise the two boundaries without training or iterating 100K times.
    ag = SimpleNamespace(constrain_p=True)
    rates = []
    for hits in (80, 300):
        pid = VehiclePID(ag, {"b_P": B_P}, [])
        pid.total["n"] = START - 2
        pid.refresh([1.] * hits + [0.] * (WINDOW - hits), START-1)
        assert pid.step()["lambda_eff"] == 0. and pid.controller.I == 0.
        assert pid.step()["lambda_eff"] == 0.
        ctl = pid.controller
        assert ctl.ema_cost == ctl.prev_ema_cost == hits/154 and ctl.last_e == hits/154 - 1.
        assert ctl.I == ctl.lam_k == 0. and ctl.c_emp == 1.
        restored = VehiclePID(ag, {"b_P": B_P}, [])
        restored.load_state_dict(pid.state_dict())
        restored.total["n"] = 299999
        restored.refresh([1.], 300000)
        result = restored.step().copy()
        assert result["D"] == 0. and result["beta"] == .5
        held = restored.step()
        assert held["lambda_eff"] == result["lambda_eff"] and restored.readings["pid_refreshes"] == 1
        rates.append(dict(hits=hits, boundary=pid.calibration, budget_300k=result["d_k"] * B_P,
                          beta_300k=result["beta"], lambda_300k=result["lambda_eff"]))
    assert rates[0]["budget_300k"] == rates[1]["budget_300k"]
    return dict(main_episodes=rep.num_eps, excluded_warmup=1, excluded_crossing=1,
                supervised=rep.mc["vehicles"], safety_actions=rep.mc["actions"],
                task_actions=rep.counts["actions"], feedback=rates)
