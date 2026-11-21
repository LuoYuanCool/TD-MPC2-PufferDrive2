"""Observe the actual eager batch planner; replay its random variates in the upstream scalar planner."""

from contextlib import ExitStack
from unittest.mock import patch
import torch
from common import math as tdmath


class RandomTape:
    def __init__(self):
        self.groups = {name: [] for name in ("noise", "normal", "heads", "gumbel")}

    def context(self, lane=None):
        stack = ExitStack()
        counters = dict.fromkeys(self.groups, 0)

        def get(key, draw):
            if lane is None:
                value = draw()
                self.groups[key].append(value)
                return value
            i = counters[key]
            counters[key] += 1
            value = self.groups[key][i]
            if key == "heads":
                return value
            return value[:, lane] if key == "noise" else value[lane]

        orig_noise, orig_normal, orig_perm = torch.randn, torch.randn_like, torch.randperm
        stack.enter_context(
            patch.object(torch, "randn", lambda *a, **kw: get("noise", lambda: orig_noise(*a, **kw)))
        )
        stack.enter_context(
            patch.object(torch, "randn_like", lambda *a, **kw: get("normal", lambda: orig_normal(*a, **kw)))
        )
        stack.enter_context(
            patch.object(torch, "randperm", lambda *a, **kw: get("heads", lambda: orig_perm(*a, **kw)))
        )

        def gumbel(p, temperature=1.0, dim=0):
            g = get(
                "gumbel",
                lambda: (
                    -torch.empty_like(p, memory_format=torch.legacy_contiguous_format).exponential_().log()
                ),
            )
            result = ((p.log() + g) / temperature).softmax(dim).argmax(-1)
            if lane is None:
                self.chosen = result
            return result

        stack.enter_context(patch.object(tdmath, "gumbel_softmax_sample", gumbel))
        return stack


@torch.no_grad()
def scores(agent, z, seq, eps, pair):
    """Score H actions with a shared terminal Gaussian draw and the actual two Q heads."""
    cfg, model = agent.cfg, agent.model
    survive = torch.ones_like(z[..., :1])
    cumulative = torch.zeros_like(survive)
    for j, act in enumerate(seq):
        r = tdmath.two_hot_inv(model.reward(z, act, None), cfg)
        cumulative += agent.discount**j * survive * r
        z = model.next(z, act, None)
        survive *= model.termination(z, None) <= 0.5
    a, q = terminal_q(agent, z, eps, pair)
    boot = agent.discount**cfg.horizon * survive * q
    return cumulative, q, survive, boot, cumulative + boot, a


def terminal_q(agent, z, eps, pair):
    mean, raw_std = agent.model._pi(z).chunk(2, dim=-1)
    log_std = tdmath.log_std(raw_std, agent.model.log_std_min, agent.model.log_std_dif)
    a = torch.tanh(mean + eps * log_std.exp())
    q = tdmath.two_hot_inv(agent.model.Q(z, a, None, return_type="all"), agent.cfg).squeeze(-1)
    # pair can be common for the batch or different per lane
    if pair.ndim == 1:
        val = q[pair].mean(0)
    else:
        val = q.T.gather(1, pair).mean(1)
    return a, val.unsqueeze(-1)


@torch.no_grad()
def trace(agent, obs, first, previous, seed):
    x = torch.as_tensor(obs, device=agent.device)
    first_tensor = torch.as_tensor(first, device=agent.device)
    tape = RandomTape()
    actions, values, raw_q, termination_probs = [], [], [], []
    estimate, fn_q = agent._estimate_value, agent.model.Q

    def record_value(z, a, task):
        v = estimate(z, a, task)
        values.append(v.squeeze(-1))
        actions.append(a)
        return v

    def record_q(*args, **kwargs):
        q = fn_q(*args, **kwargs)
        raw_q.append(q.squeeze(-1))
        return q

    fn_term = agent.model.termination

    def record_term(*args, **kwargs):
        result = fn_term(*args, **kwargs)
        termination_probs.append(result.squeeze(-1))
        return result

    torch.manual_seed(seed)
    with (
        tape.context(),
        patch.object(agent, "_estimate_value", record_value),
        patch.object(agent.model, "Q", record_q),
        patch.object(agent.model, "termination", record_term),
    ):
        chosen, new_mean = agent._plan_batch(x, first_tensor, previous, True)
    cfg = agent.cfg
    val = values[-1]
    elite = val.nan_to_num(0).topk(cfg.num_elites, dim=1).indices
    lanes = torch.arange(len(obs), device=x.device)
    idx = elite[lanes, tape.chosen]
    best = elite[:, 0]
    seq = actions[-1][:, lanes, idx]
    assert torch.equal(seq[0], chosen)
    pair = tape.groups["heads"][-1][:2]
    eps = tape.groups["normal"][-1][lanes, idx]
    currents = agent.model.encode(x, None)
    h_reward, terminal, survival, boot, score, _ = scores(agent, currents, seq, eps, pair)
    # Re-evaluation in smaller GEMMs can introduce roundoff. Preserve the exact original total and Q.
    score_error = (score[:, 0] - val[lanes, idx]).abs()
    exact_q = raw_q[-1][lanes, idx]
    exact_survive = torch.stack(termination_probs[-cfg.horizon :])[:, lanes, idx].amax(0) <= 0.5
    exact_boot = agent.discount**cfg.horizon * exact_survive * exact_q
    actual_pred_r = val[lanes, idx] - exact_boot

    scalar = []
    for i in range(len(obs)):
        agent._prev_mean.copy_(previous[:, i])
        with tape.context(i):
            result = agent._plan(x[i : i + 1], t0=bool(first[i]), eval_mode=True, task=None)
        scalar.append(result.clone())
    cpu = lambda t: t.detach().cpu().numpy()
    return dict(
        chosen=cpu(chosen),
        actor=cpu(agent.model.pi(currents, None)[1]["mean"]),
        scalar=cpu(torch.stack(scalar)),
        mean=new_mean.clone(),
        seq=cpu(seq.transpose(0, 1)),
        best_seq=cpu(actions[-1][:, lanes, best].transpose(0, 1)),
        pair=cpu(pair),
        eps=cpu(eps),
        exact_q=cpu(exact_q),
        exact_score=cpu(val[lanes, idx]),
        exact_reward=cpu(actual_pred_r),
        exact_boot=cpu(exact_boot),
        survive=cpu(exact_survive),
        reconstruct_error=cpu(score_error),
        elite_rank=cpu(tape.chosen + 1),
        selected_idx=cpu(idx),
        bank=cpu(torch.stack([a[0] for a in actions], dim=1)),
        bank_value=cpu(torch.stack(values, dim=1)),
        final_elites=cpu(elite),
        best_score=cpu(val[lanes, best]),
    )
