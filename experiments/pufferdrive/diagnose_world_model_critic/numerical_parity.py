"""Separate batch shape, floating-point precision, and elite-selection effects with matched randomness."""

from unittest.mock import patch
import numpy as np
import torch
from diagnostic_common import MODELS, RAW, config, get_agent, read, trajectories, write
from planner_trace import RandomTape


@torch.inference_mode()
def probe(agent, x, first, previous, seed, precision):
    torch.set_float32_matmul_precision(precision)
    tape = RandomTape()
    estimate = agent._estimate_value
    bv = []
    ba = []

    def batch_record(z, a, task):
        v = estimate(z, a, task)
        bv.append(v[..., 0])
        ba.append(a[0])
        return v

    torch.manual_seed(seed)
    with tape.context(), patch.object(agent, "_estimate_value", batch_record):
        batch_action, _ = agent._plan_batch(x, torch.as_tensor(first, device=x.device), previous, True)
    output = []
    for i in range(len(x)):
        agent._prev_mean.copy_(previous[:, i])
        sv = []
        sa = []

        def scalar_record(z, a, task):
            v = estimate(z, a, task)
            sv.append(v[:, 0].clone())
            sa.append(a[0].clone())
            return v

        with tape.context(i), patch.object(agent, "_estimate_value", scalar_record):
            single = agent._plan(x[i : i + 1], bool(first[i]), True, None)
        first_value = (bv[0][i] - sv[0]).abs()
        btop = set(bv[0][i].topk(agent.cfg.num_elites).indices.tolist())
        stop = set(sv[0].topk(agent.cfg.num_elites).indices.tolist())
        t0 = bool(first[i])
        # Direct B=1 batch calculation with the original RNG vs the unmodified scalar path.
        torch.manual_seed(seed + 1000 + i)
        a1, _ = agent._plan_batch(
            x[i : i + 1], torch.as_tensor([t0], device=x.device), previous[:, i : i + 1], True
        )
        torch.manual_seed(seed + 1000 + i)
        agent._prev_mean.copy_(previous[:, i])
        s1 = agent._plan(x[i : i + 1], t0, True, None)
        output.append(
            dict(
                precision=precision,
                first_noise_action_maxdiff=float(
                    (ba[0][i, agent.cfg.num_pi_trajs :] - sa[0][agent.cfg.num_pi_trajs :]).abs().max()
                ),
                first_prior_action_maxdiff=float(
                    (ba[0][i, : agent.cfg.num_pi_trajs] - sa[0][: agent.cfg.num_pi_trajs]).abs().max()
                ),
                first_score_mae=float(first_value.mean()),
                first_score_maxdiff=float(first_value.max()),
                first_elite_overlap=len(btop & stop) / agent.cfg.num_elites,
                selected_delta=float((batch_action[i] - single).abs().max()),
                batch1_delta=float((a1[0] - s1).abs().max()),
            )
        )
    return output


if __name__ == "__main__":
    anchors = read(RAW / "shared-states.json")
    ds = {m: trajectories(m) for m in MODELS}
    for model in MODELS:
        cfg = config(model, False)
        agent = get_agent(model, False)
        out = []
        for start in (0, 16):
            group = anchors[start : start + 16]
            x = torch.as_tensor(
                np.stack([ds[a["source"]][a["map_id"]]["obs"][a["t"]] for a in group]), device=agent.device
            )
            first = np.array([a["t"] == 0 for a in group])
            p = RAW / model / f"planner-{start:03d}.npz"
            # Only the saved checkpoint, fixed anchor and common warm-start are needed.
            previous = torch.as_tensor(np.load(p)["warm_start"], device=agent.device)
            for precision in ("high", "highest"):
                rows = probe(agent, x, first, previous, 701124 + start * 100, precision)
                out.extend(dict(state_id=a["state_id"], **r) for a, r in zip(group, rows))
        write(RAW / model / "numerical-parity.json", out)
        print(model, "finished numerical parity", flush=True)
