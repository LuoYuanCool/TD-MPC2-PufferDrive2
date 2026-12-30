"""Pilot12 objective checks. No simulator, optimization or checkpoint writes."""
from pathlib import Path
import torch
from tensordict import TensorDict
from model11 import Learner, cv12_model, load_model
from C_v11.imagination import integrate, masked_mean
from C_v11.readout import OnlineReadout
from learner12 import Learner12, integrate12


def synthetic():
    # Clean, already unsafe, deadline after one step. Include gradients via survival.
    clean = torch.tensor([[1.], [0.], [1.]])
    start = torch.ones_like(clean, dtype=torch.bool)
    r = torch.ones(3, 3, 1, requires_grad=True)
    e = torch.tensor([.65, .15, .15, .05]).repeat(3, 3, 1).requires_grad_()
    q = torch.full_like(clean, 2., requires_grad=True)
    alive = torch.ones_like(r, dtype=torch.bool)
    alive[:, 2] = False
    args = list(zip(r, e, alive)), start, clean, lambda: (q, .4, .2)
    d0, t0, p0 = integrate(*args)
    end = .95**3 * q * ((e[..., :1] + e[..., 2:3]) * alive).prod(0)
    td = e[0, :, 1:2] + e[0, :, :1] * (e[1, :, 1:2] + e[1, :, :1] * (
        e[2, :, 1:2] + e[2, :, :1] * .4)) * alive[0]
    for group in 'ABCD':
        d, t, p = integrate12(*args, group)
        task = td * clean if group == 'D' else t0
        torch.testing.assert_close((d, t, p), (d0, task, p0))
        drive = {'B': (1 - .5 * clean) * d0, 'C': d0 - .5 * end}.get(group, d0)
        def grad(x):
            return torch.autograd.grad(x.sum(), (r, e, q), retain_graph=True)
        torch.testing.assert_close(grad(d + t + p), grad(drive + task + p0))
    print('CPU H3 forward and gradient checks passed')


def real():
    runs = Path(__file__).resolve().parents[1] / 'pilot_11/runs'
    ag, ck = load_model(runs / 's1/A/checkpoints/step-00200000.pt')
    spec = ck['spec']
    rd = OnlineReadout(ck['readout'], ag.device)
    rep = torch.load(runs / 'smoke/s1/A/checkpoints/resume.pt', weights_only=False,
                     mmap=True, map_location='cpu')['replay']
    offsets = [s + (n - 4) // 2 for s, n in rep['spans'] if n >= 4][:256]
    ix = torch.arange(4)[:, None] + torch.tensor(offsets)
    td = TensorDict({k: v[ix] for k, v in rep['fields'].items()}, batch_size=ix.shape)
    replay = cv12_model.Replay(ag.cfg, spec['recent_replay_rows'], 90, spec['mode'], device='cpu')
    obs, _, _, pk, _ = replay._prepare_batch(td)
    pk = pk.to(ag.device)
    clean = torch.cat([pk[..., 5:6], pk[-1:, :, 8:9]])
    with torch.no_grad():
        z = ag.model.encode(obs.to(ag.device), None)
    ag.model.train()
    ag.model.target_task_values.eval()
    ag.model.target_cost_values.eval()
    for group in ('ref', 'A', 'B', 'C', 'D'):
        cls = Learner if group == 'ref' else Learner12
        learner = cls(ag, ck['calibration'], dict(spec, group=group), rd)
        torch.cuda.set_rng_state(ck['learner']['imagination_rng'], ag.device)
        (loss, risk), _, (d, t, p), local, _ = learner.objectives(z, pk, update_scale=False)
        valid, _, _, _, goal, ps = local
        gr, gp = (cv12_model.vec(x, learner.pi_params) for x in (loss, risk))
        assert all(torch.isfinite(x).all() for x in (loss, risk, d, t, p, gr, gp))
        assert gr.norm() > 0 and gp.norm() > 0
        if group == 'ref':
            d0, t0, p0, l0, r0, g0, safety = d, t, p, loss, risk, gr, gp
            clean_loss = -(masked_mean(ag.scale(clean * d), valid, (1, 2)) * learner._rho_pi).mean()
            gb = gr - .5 * cv12_model.vec(clean_loss, learner.pi_params)
            continue
        torch.testing.assert_close((d, p, risk, gp), (d0, p0, r0, safety))
        if group == 'D':
            torch.testing.assert_close(goal, clean * pk[:1, :, 6:7] * ps)
            assert (t >= t0 - 1e-6).all() and (t > t0 + 1e-5).any() and t.max() <= 1.00001
        else:
            torch.testing.assert_close((t, loss), (t0, l0))
        if group in 'AB':
            torch.testing.assert_close(gr, g0 if group == 'A' else gb, rtol=2e-4, atol=2e-6)
        if group != 'A':
            assert (gr - g0).norm() > 0
        print(group, 'reward grad', float(gr.norm()), 'risk grad', float(gp.norm()),
              'reward grad delta', float((gr - g0).norm()), 'task mean', float(t.mean()))


if __name__ == '__main__':
    synthetic()
    real()
