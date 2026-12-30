"""Run on the four smoke checkpoints. Check pairing, causal input and learned transitions."""
from pathlib import Path
import torch
from model11 import load_model, predict
from memory11 import K, windows


def check(path):
    ag, ck = load_model(path)
    spec = ck['spec']
    assert ck['gradient_updates'] == 32 and ck['readout_updates'] == 32
    assert ck['training_world_steps'] == 32 and ck['total_world_steps'] == 10032
    assert all(torch.isfinite(p).all() for p in ag.model.parameters() if not p.is_meta)
    # Structured observations contain categorical fields. Use a real uninterrupted life.
    rep = torch.load(path.parent/'resume.pt', weights_only=False, mmap=True, map_location='cpu')['replay']
    start = next(i for i, n in rep['spans'] if n >= 12)
    f = rep['fields']
    x = torch.cat([f[k][start:start+8] for k in ('obs','condition','task_clock')], -1).to(ag.device)
    a = f['action'][start+1:start+9].to(ag.device)
    if spec['gru']:
        packed = windows(x, a)
        changed = a.clone()
        changed[4:] *= -1
        assert torch.equal(packed[:5], windows(x, changed)[:5])
        assert torch.equal(packed[1:, -3:-1], a[:-1])
        assert torch.count_nonzero(packed[0, :-(1126+3)]) == 0
        x = packed
    x = x.detach().requires_grad_()
    z = ag.model.encode(x, None)
    assert z.shape == (8, 544)
    if spec['gru']:
        grad = torch.autograd.grad(z[:, 0].sum(), x)[0].view(8, K, -1)
        assert grad[0, :-1, :-1].count_nonzero() == 0
        assert (grad[-1, :, 1126:1128].norm(dim=-1) > 0).all()
    actions = [u.detach().requires_grad_() for u in torch.randn(3, 8, 2, device=ag.device).tanh()]
    for k in (1, 2, 3):
        nxt = predict(ag, z.detach(), actions[:k])
        assert torch.equal(z[:, 512:543], nxt[:, 512:543])
        torch.testing.assert_close(nxt[:, -1], f['task_clock'][start+k:start+8+k,0].to(ag.device))
        grads = torch.autograd.grad(nxt[:, 0].sum(), actions, allow_unused=True)
        assert all(g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in grads[:k])
        assert all(g is None for g in grads[k:])
    print(spec['group'], 'shape, input alignment and gradient checks passed',
          'parameters', ck['runtime']['trainable_parameters'], 'loss', ck['last_metrics']['total_loss'],
          'actor_grad', ck['last_metrics']['pi_grad_norm'])


if __name__ == '__main__':
    base = Path(__file__).resolve().parent/'runs/smoke/s1'
    for group in 'ABCD':
        path = base/group/'checkpoints'
        check(path/'step-00000032.pt')
        ck = torch.load(path/'step-00000000.pt', weights_only=False, mmap=True, map_location='cpu')
        assert ck['gradient_updates']==0 and ck['spec']['initialization']=='scratch'
        pi = {k:v for k,v in ck['model'].items() if k.startswith('_pi.')}
        assert pi and ck['replay_total_rows'] > 0
        if group == 'A':
            init, warm = pi, ck['warmup_committed']
        else:
            assert all(torch.equal(pi[k], init[k]) for k in init)
            assert ck['warmup_committed'] == warm
    print('Matched initial Actor and warmup transition counts:', warm)
