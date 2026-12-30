"""Same pre-fork batch, same sampling noise. Verify entropy is the only loss change."""
import torch
from learner_e import LearnerE, action_entropy
from learner12 import Learner12
from direction12 import ROOT, SEED, panel, OnlineReadout, load_model, cv12_model, masked_mean


def check():
    u = torch.tensor([[-80.,80.],[-4.,2.],[0.,.01]],requires_grad=True)
    h = action_entropy(u,0.)
    expected = -2*torch.log(torch.cosh(u.double())).sum(-1,keepdim=True)
    torch.testing.assert_close(h,expected.float(),rtol=2e-6,atol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(h.sum(),u)[0],-2*u.tanh())
    ag, ck = load_model(ROOT/'runs/s1/A/checkpoints/step-00200000.pt')
    rd = OnlineReadout(ck['readout'],ag.device)
    spec = ck['spec']
    rep = cv12_model.Replay(ag.cfg,spec['recent_replay_rows'],90,spec['mode'],device='cpu')
    obs,_,_,pk,_ = rep._prepare_batch(next(panel()))
    pk = pk.to(ag.device)
    with torch.no_grad():
        z = ag.model.encode(obs.to(ag.device),None)
    ag.model.train()
    ag.model.target_task_values.eval()
    ag.model.target_cost_values.eval()
    for arm,cls in [('A',Learner12),('E',LearnerE)]:
        learner = cls(ag,ck['calibration'],dict(spec,group=arm),rd)
        torch.manual_seed(SEED)
        (r,p),_,f,local,_ = learner.objectives(z,pk,both=True,update_scale=False)
        valid,a,info,*_ = local
        stream = torch.cuda.get_rng_state()
        def grad(loss):
            return cv12_model.vec(loss,learner.pi_params)
        loss_h = -(masked_mean(ag.cfg.entropy_coef*info['scaled_entropy'],valid,(1,2))*learner._rho_pi).mean()
        gr,gp,gh = map(grad,(r,p,loss_h))
        assert all(torch.isfinite(x).all() for x in (*f,r,p,gr,gp,gh))
        print(arm, 'reward, risk and entropy gradient norms',float(gr.norm()),float(gp.norm()),float(gh.norm()))
        if arm=='A':
            a0,f0,p0,r0,gh0,gr0,gp0,h0,rng = a,f,p,r,gh,gr,gp,loss_h,stream
        else:
            torch.testing.assert_close((stream,a,f,p,gp),(rng,a0,f0,p0,gp0),rtol=0,atol=0)
            torch.testing.assert_close(r-r0,loss_h-h0,rtol=1e-5,atol=2e-6)
            torch.testing.assert_close(gr-gr0,gh-gh0,rtol=3e-4,atol=2e-6)
            assert (gr-gr0).norm()>0
            print('Identical actions, RNG, predicted values and risk gradients. Entropy-only delta verified.')


if __name__=='__main__':
    check()
