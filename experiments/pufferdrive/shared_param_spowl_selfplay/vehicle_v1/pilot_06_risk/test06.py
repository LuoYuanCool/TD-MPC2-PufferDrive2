"""Test bucket boundaries, gradient routing, and episode-level weights on CPU."""
import math
from types import SimpleNamespace
from unittest.mock import patch
import torch
import train06
from objectives06 import Objective, event_nll, turn_weights, v9

def test_labels():
    steps = torch.tensor([1,3,4,10,11,20,21,90])
    classes = torch.arange(8)%2
    logits = torch.zeros(5,8,2,4,requires_grad=True)
    typ = event_nll(logits,classes,steps,steps,False)
    joint = event_nll(logits,classes,steps,steps,True)
    torch.testing.assert_close(typ, torch.full_like(typ,math.log(2)))
    torch.testing.assert_close(joint, torch.arange(2,9,2.).repeat_interleave(2).log())
    joint.sum().backward()
    assert torch.equal(logits.grad[0].flatten(1).argmin(1),classes*4+torch.arange(8)//2)
    x = torch.tensor([[.1,0],[.02,.02],[0,.1],[.001,0.]])
    values = turn_weights(x,[2,1,1])
    assert values[0]==values[1] < values[2] and values[3]==1.

def test_gradient():
    import cv12_model
    layers = cv12_model.v9.layers
    net = layers.Ensemble([layers.mlp(546, [512,512], 102) for _ in range(5)])
    model = SimpleNamespace(cost_values=net,encode=lambda x,t:x.cos())
    ag = SimpleNamespace(model=model,device='cpu')
    meta = dict(lengths=[1,4],classes=[92,91])
    run = SimpleNamespace(ag=ag,rep=SimpleNamespace(joint=meta),route='G2')
    obs = torch.randn(5,544)
    obs[:,-2] = 1.
    obs.requires_grad_()
    act = torch.randn(5,2)
    inp = (obs, act, torch.tensor([92,91,91,91,91]), torch.ones(5)/5)
    with patch.object(v9,'outcome_loss',return_value=0.):
        obj = Objective(run,None)
        loss = obj.loss(ag,inp)
        loss.backward()
        assert obs.grad is None
        assert net.params['1','weight'].grad.norm()>0
        assert net.params['2','weight'].grad is None
        obj.after_update()
        assert obj.count==1
        other = Objective(run,obj.state())
        torch.testing.assert_close(other.w,obj.w)
        assert other.opt.state[other.w]['step']==1

if __name__=='__main__':
    test_labels()
    test_gradient()
    print('PASS: time masks, types, angle weights, shared gradient, head resume')
