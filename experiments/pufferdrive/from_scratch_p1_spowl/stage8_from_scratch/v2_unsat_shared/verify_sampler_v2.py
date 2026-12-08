"""Check actual policy outputs and entropy against the native sampler at fixed RNG."""
import json
import torch

from common_v2 import PREFLIGHT,configure_device,write_json
from common.world_model import WorldModel
from learner_v2 import make_v2
from objective_v2 import assert_sample
from offline_common import rng_state,restore_rng


def verify():
    cert=json.loads(PREFLIGHT.read_text())
    assert cert["status"]=="PASS"
    if "policy_output_parity" in cert:return
    configure_device()
    a,_=make_v2("C",fused=False)
    d=a.cfg.latent_dim
    sample=torch.randn((256,d),dtype=torch.float32,device=a.device)
    state=rng_state()
    _a,base=WorldModel.pi(a.model,sample,None)
    base_rng=torch.cuda.get_rng_state()
    restore_rng(state)
    act,ext=a.model.pi(sample,None)
    assert_sample(act,ext)
    assert torch.equal(base_rng,torch.cuda.get_rng_state())
    torch.testing.assert_close(_a,act,rtol=0,atol=0)
    for k in ("log_std","entropy","scaled_entropy","mean"):
        torch.testing.assert_close(base[k],ext[k],rtol=0,atol=0)
    cert["policy_output_parity"]=dict(actions=True,raw_tanh_exact=True,rng_next=True,entropy=True,scaled_entropy=True,
                                      std_bounds=[-5.,-.5],states=256)
    write_json(PREFLIGHT,cert)


if __name__=="__main__":verify()
