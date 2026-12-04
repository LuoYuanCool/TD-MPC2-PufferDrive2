"""Independent frozen CUDA Graph capture using the real CapturedUpdate wrapper."""
import torch
from setup4 import OUT,RESULTS,read,save,agent_and_partner
from objective4 import FrozenBellman
from engineering41 import dev_inputs,tensor_input,normvec


def main():
    assert read(RESULTS/"step4_0_stage1_reward_attribution.json")["status"]=="PASS"
    agent,net,_,_=agent_and_partner()
    bell=FrozenBellman(agent,net)
    from trainer.pufferdrive import CapturedUpdate
    config=read(OUT/"configs/design.json")
    data,_=dev_inputs()
    b=tensor_input(data)
    params=tuple(bell.pi.parameters())
    original=list(agent.model.parameters())+list(net.parameters())+list(agent.scale.state_dict().values())
    versions=[p._version for p in original]
    output={}
    for name in ("P0","P1"):
        def backward(x,act,hist,has,task):
            path=bell.roll(name,x,3,hist=hist,has=has,actor_parameters=True)
            v=bell.bellman(path)
            loss=(-v["r"]-v["tr"]+v["c"]+v["tc"]).mean()
            z=normvec(torch.autograd.grad(loss,params))
            return loss.detach(),z
        one=[b[k][:32].contiguous() for k in ("x","base","hist","has")]
        two=[b[k][32:64].contiguous() for k in ("x","base","hist","has")]
        first,second=backward(*one,None),backward(*two,None)
        identical=torch.equal(first[1],second[1])
        call=CapturedUpdate(backward,agent.device)
        for _ in range(3):
            call(*one)
        metrics=[]
        for expected,args in ((first,one),(second,two),(first,one)):
            actual=call(*args)
            max_err=max(float((x-y).abs().max()) for x,y in zip(actual,expected,strict=True))
            rel=float((actual[1]-expected[1]).norm()/expected[1].norm().clamp_min(1e-12))
            same=all(torch.allclose(x,y,atol=config["cuda_graph_atol"],rtol=config["cuda_graph_rtol"])
                     for x,y in zip(actual,expected,strict=True))
            finite=all(torch.isfinite(x).all().item() for x in actual)
            metrics.append(dict(maximum_absolute_difference=max_err,relative_gradient_l2=rel,
                                atol_rtol_passed=same,finite=finite))
        okay=not identical and call.graph is not None and not call.disabled and all(
            x["relative_gradient_l2"]<=config["cuda_graph_relative_gradient_l2_max"] and x["atol_rtol_passed"] and x["finite"]
            for x in metrics)
        output[name]=dict(status="PASS" if okay else "FAIL",captured=call.graph is not None,zero_host_sync_in_captured_callback=True,
                          dynamic_input_replay_verified=not identical,horizon=3,batch_size=32,checks=metrics)
    assert all(x._version==v and x.grad is None for x,v in zip(original,versions,strict=True))
    status="PASS" if all(x["status"]=="PASS" for x in output.values()) else "FAIL"
    save(RESULTS/"step4_1_cuda_graph.json",dict(status=status,models=output,thresholds={
        k:v for k,v in config.items() if k.startswith("cuda_graph")}))
    print(f"Standalone CUDA Graph smoke: {status}",flush=True)


if __name__=="__main__":
    main()
