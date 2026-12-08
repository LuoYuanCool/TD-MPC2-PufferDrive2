"""Verify equal original planner behavior and the new switches on native data."""

import torch

from shared import OUT, ROOT, EVAL_SEED, assets, cohort, load_agent, read, unchanged, write_json
from common_v2 import configure_device
from evaluate_readonly import unit_cases
from evaluate_v2 import install_reward_planner
from lifecycle05 import LifecycleBatch
from planner_ablation import install_cross, install_safe, SAFE_VARIANTS


@torch.no_grad()
def planning_checks():
    import sys

    sys.path.insert(0,str(assets.PHYS/"stage5_mppi_and_critic_cal"))
    import planner

    configure_device()
    b,c = (load_agent(a,150000) for a in "BC")
    b.physical = b.phys
    cfg = b.cfg
    group = cohort()[:2]
    env = LifecycleBatch(cfg.drive_validation_dir,2,EVAL_SEED,cfg.drive_workers,
                         map_ids=[r["map_id"] for r in group],evaluation=True)
    try:
        x = torch.as_tensor(env.obs,device=b.device)
        h = torch.zeros((2,31,4),device=b.device)
        m = torch.zeros((2,31),device=b.device,dtype=torch.bool)
        f = torch.ones(2,device=b.device,dtype=torch.bool)
        prev = torch.zeros_like(x[:,:2])
        warm = torch.zeros((5,2,2),device=b.device)
        assert x.shape==(2,1121) and cfg.num_samples==512 and cfg.horizon==5

        def act():
            torch.manual_seed(EVAL_SEED)
            b.context = planner.Transition(b,b.partner,"P1",x,h,m,prev,~f)
            return b._plan_spowl(x,f,warm,True)

        def identical(old,new):
            for before,after in zip(old,new,strict=True):
                torch.testing.assert_close(before,after,rtol=0,atol=0)

        with unchanged((b.model,c.model,b.partner,b.phys,env.network)):
            planner.install(b,"P1",True,5)
            original=act()
            assert not original[3].any()
            install_safe(b,planner,SAFE_VARIANTS[0])
            identical(original,act())
            for mode in SAFE_VARIANTS[1:]:
                install_safe(b,planner,mode)
                new=act()
                identical(original[1:2],new[1:2])
                identical(original[-2:],new[-2:])
                assert torch.isfinite(new[0]).all() and not new[3].any()
            install_reward_planner(b,planner)
            original=act()
            install_cross(b,planner,b,b)
            identical(original,act())
            install_cross(b,planner,c,b)
            assert torch.isfinite(act()[0]).all()
    finally:
        env.close()
    return dict(safe_original_exact=True,reward_BB_exact=True,variant_candidate_plan_identical=True,
                finite_mixed_prior=True,native_observation_width=1121,candidates=512)


def source_checks():
    files=("evaluate_readonly.py","planner_ablation.py","preflight_readonly.py","probes.py","queue_readonly.py","report.py","shared.py")
    import ast

    blocked = {"step","update","add","backward","update_target","soft_update"}
    for name in files:
        tree=ast.parse((OUT/name).read_text(),filename=name)
        for node in ast.walk(tree):
            if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or node.func.attr not in blocked:
                continue
            call=ast.unparse(node.func)
            assert call in {"env.step","row.update","r.update","metrics.update","arrays.update","np.add"}, (name,call)


if __name__=="__main__":
    source_checks()
    unit_cases()
    checks = planning_checks()
    assert read(OUT/"smoke/calibration.json")["scenes"] == 2
    assert read(OUT/"smoke/150000/C_cross_BC/summary.json")["unchanged"]
    assert read(OUT/"smoke/100000/C_p1_safe_mincost_fallback/summary.json")["unchanged"]
    write_json(OUT/"engineering_preflight.json", dict(status="PASS", gradient_updates=0, checks=checks))
    print(checks,flush=True)
