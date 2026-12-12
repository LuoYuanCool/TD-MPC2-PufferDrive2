"""Check the production replay, actual batch labels, reload and PID course without training."""
from pathlib import Path
from types import SimpleNamespace
import json
import torch
from tensordict import TensorDict

from cv5_model import BranchSafetyCourse
from cv5_replay import BranchReplay

HERE = Path(__file__).resolve().parent


def check():
    cfg = SimpleNamespace(seed=1, buffer_size=64, steps=64, horizon=3, batch_size=4, multitask=False)
    events = torch.tensor([0, 1, 1, 2, 2, 0, 2, 1, 0], dtype=torch.uint8)
    n = len(events)
    done = torch.zeros(n)
    done[0], done[-1] = torch.nan, 1.
    td = TensorDict(dict(obs=torch.zeros(n, 8), action=torch.zeros(n, 2), event=events, terminated=done,
                         truncated=torch.zeros(n, dtype=torch.bool), reward=done.clone(), condition=torch.ones(n,3),
                         collection_world_step=torch.arange(n), map_id=torch.ones(n, dtype=torch.int32)), batch_size=n)
    result = {"native_events_including_placeholder": events.tolist(), "replay": {}, "schedule": {}}
    for kind, expected in (("frame", [1,1,1,1,0,1,1,0]), ("event", [1,0,1,0,0,1,1,0])):
        replay = BranchReplay(cfg, 32, kind, device="cpu")
        replay.add(td)
        state = replay.save_state()
        assert torch.equal(state["fields"]["native_event"], events)
        assert torch.equal(td["event"], events)
        assert state["fields"]["cost"][0].isnan()
        assert torch.equal(state["fields"]["cost"][1:], torch.tensor(expected))
        restored = BranchReplay(cfg, 32, kind, device="cpu")
        restored.restore(state)
        batch = replay.sample_updates(8)
        duplicate = restored.sample_updates(8)
        assert torch.equal(batch["collection_world_step"], duplicate["collection_world_step"])
        assert torch.equal(batch["cost"].nan_to_num(), duplicate["cost"].nan_to_num())
        expected_tensor = torch.tensor(expected)
        for group in batch.unbind(0):
            labels = replay._prepare_batch(group)[3][...,2]
            assert torch.equal(labels, expected_tensor[group["collection_world_step"][1:]-1])
        budget = replay.recent_cost_budget()["c_emp"]
        assert restored.recent_cost_budget()["c_emp"] == budget
        assert restored.episode_histograms == replay.episode_histograms
        result["replay"][kind] = dict(training_labels=expected, c_emp=budget, transitions=int(n-1),
                                      sampled_windows_verified=32, restored_sampling_matches=True)
    for branch in ("A", "B", "C"):
        pid = BranchSafetyCourse(actor_constraint=(branch != "A"))
        assert pid.step(10., 99999)["lambda_eff"] == 0.
        pid.calibrate(2.)
        result["schedule"][branch] = {}
        for step in (200000,300000):
            state = pid.step(10., step-1)
            expected = 1 - .5*(step-100000)/4900000
            assert abs(state["d_k"]/2 - expected) < 1e-12 and state["beta"] == (step-100000)/400000
            assert (state["lambda_eff"] == 0.) == (branch == "A")
            result["schedule"][branch][step] = dict(budget_fraction=state["d_k"]/2, beta=state["beta"],
                                                     lambda_eff_synthetic=state["lambda_eff"])
    return result


if __name__ == "__main__":
    result = check()
    dest = HERE / "reports/training_interface_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2)+"\n")
    print(dest)
