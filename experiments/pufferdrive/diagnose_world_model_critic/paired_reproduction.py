"""Repeat complete A/A continuations with identical planner memory and GPU random streams."""

import numpy as np
import torch
from diagnostic_common import MODELS, RAW, get_agent, read, trajectories, write
from branches import simulate


@torch.inference_mode()
def check(model, anchors, data):
    agent = get_agent(model)
    base = RAW / model
    group = anchors[:16]
    ds = [data[r["source"]][r["map_id"]] for r in group]
    packet = read(base / "branches-000.json")
    selected = sorted([c for c in packet["candidates"] if c["name"] == "mppi"], key=lambda r: r["state_id"])
    assert [r["state_id"] for r in selected] == [r["state_id"] for r in group]
    saved = np.load(base / "planner-000.npz")
    tap = dict(
        seq=np.asarray([r["plan_sequence"] for r in selected], np.float32),
        mean=torch.as_tensor(saved["selected_mean"], device=agent.device),
        pair=np.array(selected[0]["heads"]),
        eps=saved["terminal_eps"],
    )
    acts = tap["seq"][:, :1].copy()
    mapping = np.zeros((16, 1), int)
    arch = np.load(base / "counterfactual-000.npz")
    result = {}
    for mode in ("closed", "planned"):
        a = {}
        b = {}
        for out in (a, b):
            simulate(agent, group, ds, tap, acts, mapping, 0, mode, 0, 701223, out)
        assert a.keys() == b.keys()
        double = sum(np.array_equal(a[k], b[k]) for k in a)
        archive = sum(np.array_equal(b[k], arch[k]) for k in b)
        result[mode] = dict(
            states=len(a),
            identical_repeated_native_trajectories=double,
            identical_to_archived=archive,
            native_steps=sum(map(len, b.values())),
        )
        assert double == len(a), result
    write(base / "paired-reproduction.json", result)
    print(model, result, flush=True)


if __name__ == "__main__":
    data = {m: trajectories(m) for m in MODELS}
    anchors = read(RAW / "shared-states.json")
    for m in MODELS:
        check(m, anchors, data)
