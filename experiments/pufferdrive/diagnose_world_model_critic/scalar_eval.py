"""End-to-end check of the unmodified upstream single-environment MPPI on the fixed maps."""

import torch
from diagnostic_common import MODELS, RAW, ScenarioBatch, get_agent, ids, read, write


@torch.inference_mode()
def run(model):
    agent = get_agent(model)
    cfg = agent.cfg
    maps = ids(model)
    env = ScenarioBatch(cfg.drive_validation_dir, cfg.drive_num_maps, 1, cfg.drive_eval_seed)
    dest = RAW / model / "scalar-episodes.json"
    rows = read(dest) if dest.exists() else {}
    for idx, mid in enumerate(maps):
        if str(mid) in rows:
            continue
        env.reset([mid])
        torch.manual_seed(cfg.drive_eval_seed + idx)
        g = 0.0
        for t in range(env.max_episode_steps):
            torch.compiler.cudagraph_mark_step_begin()
            a = agent.act(torch.from_numpy(env.obs[0]), t0=(t == 0), eval_mode=True)
            _, r, term, trunc = env.step(a.reshape(1, 2))
            g += float(r[0])
            if term[0] or trunc[0]:
                rows[str(mid)] = dict(
                    **env.metrics(0),
                    length=t + 1,
                    total_reward=g,
                    terminated=bool(term[0]),
                    truncated=bool(trunc[0]),
                )
                break
        if (idx + 1) % 32 == 0:
            write(dest, rows)
            print(f"{model}: {idx + 1}/256 scalar episodes", flush=True)
    assert len(rows) == len(maps)
    write(dest, rows)
    env.close()


if __name__ == "__main__":
    for model in MODELS:
        run(model)
