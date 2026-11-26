"""Run the unchanged fixed-validation planner in its own CUDA context."""
import argparse
from native_reward_env import B
from offline_common import BatchedTDMPC2, config, evaluate, initialize, load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", type=int)
    parser.add_argument("policy", choices=["mppi", "actor"])
    args = parser.parse_args()
    initialize()
    cfg = config(B)
    agent = BatchedTDMPC2(cfg, cfg.drive_envs)
    weights = load(B / "checkpoints" / f"step-{args.step:08d}.pt")
    if weights["step"] != args.step or weights["updates"] != args.step:
        raise ValueError("Unexpected evaluation checkpoint")
    agent.load(weights)
    evaluate(B, agent, cfg, None, f"{args.policy}-{args.step:08d}", "ego_steps",
             args.step, "MPPI" if args.policy == "mppi" else "Actor-only")


if __name__ == "__main__":
    main()
