"""Verify the matched control before allowing a change to the Actor objective."""
import json
from pathlib import Path

runs = Path(__file__).resolve().parent / "runs"


def records(log, field, path):
    start = 210000 if field == "world_steps" else 200000
    with (path / "logs" / (log + ".jsonl")).open() as f:
        for row in map(json.loads, f):
            if row[field] > start + 2000:
                break
            if row[field] > start:
                if log == "training":
                    yield {k: row[k] for k in ("metrics", "grad_diag", "replay_age", "empirical",
                                                "agent_transitions", "replay_total_rows")}
                else:
                    yield row


if __name__ == "__main__":
    for log, field in (("episodes", "world_steps"), ("feedback", "at"),
                       ("safety_grad", "step"), ("m1", "step"), ("training", "gradient_updates")):
        want = list(records(log, field, runs/"s1/A"))
        got = list(records(log, field, runs/"replay_check"))
        assert want and len(want) == len(got), (log, len(want), len(got))
        for i, (a, b) in enumerate(zip(want, got)):
            if a != b:
                mismatch = [k for k in a if a[k] != b.get(k)]
                raise ValueError(f"{log} row {i} differs from Pilot11 A: {mismatch}")
        print(log, len(want), "exact matches")
    print("Matched 200K -> 202K, pi_grad_norm", got[0]["metrics"]["pi_grad_norm"])
