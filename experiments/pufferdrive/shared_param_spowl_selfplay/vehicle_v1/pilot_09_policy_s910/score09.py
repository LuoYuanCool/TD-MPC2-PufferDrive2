"""Paired first-life SDC outcomes. A is always the frozen 350K EMA."""
import argparse
import csv
import json
from pathlib import Path
import re
import tempfile

import numpy as np


LABELS = ("safe", "collision", "offroad", "timeout")
REPS, SEED = 10000, 20261219


def read_rows(source, expected):
    reader = csv.DictReader(source)
    cols = reader.fieldnames or []
    required = {"scenario_id", "track_id", "map_id", "outcome"}
    if len(cols) != len(set(cols)) or not required.issubset(cols):
        raise ValueError(f"Invalid columns: {cols}")
    rows, maps = {}, set()
    for row in reader:
        key = row["scenario_id"], row["track_id"]
        mid, cohort = row["map_id"], row.get("cohort", "all")
        if None in row or any(not x or x != x.strip() for x in (*key, mid, cohort)):
            raise ValueError(f"Invalid identity at line {reader.line_num}")
        if key in rows or mid in maps:
            raise ValueError(f"Duplicate SDC or map: {key} {mid}")
        if row["outcome"] not in {"0", "1", "2", "3"}:
            raise ValueError(f"Invalid outcome at line {reader.line_num}")
        rows[key] = (mid, cohort, int(row["outcome"]))
        maps.add(mid)
    if not rows or len(rows) != expected:
        raise ValueError(f"Expected {expected} unique scenes, got {len(rows)}")
    return rows


def pair(current, ref, strata):
    delta = (current == 0).astype(int) - (ref == 0)
    rng = np.random.default_rng(SEED)
    boot = np.zeros(REPS, dtype=int)
    for c in np.unique(strata):
        d = delta[strata == c]
        # Resampling the empirical -1/0/+1 histogram is equivalent to
        # resampling paired scenes with replacement inside each cohort.
        counts = np.bincount(d + 1, minlength=3)
        draws = rng.multinomial(len(d), counts / len(d), size=REPS)
        boot += draws[:, 2] - draws[:, 0]
    return dict(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                net=int(delta.sum()), delta_pp=round(100 * float(delta.mean()), 3),
                ci95_pp=np.quantile(100 * boot / len(delta), [.025, .975]).round(3).tolist())


def summarize(tables, split):
    base = tables["A"]
    keys = sorted(base)
    strata = np.array([base[k][1] for k in keys])
    report = dict(split=split, n=len(keys), reference="A", bootstrap_reps=REPS,
                  seed=SEED, cohort_sizes={str(c): int((strata == c).sum())
                                          for c in np.unique(strata)}, runs={})
    outcomes = {}
    for arm, rows in tables.items():
        if rows.keys() != base.keys():
            raise ValueError(f"{arm}: scenario/track keys differ from A")
        for k in keys:
            if rows[k][:2] != base[k][:2]:
                raise ValueError(f"{arm}: map or cohort mismatch at {k}")
        y = np.array([rows[k][2] for k in keys])
        counts = dict(zip(LABELS, np.bincount(y, minlength=4).tolist()))
        counts["incident"] = counts["collision"] + counts["offroad"]
        counts["safe_pct"] = round(100 * counts["safe"] / len(y), 3)
        counts["vs"] = {g: pair(y, values, strata) for g, values in outcomes.items()}
        report["runs"][arm] = counts
        outcomes[arm] = y
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--runs", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--expected", type=int, help="Override the standard scene count")
    args = parser.parse_args()
    if len(set(args.runs)) != len(args.runs) or not all(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", g) for g in args.runs):
        parser.error("Specify unique run names")
    expected = args.expected if args.expected is not None else {"dev": 768, "test": 736}[args.split]
    tables = {}
    for g in dict.fromkeys(["A", *args.runs]):
        with (args.root / g / f"{args.split}.csv").open(encoding="utf-8-sig", newline="") as f:
            tables[g] = read_rows(f, expected)
    report = summarize(tables, args.split)
    dest = args.root / f"scores_{args.split}.json"
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, encoding="utf8", delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(dest)
    print(args.split, report["n"], *LABELS)
    for arm, result in report["runs"].items():
        print(arm, *(result[k] for k in LABELS), f"{result['safe_pct']:.2f}%")
        for ref, m in result["vs"].items():
            print(f"  vs {ref} +{m['gained']}/-{m['lost']} net {m['net']:+d}"
                  f"  {m['delta_pp']:+.2f} pp, 95% CI {m['ci95_pp']}")


if __name__ == "__main__":
    main()
