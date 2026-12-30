"""Match 1- and 32-step displacement lengths separately by shrinking toward the initial Actor."""
import argparse
import csv
from itertools import product
from pathlib import Path

import torch


def angle(x, y):
    cos = torch.dot(x, y) / (x.norm() * y.norm())
    return float(torch.rad2deg(cos.clamp(-1, 1).acos()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['D300', 'C300'])
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    folder = root / 'out' / args.model
    source = root.parent / ('pilot_13/runs/s1/C' if args.model == 'C300' else 'pilot_12/runs/s1/D')
    original = torch.load(source / 'checkpoints/step-00300000.pt', weights_only=False,
                          mmap=True, map_location='cpu')['model']
    initial = {k[4:]: v for k, v in original.items() if k.startswith('_pi.')}
    groups = 'B C1 C2 D E M F'.split()
    result = []

    def displacement(file):
        state = torch.load(file, weights_only=True, map_location='cpu')
        assert state.keys() == initial.keys()
        return torch.cat([(state[k].double()-x.double()).flatten() for k, x in initial.items()])

    for rep, step in product(range(4), (1, 32)):
        d = {arm: displacement(folder / f'{rep}_{arm}_{step}.pt') for arm in groups}
        radius = {arm: float(v.norm()) for arm, v in d.items()}
        limiting = min(radius, key=radius.get)
        target = radius[limiting]
        assert target > 0
        adjusted = {}
        for arm in groups:
            ratio = target / radius[arm]
            pieces = (ratio * d[arm]).split([x.numel() for x in initial.values()])
            state = {k: (x.double() + piece.reshape_as(x)).to(x.dtype)
                     for (k, x), piece in zip(initial.items(), pieces)}
            file = folder / f'{rep}_{arm}R_{step}.pt'
            torch.save(state, file)
            adjusted[arm] = w = displacement(file)
            # Inspect the serialized fp32 weights; any change in direction should be rounding only.
            err = float((w - ratio*d[arm]).norm()) / target
            drift = angle(d[arm], w)
            after = float(w.norm())
            assert err < 1e-3 and abs(after/target-1) < 1e-4 and drift < .06
            before_B, after_B = angle(d[arm], d['B']), angle(w, adjusted['B'])
            assert abs(after_B - before_B) < .12
            result.append(dict(model=args.model, rep=rep, step=step, arm=arm, limiting=limiting,
                               original=radius[arm], ratio=ratio, target=target, after=after,
                               relative_error=err, direction_change_deg=drift,
                               angle_B_before=before_B, angle_B_after=after_B))
        print(args.model, rep, step, limiting, 'target', target, 'original', radius, flush=True)
    with (folder / 'equal.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == '__main__':
    main()
