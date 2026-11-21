import argparse
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np


TRACK = np.dtype([
    ("map_id", "<i4"), ("type", "<i4"), ("id", "<i4"), ("length", "<i4"),
    *((key, "<f4", 91) for key in ("x", "y", "z", "vx", "vy", "vz", "heading")),
    ("valid", "<i4", 91), ("dimensions", "<f4", 3), ("goal", "<f4", 3), ("expert", "<i4"),
])


def read_tracks(path):
    with path.open("rb") as file:
        scenario_id, sdc, predicted = struct.unpack("<16sii", file.read(24))
        file.seek(4 * predicted, 1)
        objects, _ = struct.unpack("<ii", file.read(8))
        tracks = np.frombuffer(file.read(objects * TRACK.itemsize), dtype=TRACK)
    assert len(tracks) == objects and 0 <= sdc < objects, path
    assert (tracks["length"] == 91).all() and np.isin(tracks["type"], [1, 2, 3]).all(), path
    assert (tracks["map_id"] == int(path.stem.split("_")[1])).all(), path
    return scenario_id.rstrip(b"\0").decode(), sdc, tracks


def check_raw(scenario_id, sdc, tracks, path):
    raw = json.loads(path.read_text())
    assert scenario_id == raw["scenario_id"] and sdc == raw["metadata"]["sdc_track_index"], path
    assert len(tracks) == len(raw["objects"]), path
    for obj, track in zip(raw["objects"], tracks):
        assert obj["id"] == track["id"] and int(obj.get("mark_as_expert", 0)) == track["expert"], path
        assert np.array_equal(track["valid"], obj["valid"]), path
        for key in ("x", "y", "z"):
            assert np.array_equal(track[key], np.asarray([p.get(key, 0) for p in obj["position"]], dtype=np.float32)), path
            assert np.array_equal(track["v" + key], np.asarray([v.get(key, 0) for v in obj["velocity"]], dtype=np.float32)), path
        assert np.array_equal(track["heading"], np.asarray(obj["heading"], dtype=np.float32)), path


def check_split(data_root, name, fixed_ids):
    bins = data_root / "binaries" / name
    json_paths = sorted((data_root / "processed" / name).glob("*.json"))
    assert len(json_paths) == len(list(bins.glob("map_*.bin"))) == 10_000
    chosen = set(np.linspace(0, 9999, 48, dtype=np.int64)) | set(fixed_ids)
    result = Counter()
    ids = []
    examples = {}
    maximum_heading = 0.0
    for map_id, raw in enumerate(json_paths):
        scenario_id, sdc, tracks = read_tracks(bins / f"map_{map_id:03d}.bin")
        ids.append(scenario_id)
        if map_id in chosen:
            check_raw(scenario_id, sdc, tracks, raw)
            result["raw_scenes_compared"] += 1
        ego = tracks[sdc]
        assert ego["type"] == 1 and ego["valid"][0] == 1, (name, map_id)
        valid = tracks["valid"].astype(bool)
        for key in ("x", "y", "z", "vx", "vy", "vz", "heading"):
            assert np.isfinite(tracks[key][valid]).all(), (name, map_id, key)
        maximum_heading = max(maximum_heading, float(np.abs(tracks["heading"][valid]).max()))
        background = np.arange(len(tracks)) != sdc
        recorded = valid.any(axis=1) & background
        old = np.flatnonzero(valid[:, 0] & background)[:31]
        late = recorded & ~valid[:, 0]
        gap = np.maximum.accumulate(valid, axis=1) & ~valid
        reappears = (np.maximum.accumulate(gap, axis=1) & valid).any(axis=1) & recorded
        result.update(scenes=1, background_with_log=int(recorded.sum()), background_in_old_sim=len(old),
                      old_binary_expert_flags=int(tracks["expert"][background].sum()),
                      late_background=int(late.sum()), reappearing_background=int(reappears.sum()),
                      scenes_with_late_background=int(late.any()), scenes_with_reappearing_background=int(reappears.any()),
                      scenes_over_old_actor_cap=int(recorded.sum() > 31),
                      old_experts_with_nonzero_logged_speed=int((np.hypot(tracks['vx'][old], tracks['vy'][old]) > 0.5).any(axis=1).sum()))
        distance = np.hypot(ego["x"][0] - ego["goal"][0], ego["y"][0] - ego["goal"][1])
        speed = np.hypot(ego["vx"][0], ego["vy"][0])
        if distance < 1.5 and speed < 3:
            examples.setdefault("early_success", map_id)
        if distance > 30 and 3 < speed < 20:
            if (np.hypot(tracks["vx"][old, 0], tracks["vy"][old, 0]) > 3).any():
                examples.setdefault("moving_traffic", map_id)
            if late.any() and reappears.any():
                examples.setdefault("late_and_returning_traffic", map_id)
            if recorded.sum() > 31:
                examples.setdefault("dense_traffic", map_id)
    assert len(set(ids)) == 10_000, name
    return dict(result, max_abs_logged_heading_rad=maximum_heading, examples=examples), ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    fixed = json.loads((args.experiment / "configs/validation-map-ids.json").read_text())
    train, train_ids = check_split(args.data_root, "training", [])
    validation, val_ids = check_split(args.data_root, "validation", fixed)
    overlap = set(train_ids) & set(val_ids)
    assert not overlap and len(set(fixed)) == 256
    observed = Counter()
    with (args.experiment / "logs/tdmpc2-seed-1-episodes.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            assert train_ids[row["map_id"]] == row["scenario_id"].rstrip("\0")
            observed[row["map_id"]] += 1
    result = dict(training=train, validation=validation, scenario_overlap=len(overlap), fixed_validation_scenes=len(fixed),
                  old_seed_1_logged_episodes=observed.total(), old_seed_1_distinct_training_maps=len(observed),
                  old_seed_1_max_episodes_per_map=max(observed.values()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
