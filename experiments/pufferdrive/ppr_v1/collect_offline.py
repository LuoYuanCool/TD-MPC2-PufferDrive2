"""Collect intact native target lives, with all background slots on the frozen mean policy."""
import json
import os
from pathlib import Path

from settings import *
from common.seed import set_seed

def scenario_id(folder, idx):
    with (Path(folder) / f"map_{idx:03d}.bin").open("rb") as file:
        return file.read(16).rstrip(b"\0").decode("ascii")

def pool():
    train = BASE["drive_map_dir"]
    val = BASE["drive_validation_dir"]
    blocked = {scenario_id(val, i) for i in IDS}
    allowed = [i for i in range(BASE["drive_num_maps"]) if scenario_id(train, i) not in blocked]
    if len(blocked) != 256:
        raise ValueError("Fixed validation IDs must identify 256 distinct WOMD scenes")
    return allowed, blocked

class TrainingScenes(MixedBatch):
    def __init__(self, *args, allowed, **kwargs):
        self.allowed = allowed
        super().__init__(*args, **kwargs)

    def open(self, i, map_id=None):
        if map_id is not None:
            return super().open(i, map_id)
        while True:
            m = self.allowed[int(self.rng.integers(len(self.allowed)))]
            try:
                return super().open(i, m)
            except ValueError as exc:
                if "No valid officially controllable target" not in str(exc):
                    raise

def precheck(allowed, blocked):
    rng = np.random.default_rng(TEACHER_SEED)
    perm = rng.permutation(allowed)
    selected, network = [], None
    for offset in range(0, len(perm), 16):
        mids = perm[offset:offset + 16]
        e = MixedBatch(BASE["drive_map_dir"], len(mids), TEACHER_SEED, 8,
                       map_ids=mids, network=network, evaluation=True)
        network = e.network
        try:
            selected.extend(int(m) for i, m in enumerate(mids) if e.layouts[i].initial_distance >= 2)
        finally:
            e.close()
        if len(selected) >= 100:
            break
    selected = selected[:100]
    if len(set(selected)) != 100: raise ValueError("Insufficient distinct outside-start training maps")
    results = {}
    all_rows = []
    for mode in ("deterministic", "stochastic"):
        gen = torch.Generator(device="cuda").manual_seed(TEACHER_SEED + 50) if mode == "stochastic" else None
        rows = []
        for offset in range(0, 100, 16):
            group = selected[offset:offset+16]
            env = MixedBatch(BASE["drive_map_dir"], len(group), TEACHER_SEED, 8,
                             map_ids=group, network=network, evaluation=True)
            try:
                trips = Trips(env)
                active = np.ones(len(group), bool)
                for _ in range(env.max_steps):
                    actions = teacher_actions(env, active, gen)
                    _, _, te, tr = env.step(actions, active)
                    trips.observe(env, active)
                    for i in np.flatnonzero(active & (te | tr)):
                        row = trips.result(env, i, te[i], tr[i])
                        if row["start_goal_distance"] < 2 or row["scenario_id"] in blocked: raise ValueError(row)
                        rows.append(dict(mode=mode, **row))
                    active &= ~(te | tr)
                    if not active.any(): break
                if active.any(): raise ValueError("Incomplete pilot trip")
            finally: env.close()
        lookup = {r["map_id"]:r for r in rows}
        rows = [lookup[m] for m in selected]
        all_rows.extend(rows)
        results[mode] = {k:sum(int(r[k]) for r in rows) / 100 for k in ("success", "collision_rate", "offroad_rate")}
    if [(r["scenario_id"],r["target_track_id"],r["start_goal_distance"]) for r in all_rows[:100]] != [
        (r["scenario_id"],r["target_track_id"],r["start_goal_distance"]) for r in all_rows[100:]]:
        raise ValueError("Pilot policies must start on identical native tracks")
    d, s = results["deterministic"], results["stochastic"]
    # Set before reading outcomes. Differences are absolute proportions (percentage points).
    use_stochastic = s["success"] >= d["success"]-.15-1e-9 and all(
        s[k] <= d[k]+.10+1e-9 for k in ("collision_rate","offroad_rate"))
    atomic_csv(ROOT/"logs/precheck-per-scene.csv", all_rows)
    report = dict(seed=TEACHER_SEED, train_maps=selected, scenarios=100, metrics=results,
                  rule="success drop <=15 pp and neither safety event rises more than 10 pp",
                  use_stochastic=use_stochastic)
    atomic_json(ROOT/"logs/precheck.json", report)
    print("Training-split pilot:", results, "mix stochastic:", use_stochastic, flush=True)
    return report, network

def pack_tail(lengths, target):
    # Choose complete lives solely by duration. A bitset finds an exact fit in the order of completion.
    mask = (1 << (target+1)) - 1
    reachable = 1
    parents = {}
    for idx, n in enumerate(lengths):
        added = ((reachable << int(n)) & mask) & ~reachable
        reachable |= added
        while added:
            bit = added & -added
            parents[bit.bit_length()-1] = idx
            added ^= bit
        if reachable >> target:
            picks = []
            while target:
                index = parents[target]
                picks.append(index)
                target -= lengths[index]
            return picks[::-1]
    return None

class WholeLives:
    def __init__(self, mode, budget, blocked):
        self.mode, self.budget, self.blocked = mode, budget, blocked
        self.folder = OFFLINE / mode
        self.folder.mkdir(exist_ok=True)
        self.episodes, self.num_eps, self.steps = [], 0, 0
        self.pending, self.pending_steps = [], 0
        self.chunk, self.chunk_steps, self.shards = [], 0, []
        self.row = None
        self.discarded = 0
        self.log = (self.folder/"episodes.jsonl.partial").open("w")

    def write(self, value):
        self.row = json.loads(value)

    def add(self, td):
        row = self.row
        self.row = None
        if row["scenario_id"] in self.blocked or len(td) != row["episode_length"]+1:
            raise ValueError("Invalid source scene or episode boundary")
        if self.steps == self.budget:
            self.discarded += row["episode_length"]
            return
        if self.budget-self.steps > 256:
            self.commit(row,td)
            return
        self.pending.append((row,td))
        self.pending_steps += row["episode_length"]
        remaining = self.budget-self.steps
        if self.pending_steps < remaining: return
        ids = pack_tail([r["episode_length"] for r,_ in self.pending], remaining)
        if ids is not None:
            for j in ids:self.commit(*self.pending[j])
            self.discarded += self.pending_steps-remaining
            self.pending.clear()

    def commit(self,row,td):
        steps = row["episode_length"]
        row = dict(row, replay_episode=self.num_eps, source=self.mode)
        td["episode"] = torch.full((steps+1,),self.num_eps,dtype=torch.int64)
        self.chunk.append(td)
        self.chunk_steps += steps
        self.steps += steps; self.num_eps += 1
        self.episodes.append(row)
        self.log.write(json.dumps(row,ensure_ascii=False)+"\n")
        if self.chunk_steps >= 12_000: self.flush()

    def flush(self):
        if not self.chunk:return
        block = torch.cat(self.chunk,dim=0)
        name = f"part-{len(self.shards):03d}.pt"
        path = self.folder/name
        tmp = path.with_suffix(".partial")
        torch.save({k:v for k,v in block.items()},tmp)
        tmp.replace(path)
        path.chmod(0o444)
        self.shards.append(dict(file=str(path.relative_to(OFFLINE)),rows=len(block),
                                transitions=self.chunk_steps,episodes=len(self.chunk),
                                plus_one=int((block['reward']==1.).sum())))
        self.chunk = []; self.chunk_steps = 0

    def complete(self, actual):
        self.flush();self.log.close()
        log = self.folder/"episodes.jsonl"
        log.with_suffix(".jsonl.partial").replace(log);log.chmod(0o444)
        rows=self.episodes
        return dict(mode=self.mode,transitions=self.steps,complete_episodes=self.num_eps,
                    simulated_target_steps=actual,boundary_surplus=actual-self.steps,
                    unused_completed_tail_steps=self.discarded,shards=self.shards,
                    native_plus_one=sum(s["plus_one"] for s in self.shards), goals=sum(r["success"] for r in rows),
                    collisions=sum(r["collision_rate"] for r in rows), offroads=sum(r["offroad_rate"] for r in rows),
                    timeouts=sum(r["timeout_rate"] for r in rows),maps=len({r["scenario_id"] for r in rows}))

def collect_mode(mode,budget,allowed,blocked,network):
    summary_file=OFFLINE/f"{mode}.json"
    if summary_file.exists():
        s=json.loads(summary_file.read_text())
        if s["transitions"]!=budget:raise ValueError("Existing pool quota differs")
        return s
    seed = TEACHER_SEED + (101 if mode=="deterministic" else 102)
    gen = torch.Generator(device="cuda").manual_seed(seed+1) if mode=="stochastic" else None
    env=TrainingScenes(BASE["drive_map_dir"],16,seed,8,network=network,allowed=allowed)
    sink=WholeLives(mode,budget,blocked)
    writer=Collector(env)
    on=np.ones(16,bool);actual=0; stamp=0
    try:
        while sink.steps<budget:
            actions=teacher_actions(env,on,gen)
            actual+=env.size
            writer.append(env,actions,on,sink,sink,actual)
            if sink.steps//50_000>stamp:
                stamp=sink.steps//50_000
                print(mode, sink.steps,"retained transitions",flush=True)
        result=sink.complete(actual)
        atomic_json(summary_file,result);summary_file.chmod(0o444)
        return result
    finally:
        env.close()

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high");torch.backends.cudnn.benchmark=True
    set_seed(TEACHER_SEED)
    if (OFFLINE/"manifest.json").exists():return
    allowed,blocked=pool()
    print("Eligible WOMD training identities:",len(allowed),"excluded validation identities:",len(blocked),flush=True)
    if (ROOT/"logs/precheck.json").is_file():
        test=json.loads((ROOT/"logs/precheck.json").read_text());network=None
    else:
        test,network=precheck(allowed,blocked)
    budgets={"deterministic":250_000,"stochastic":250_000} if test["use_stochastic"] else {"deterministic":500_000}
    modes=[collect_mode(mode,budget,allowed,blocked,network) for mode,budget in budgets.items()]
    n=sum(s["complete_episodes"] for s in modes)
    meta=dict(format=1,teacher_checkpoint=str(PPO_CHECKPOINT),teacher_agent_steps=PPO_RECORD["agent_steps"],
              validation_womd_ids=sorted(blocked),eligible_training_scenes=len(allowed),overlap_with_validation=0,
              modes=modes,transitions=sum(s["transitions"] for s in modes),complete_episodes=n,
              native_plus_one=sum(s["native_plus_one"] for s in modes),
              collision_episode_rate=sum(s["collisions"] for s in modes)/n,offroad_episode_rate=sum(s["offroads"] for s in modes)/n)
    if meta["transitions"]!=500_000:raise ValueError("Wrong permanent replay size")
    atomic_json(OFFLINE/"manifest.json",meta);(OFFLINE/"manifest.json").chmod(0o444)
    for entry in OFFLINE.iterdir():
        if entry.is_dir(): entry.chmod(0o555)
    OFFLINE.chmod(0o555)
    print("Final frozen pool:", {k:meta[k] for k in ("transitions","complete_episodes","native_plus_one","collision_episode_rate","offroad_episode_rate")},flush=True)

if __name__=="__main__":main()
