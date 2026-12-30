"""Isolate the original training entry and restrict it to common -> D."""
from pathlib import Path
from shutil import copyfile

here = Path(__file__).resolve().parent
old = here.parent/'pilot_01'
dst = here/'pilot_01'
(dst/'configs').mkdir(exist_ok=True,parents=True)
for rel in ('configs/experiment.json','configs/entropy.json','readout.py'):
    copyfile(old/rel,dst/rel)
(here/'run.sh').write_text((old/'run.sh').read_text().replace('$PWD/../build/cache','$PWD/cache'))
if not (here/'resources').exists():
    (here/'resources').symlink_to((old/'resources').resolve())
m=(old/'pilot_model.py').read_text().replace('ROOT.parents[1]','ROOT.parents[2]')
m=m.replace('from vehicle_v1.env import VehicleEnv, install','''import common_sp
common_sp.ensure_cache_env = lambda: {}
from vehicle_v1 import build_vehicle
build_vehicle.compile_native = lambda: None
from vehicle_v1 import env
from vehicle_v1.env import VehicleEnv, install
write_json = env.cv6_env.cv4.atomic_write_json
def local_json(path, data):
    if path.name == "training_scene_isolation.json":
        path = ROOT/"configs"/path.name
    return write_json(path, data)
env.cv6_env.cv4.atomic_write_json = local_json
bridge = env.BUILD / "ddr_bridge_all.so"
assert bridge.is_file()
env._private_bridge.__globals__.update(BUILD=ROOT.parent/"cache", _compile=lambda: bridge)''')
(dst/'pilot_model.py').write_text(m)
s=(old/'train.py').read_text()
def block(start,end,t=''):
    global s
    i=s.index(start)
    s=s[:i]+t+s[s.index(end,i):]
block('        check = json.loads(PARENT_CHECK', '    out = ROOT', """        assert route == 'D' and PARENT.is_file()
        assert (ROOT/'common/logs/complete.json').is_file()
""")
block('        def evaluate_milestone','        if fresh_run and not fork:')
block('        for done in spec','        if updates > target:')
block('                if due is not None:\n                    evaluate_milestone','        if updates == budget:')
block("            if route=='common':\n                # All formal common",'        print(f"Finished')
s=s.replace('(100000,200000,300000)','(100000,300000)').replace('"milestones","samples"','"milestones","samples","progress"')
s=s.replace('    start=perf_counter()\n    selected=', '''    print("Random start: seed=1, rows=0, actor_steps=0, optimizers empty",flush=True)
    start=perf_counter()
    selected=''')
s=s.replace('                if report:\n                    metrics', '''                if updates%5000==0:
                    base.write_jsonl(logs["progress"],dict(step=updates,stage=route,time=base.now_iso(),
                        metrics={k:float(v) for k,v in stats.items()},pid=learner.pid.readings,
                        rows=replay.total_rows,train_seconds=perf_counter()-clock))
                if report:
                    metrics''')
s=s.replace('choices=json.loads((ROOT/"configs/experiment.json").read_text())["training_order"]','choices=("common","D")')
(dst/'train.py').write_text(s)
