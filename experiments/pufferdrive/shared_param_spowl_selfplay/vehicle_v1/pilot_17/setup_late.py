"""Reuse T1, R0, R0-LR inside this experiment. No historical run files."""
from pathlib import Path
from shutil import copyfile

here = Path(__file__).resolve().parent
for name, files in {
    'pilot_02_mppi':'train02.py train_marks.py train_optim.py planner02.py configs/search.json',
    'pilot_03_actor':'runtime03.py objective03.py train03.py',
    'pilot_04_collection':'runtime04.py train04.py ema04.py',
    'pilot_05_ego':'runtime05.py policy05.py train05.py'
}.items():
    for sub in ('logs','configs','train_configs'):
        (here/name/sub).mkdir(exist_ok=True,parents=True)
    for f in files.split():
        copyfile(here.parent/name/f,here/name/f)

def cut(start,end,value=''):
    global s
    i=s.index(start)
    s=s[:i]+value+s[s.index(end,i):]

p=here/'pilot_02_mppi/train02.py'
s=p.read_text().replace('root=ROOT.parent\n','root=ROOT.parent.parent\n')
cut('def fingerprint(', '@lru_cache')
cut('def parent_stat()', 'def restore_logs')
s=s.replace('        freeze(end)',"""        assert route=='T1' and end==310000 and (OLD/'D/logs/complete.json').is_file()""")
cut("        marker=self.out/'logs'/f'fixed_A_", "    def vector", '        self.boundary()\n\n')
cut("        assert all((out/'logs'/f'fixed_A_", '        link_once(ck/')
s=s.replace("'m1','milestones')","'m1','milestones','progress')")
s=s.replace('            if diag:\n                self.metrics',"""            if k%5000==0:
                base.write_jsonl(self.logs['progress'],dict(step=k,stage=self.route,time=base.now_iso(),
                    metrics={name:float(v) for name,v in stats.items()},pid=self.pid.readings,
                    rows=rep.total_rows,train_seconds=self.train_seconds+perf_counter()-t0))
            if diag:
                self.metrics""")
s=s.replace("if self.updates in self.spec['milestones']:", "if self.updates==self.end:")
p.write_text(s)

p=here/'pilot_03_actor/runtime03.py'
s=p.read_text()
cut("if not PARENT.is_file():", "FIELDS =")
cut('def calibration():','class Runtime')
s=s.replace("alpha = 0. if calibration_only else calibration()['alpha']", """assert group=='R0' and not calibration_only
        alpha = 0.  # Auxiliary distillation was exclusively R1.""")
p.write_text(s)
p=here/'pilot_03_actor/train03.py'
s=p.read_text().replace('spec_for, calibration, parent_identity','spec_for, parent_identity')
cut('def freeze():','    def start(self,state',"""class ExactSteps:
    def __init__(self,state):
        assert state.route == 'R0' and state.spec['alpha'] == 0

""")
cut('        if self.pending is not None:', '        if k not in MILESTONES:')
s=s.replace('        freeze()',"""        assert group=='R0' and (prev.ROOT/'T1/logs/complete.json').is_file()""")
p.write_text(s.replace('(320000,330000)','(330000,)'))

p=here/'pilot_04_collection/runtime04.py'
s=p.read_text().replace("runtime03.calibration()['alpha']",'0.')
cut('    if not path.exists():','    st=path.stat()')
p.write_text(s)
p=here/'pilot_04_collection/train04.py'
s=p.read_text().replace("if state.updates in state.spec['milestones']:", "if state.updates==END:")
s=s.replace("for s in state.spec['milestones'])","for s in (END,))")
p.write_text(s)
p=here/'pilot_05_ego/runtime05.py'
s=p.read_text().replace("manifests=ROOT.parent/'manifests'","manifests=ROOT.parent.parent/'manifests'")
cut('    for cohort in COHORTS:', 'def digest', '\n\n')
s=s.replace("sdc_replay_evaluations=21,all_vehicle_evaluations=6","evaluation_after_correction=True")
p.write_text(s)
p=here/'pilot_05_ego/train05.py'
s=p.read_text()
cut('    record=ROOT/', 'class ExactSteps',"""    state.avg.validate()
    if state.updates==START:
        import torch
        assert all(torch.equal(v,state.avg.shadow[k]) for k,v in state.avg.online.items())


""")
p.write_text(s)
