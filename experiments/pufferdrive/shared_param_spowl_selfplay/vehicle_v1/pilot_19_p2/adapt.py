"""Only applied to private Pilot19 copies."""
def adapt(name,s):
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,(name,a)
        s=s.replace(a,b)
    if name=='pilot_model.py':
        sub('    _tapped = None','''    _tapped = None
    flags19 = None
    def add(self,td):
        super().add(td)
        if hasattr(self,'extra') and int(td['collection_world_step'][0])>=10000:
            self.extra.enqueue(td,self.queue[-1],self.flags19)
''')
    if name=='train.py':
        sub('        env = VehicleEnv(cfg0.drive_map_dir',"""        from train02 import frozen_training_pool
        from vehicle_v1.env import cv6_env
        from unittest.mock import patch
        with patch.object(cv6_env.cv4,'training_pool',frozen_training_pool):
            env = VehicleEnv(cfg0.drive_map_dir""")
        sub('            del saved',"""            from extra19 import Extra
            extra=Extra(learner,replay,saved,out)
            del saved""")
        sub('obj = dict(**weights(), optimizer=',"obj = dict(**weights(), extra19=extra.state(), optimizer=")
        sub('                stats, gradients = learner.update',"""                extra.before(updates,batch)
                stats, gradients = learner.update""")
        sub('                if learner.task_diag is not None:',"""                extra.after(updates,stats)
                if learner.task_diag is not None:""")
        sub('            periodic = due is not None','            periodic = due is not None or updates%4000==0')
        sub('            if updates in (100000,300000):',"""            if updates in (10000,50000):
                link_once(resume,ck/f'resume-{updates:08d}.pt')
            if updates in (100000,300000):""")
        sub('        if not fresh_run or fork:',"        assert not fresh_run or fork, 'must use a shared parent checkpoint'\n        if not fresh_run or fork:")
    if name=='train02.py':
        sub('        rep.restore(saved[\'replay\'])',"""        rep.restore(saved['replay'])
        from extra19 import Extra
        self.extra=Extra(learner,rep,saved,out)""")
        sub('return dict(**self.weights(),optimizer=', 'return dict(**self.weights(),extra19=self.extra.state(),optimizer=')
        sub('            with self.monitor.capture(record):','            self.extra.before(self.updates,batch)\n            with self.monitor.capture(record):')
        sub('            self.updates=k','            self.extra.after(self.updates,stats)\n            self.updates=k')
    if name=='train_marks.py':
        sub('        wrote = super()._commit_slot','        replay.flags19=self.flags[i,s]\n        wrote = super()._commit_slot')
    return s
