"""Locked diagnostic and independent confirmation cohorts. Read-only H continuation."""
from worker import *
from locate import find
from types import SimpleNamespace
class Frozen(Cycle):
    def __init__(self,which,k):
        super().__init__('probe',None,k,{},s.digest(find('H',k)))
        self.cohort=which
    def make(self):
        ids=s.load(root/'split.json')[self.cohort]
        path=root/'heldout'/self.cohort/f'{self.k}.pt'
        if path.exists():assert torchload(path)['sha']==self.sha;return
        env=s.environment([s.roster[ids[0]]],s.TROOT)
        try:s.install(s.get(find('H',self.k))['model'],env.envs[0])
        finally:env.close()
        self.rng=np.random.default_rng(191212)
        self.limit=10**6
        self.uniform(ids)
        self.stats['uniform_flips']=len(self.offers)
        for r in self.run([self.trial(self.base[m],i) for i,m in enumerate(ids)]):self.offer(r)
        # All flipped maps, one preordered offer per map. No training-side map count ceiling.
        offers={}
        for r in self.offers:offers.setdefault(r['m'],r)
        allpairs=[]
        for j in range(0,len(offers),4):
            self.pairs=[];self.offers=list(offers.values())[j:j+4]
            self.locate()
            allpairs.extend(self.pairs)
        assert len(allpairs)==len(offers)
        info=dict(k=self.k,sha=self.sha,cohort=self.cohort,counts=dict(self.stats),n=len(allpairs),
             rescue=sum(p['side']=='rescue' for p in allpairs),seconds=time.monotonic()-self.begin)
        s.dump(path.with_suffix('.json'),info)
        s.save(path,dict(**info,pairs=allpairs))
        print('PROBE',info)

if __name__=='__main__':
    s.enforce_strict_fp32(s.EVAL_SEED,label='probe20')
    torch.set_num_threads(1);s.device='cpu'
    for key in sys.argv[1:]:
        which,k=key.split('-')
        Frozen(which,int(k)).make()
