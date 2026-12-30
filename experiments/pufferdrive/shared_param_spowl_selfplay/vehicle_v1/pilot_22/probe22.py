"""Locked diagnostic and independent confirmation cohorts. Endpoint continuation."""
from worker import *
from locate import find
from types import SimpleNamespace
class Frozen(Cycle):
    def __init__(self,arm,k):
        super().__init__('probe',None,k,{},s.digest(find(arm,k)))
        self.cohort='diagnostic';self.arm=arm
    def make(self):
        ids=s.load(root/'split.json')[self.cohort]
        path=root/'bulk'/'newprobe'/self.cohort/f'{self.arm}_{self.k}.pt'
        if path.exists():assert torchload(path)['sha']==self.sha;return
        env=s.environment([s.roster[ids[0]]],s.TROOT)
        try:s.install(s.get(find(self.arm,self.k))['model'],env.envs[0])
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
        assert len(ids)==512 and len(self.base)==512
        info=dict(search=2048,verification=self.stats['runs']-2048,arm=self.arm,k=self.k,sha=self.sha,cohort=self.cohort,counts=dict(self.stats),n=len(allpairs),
             rescue=sum(p['side']=='rescue' for p in allpairs),seconds=time.monotonic()-self.begin)
        s.dump(path.with_suffix('.json'),info)
        s.save(path,dict(**info,pairs=allpairs))
        print('PROBE',info)


if __name__=='__main__':
    import eval_cache
    eval_cache.use(s)
    s.enforce_strict_fp32(s.EVAL_SEED,label='probe22')
    torch.set_num_threads(1);s.device='cpu'
    (root/'bulk/newprobe/diagnostic').mkdir(exist_ok=True,parents=True)
    for arm in sys.argv[2:]:
        assert arm in ('D20','F','U','E','UE')
        Frozen(arm,int(sys.argv[1])).make()
