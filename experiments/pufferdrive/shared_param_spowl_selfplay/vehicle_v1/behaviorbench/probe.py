import prepare as q
import time,os
from pathlib import Path
from pufferlib.ocean.benchmark import extract_benchmark as ex
import numpy as np
def main():
    s=q.shard(0)
    fn=s if s.exists() else Path(str(s)+'_.gstmp')
    with fn.open('rb') as f:
        for i in range(4):
            t=time.perf_counter()
            sc=q.read_one(f);sid=sc.scenario_id
            skip=q.has_3d(sc)
            if skip:
                print('skip',i,skip)
                continue
            p=q.root/f'testing_{i}.bin'
            count=q.materialize(sc,p,i,s.name)
            t1=time.perf_counter()
            scene=ex.load_binary_file(str(p))
            print('test',i,sid,skip,scene.num_objects,count,'edges','convert s',round(t1-t,4))
            for j in range(scene.num_objects):
                out=ex.compute_interactivity_score_v2(scene,10.,j)
                if out:
                    print(i,j,scene.entities[j].entity_id,out['interactivity_score'],'scored s',round(time.perf_counter()-t1,4))
                    break
if __name__=='__main__':main()
