"""Audit candidate tags without changing the old sampler or any policy."""
from probe_actor import *
from collections import Counter
import ast,inspect
def main():
    src=(P/'packet29.py').read_text()
    fn=next(f for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name=='score_roots')
    text=ast.get_source_segment(src,fn)
    line='dx,dy=cars[:,:,0]*200,cars[:,:,1]*200'
    assert text.count(line)==1
    refs={}
    for key,p in [('native',P.parent/'pilot_05_ego/build/native/drive.h'),('benchmark',B/'upstream/pufferlib/ocean/drive/drive.h')]:
        ls=p.read_text().splitlines()
        refs[key]=[f'{i} {l.strip()}' for i,l in enumerate(ls,1) if 'rel_goal_x * 0.005f' in l or 'rel_x * 0.02f' in l or 'rel_y * 0.02f' in l]
        assert len(refs[key])==3
    # Directly reproduce the two masks for every eligible (at least three steps ahead) factual row.
    cfg=js(J/'packet/130000.json')
    path=J/'packet/raw_130000.pt'
    assert sha(path)==cfg['raw_sha']
    rows=torch.load(path,weights_only=False,map_location='cpu')[:96]
    out=dict(references=refs,source_sha=sha(P/'packet29.py'),packet_sha=cfg['raw_sha'],maps=len(rows),eligible_frames=sum(max(0,r['T']-3) for r in rows),actual_chosen_tags=dict(Counter(r['tag'] for r in cfg['roots'])))
    for tag in ['following_brake','cross_yield','avoid']:
        stats=[]
        for r in rows:
            x=r['x'][:-3];a=r['a'][:-3];cars=x[:,8:225].reshape(len(x),31,7)
            def mask(scale):
                dx,dy=cars[:,:,0]*scale,cars[:,:,1]*scale
                near=((dx>0)&(dx<28)&(abs(dy)<2.5)).any(1)
                crossing=((abs(dx)<20)&(abs(dy)>2.5)&(abs(dy)<15)).any(1)
                return {'following_brake':near&(a[:,0]<0),'cross_yield':crossing&(a[:,0]<0),'avoid':(near|crossing)&(abs(a[:,1])>.04)}[tag]
            a0,b=mask(200),mask(50)
            stats.append((a0.sum(),b.sum(),(a0&b).sum(),a0.any(),b.any()))
        out[tag]=dict(zip(['legacy_frames','metric_frames','common_frames','legacy_maps','metric_maps'],map(int,np.array(stats).sum(0))))
    save('units.json',out)
    print(out)
if __name__=='__main__':main()
