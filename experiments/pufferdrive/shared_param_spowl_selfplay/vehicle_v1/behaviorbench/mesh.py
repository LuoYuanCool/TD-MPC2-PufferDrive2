"""Vectorize ScenarioMax's box mesh construction, retaining original FCL collision checks.
The change only applies to preprocessing. Set BB_MESH=0 to use the original routine.
"""
import numpy as np
import trimesh
def mesh(segments,height=2.0,width=0.2):
    if not len(segments):return trimesh.Trimesh()
    a=np.asarray(segments,dtype=np.float64)
    start=a[:,0];d=a[:,1]-start
    length=np.linalg.norm(d,axis=1)
    valid=length>1e-10
    if not np.any(valid):return trimesh.Trimesh()
    start=start[valid]; length=length[valid]; u=d[valid]/length[:,None]
    angle=np.arctan2(u[:,1],u[:,0])
    c=np.cos(angle)[:,None];s=np.sin(angle)[:,None]
    base=trimesh.creation.box(extents=[1.,width,height])
    base.apply_translation([.5,0.,0.])
    vx,vy,vz=np.asarray(base.vertices).T
    x=length[:,None]*vx
    vs=np.empty((len(start),len(vx),3),dtype=np.float64)
    vs[:,:,0]=c*x-s*vy
    vs[:,:,1]=s*x+c*vy
    vs[:,:,2]=vz
    vs+=start[:,None,:]
    tri=np.asarray(base.faces)[None,:,:]+len(vx)*np.arange(len(start))[:,None,None]
    return trimesh.Trimesh(vertices=vs.reshape(-1,3),faces=tri.reshape(-1,3),process=False)
def install():
    import scenariomax.unified_to_gpudrive.utils as g
    g.generate_mesh=mesh
def road_features(features):
    """Match ScenarioMax roadgraph for WOMD, reusing the checked height test."""
    from scenariomax.unified_to_gpudrive.converter import roadgraph as r
    from scipy.spatial import cKDTree
    roads=[];edges=[];pieces=[]
    for sid,feature in features.items():
        typ=feature['type']
        if typ in r.FILTERED_ROAD_TYPES:continue
        k=next((k for k in ('polyline','polygon','position') if k in feature),None)
        if not k:continue
        arr=np.atleast_2d(feature[k])
        assert arr.shape[1]==3
        road=dict(id=int(sid) if sid.isdigit() else len(roads),type=r._map_type_to_mapfeature(typ),
                  map_element_id=r.TYPE_MAPPING.get(typ,0),geometry=[dict(x=x,y=y,z=z) for x,y,z in arr])
        if 'ROAD_EDGE' in typ:
            pieces.append(arr)
            seq=[list(p) for p in arr]
            edges.extend([[p,q] for p,q in zip(seq,seq[1:])])
        roads.append(road)
    if pieces:
        pts=np.concatenate(pieces)
        pairs=cKDTree(pts[:,:2]).query_pairs(.200001,output_type='ndarray')
        if len(pairs):
            delta=pts[pairs[:,0]]-pts[pairs[:,1]]
            dist=np.linalg.norm(delta[:,:2],axis=1)
            if np.any((dist>0)&(dist<.2)&(np.abs(delta[:,2]).astype(float)>.2)):
                return None,None
    return roads,edges
def install_fast():
    from scenariomax.unified_to_gpudrive.converter import roadgraph as r
    install()
    r.convert_map_features=road_features
