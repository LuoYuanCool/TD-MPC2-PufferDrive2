"""Pilot34. Pure reference functions, no optimizer and no policy loading.
All outcomes use 0 success, 1 collision, 2 offroad, 3 timeout.
A bundle is one verified simulation from a common root, never an oracle per-car union.
"""
def pick_bundle(base, runs):
    """base and the outcome of each run are dictionaries indexed by vehicle.
    runs: (name, outcomes, switched, actually_changed_frames)
    Require success for active teachers. Only changed controls get direct imitation.
    """
    choices=[]
    for name, y, switched, n in runs:
        if set(y)!=set(base) or any(i not in (0,1,2,3) for i in list(y.values())+list(base.values())):
            raise ValueError('incompatible roster or event')
        donors=set(switched)
        if not donors or not donors.issubset(base) or n<=0:continue
        if any(y[i] for i in donors):continue
        lost=[i for i in base if base[i]==0 and y[i]!=0]
        inc=[i for i in base if base[i] not in (1,2) and y[i] in (1,2)]
        gained=[i for i in base if base[i]!=0 and y[i]==0]
        if not gained or lost or inc:continue
        # Target-level counterfactual tests determine necessity at a later step.
        choices.append(((-len(gained),len(donors),n,name),dict(name=name,teach=sorted(donors),rescued=sorted(gained))))
    return min(choices,key=lambda v:v[0])[1] if choices else None


