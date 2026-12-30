from save26 import *
from collections import defaultdict
import io
os.chdir(HOME)
n=int(sys.argv[1])
path=from_file(n)
with lock('check'):
 o=Session(path,defaultdict(io.StringIO))
 try:
    r=o.tick(probe=True)
    r['proof']['world_moments']=fingerprint(o.ag.optim.state_dict())
    r['proof']['scale']=fingerprint(o.ag.scale.state_dict())
    print('SHADOW',n+1,r['move'],r['h1diag'],r['value'].get('impact'),r['aux'],flush=True)
    write(root/f'proof/shadow{n+1}.json',r)
 finally:o.env.close()
