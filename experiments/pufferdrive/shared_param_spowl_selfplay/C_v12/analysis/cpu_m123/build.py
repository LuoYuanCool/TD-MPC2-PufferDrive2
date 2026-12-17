from base import *
import subprocess, sysconfig
from cv6_env import PUFFER
D=OUT/'native'
D.mkdir(exist_ok=True)
src=ROOT/'build/native'
def generate(file, changes=()):
    s=(src/file).read_text()
    for anchor,edit in changes:
        assert s.count(anchor)==1,anchor
        s=s.replace(anchor,edit)
    (D/file).write_text(s)
def before(anchor,s):return (anchor,s+'\n'+anchor)
generate('drive_observed_all.h',[
    before("    record_all_agents(env);", """    for(int s=0;s<env->active_agent_count;s++){
        Entity *a=&env->entities[idx(env,s)];
        if(a->metrics_array[REACHED_GOAL_IDX]>0 && hypotf(mon[s][25],mon[s][26])>0 && !a->vx && !a->vy)mon[s][149]=1;
    }"""),
    before('int collision_check(Drive *env, int agent_idx) {',(OUT/'monitor.h').read_text()),
    before('            car_collided_with_index = index;', '            all_contacts(env,agent_idx,index);'),
    before('    cv6_capture_motion(env);','    record_entities(env,18);'),
    ('    record_all_agents(env);','    record_all_agents(env);\n    mon=NULL;')])
generate('ddr_bridge_all.c',[before('        c_step(env);','        mon=buffers+i*32; record_entities(env,0);')])
generate('cv6_hooks.h',[before('        if (actual==route) life->history=h;', (OUT/'rescore.h').read_text())])
generate('pufferdrive_ddr_v1.h',[
   before('        float dx = other->x - ego->x, dy = other->y - ego->y, dvx = other->vx - vx, dvy = other->vy - vy;', '        if(flags)flags[i]+=1;'),
   before('            *min_ttc = fminf', '''            if(flags)flags[i]+=2;
            if(scores && ddr_ttc(ego,other,dx,dy,dvx,dvy,p->ttc_horizon_s)<*min_ttc)scores[13]=i;'''),
   before('        *lead_limit = fminf', '''        if(flags)flags[i]+=4;
        if(scores && fmaxf(0,limit)<*lead_limit)scores[0]=i;''')])
for f in ['cv6_probe.h','native_hooks_all.h']:generate(f)
ray=PUFFER/'raylib-5.5_linux_amd64'
cmd='gcc -O2 -flto=1 -fPIC -fwrapv -DNDEBUG -shared -fopenmp -fvisibility=hidden -ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,-Bsymbolic-functions -Wno-unused-result -Wno-implicit-function-declaration'.split()
for inc in [D,PUFFER/'pufferlib/ocean/drive',ray/'include',sysconfig.get_path('include')]:cmd+=['-I',str(inc)]
subprocess.run(cmd+[str(D/'ddr_bridge_all.c'),str(ray/'lib/libraylib.a'),'-lm','-o',str(D/'observer.so')],check=True)
