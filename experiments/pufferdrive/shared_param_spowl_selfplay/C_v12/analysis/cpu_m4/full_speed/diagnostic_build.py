from setup_m4 import *
D=OUT/'diagnostic_native'
def build():
    D.mkdir(exist_ok=True)
    # No M1 DDR counterfactual or historical build lock. Only pre/post entities and contacts.
    src=ROOT/'build/native'
    drive=(src/'drive_observed_all.h').read_text()
    for anchor,line in [('int collision_check(Drive *env, int agent_idx) {',(ORIG/'monitor.h').read_text()),
                        ('            car_collided_with_index = index;', '            all_contacts(env,agent_idx,index);'),
                        ('    cv6_capture_motion(env);','    record_entities(env,18);')]:
        assert drive.count(anchor)==1
        drive=drive.replace(anchor,line+'\n'+anchor)
    drive=drive.replace('    record_all_agents(env);','    record_all_agents(env);\n    mon=NULL;')
    census=(OUT/'census.h').read_text()
    census=census[:census.index('/* Check the raw')]+(OUT/'absence.h').read_text()+census[census.index('/* Read every'):]
    for anchor,rep in [
        ('void c_step(Drive *env) {', '\n'.join([(OUT/'motion.h').read_text(),(OUT/'edge.h').read_text(),census])+'\nvoid c_step(Drive *env) {\n    record_entities(env,0); m4_absent(env); m4_motion_pre(env);'),
        ('    cv6_capture_motion(env);','    cv6_capture_motion(env);\n    m4_edges(env);'),
        ('    record_all_agents(env);','    m4_motion_end(env);\n    record_all_agents(env);')]:
        assert drive.count(anchor)==1,anchor
        drive=drive.replace(anchor,rep)
    (D/'drive_observed_all.h').write_text(drive)
    bridge=(src/'ddr_bridge_all.c').read_text().replace('        c_step(env);','        mon=buffers+i*32;\n        c_step(env);')
    bridge+="""
API void snapshot(Drive **envs, int n, const unsigned char *live, float *out) {
    for (int i=0; i<n; ++i) if(live[i]) {
        mon=(Lane)out+i*32;
        record_entities(envs[i],0);
        mon=NULL;
    }
}
"""
    (D/'ddr_bridge_all.c').write_text(bridge)
    ray=PUFFER/'raylib-5.5_linux_amd64'
    cmd='gcc -O2 -flto=1 -fPIC -fwrapv -DNDEBUG -shared -fopenmp -fvisibility=hidden -ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,-Bsymbolic-functions -Wno-unused-result -Wno-implicit-function-declaration'.split()
    for inc in [D,src,PUFFER/'pufferlib/ocean/drive',ray/'include',sysconfig.get_path('include')]:
        cmd+=['-I',str(inc)]
    subprocess.run(cmd+[str(D/'ddr_bridge_all.c'),str(ray/'lib/libraylib.a'),'-lm','-o',str(D/'observer.part')],check=True)
    (D/'observer.part').replace(D/'observer.so')

def prepare():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.getpriority(os.PRIO_PROCESS,0)>=15
    assert torch.get_num_threads()==2 and torch.get_num_interop_threads()==1 and not torch.cuda.is_initialized()
    cv.BUILD=D
    build()
    lib=collect.bridge(False)
    lib.bind_records.argtypes=[ct.c_void_p,ct.c_int]
    lib.bind_records.restype=None
    lib.m4_motion_scan.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.m4_motion_scan.restype=None
    lib.m4_census.argtypes=[ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.m4_census.restype=ct.c_int
    print('private env diagnostics CPU nice',os.getpriority(os.PRIO_PROCESS,0),'threads',torch.get_num_threads(),groups())
    return lib

