"""Private cache and read-only binding to the accepted vehicle_v1 binaries."""
import os, sys, runpy
from pathlib import Path
root = Path(__file__).resolve().parent
sys.path.insert(0,str(root))
def activate():
    import common_sp
    old=common_sp.ensure_cache_env
    def cache():
        common_sp.CACHE_DIR=root/'build/cache'
        return old()
    common_sp.ensure_cache_env=cache
    cache()
    import vehicle_v1.build_vehicle as build
    for lib in ('native_state.so','ddr_bridge_all.so','binding.cpython-310-x86_64-linux-gnu.so'):
        assert (build.BUILD/lib).is_file()
    build.compile_native=lambda:None
    import vehicle_v1.env as env
    env._private_bridge.__globals__.update(BUILD=root/'build',_compile=lambda:build.BUILD/'ddr_bridge_all.so')
    env.cv6_env._compile=lambda:build.BUILD/'ddr_bridge_all.so'
    out=env.cv6_env.cv4
    write=out.atomic_write_json
    def redirect(path, data):
        if path.name=='training_scene_isolation.json':
            assert data==common_sp.read_json(root.parent/'configs'/path.name)
            return write(root/'configs'/path.name,data)
        return write(path,data)
    out.atomic_write_json=redirect
    env.install()
    env.bridge()
    sys.path.insert(0,str(root))
if __name__=='__main__':
    sys.argv.pop(0)
    if not sys.argv[0].startswith(('history','stats02','report02','summarize','train_summary','manifest02','queue02')):
        activate()
        os.chdir(root)
    if sys.argv[0]=='-c':
        sys.argv.pop(0)
        exec(sys.argv[0])
    elif sys.argv[0]=='-':
        exec(sys.stdin.read())
    else: runpy.run_path(sys.argv[0],run_name='__main__')
