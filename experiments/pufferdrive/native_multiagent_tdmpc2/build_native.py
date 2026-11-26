"""Build an isolated copy of official c_step with read-only target observations."""
from pathlib import Path
import subprocess
from paths import ROOT, PUFFER

def build():
    source = PUFFER / "pufferlib/ocean/drive"
    build_dir = ROOT / "build"
    binary = build_dir / "native_batch.so"
    inputs = [source / "drive.h", ROOT / "native_hooks.h", ROOT / "native_batch.c", Path(__file__)]
    if binary.exists() and binary.stat().st_mtime > max(p.stat().st_mtime for p in inputs):
        return
    text = inputs[0].read_text()
    inserts = [
        ("void c_step(Drive *env) {", '#include "native_hooks.h"\nvoid c_step(Drive *env) {'),
        ("env->logs[i].lane_alignment_rate = lane_aligned;\n    }\n", "env->logs[i].lane_alignment_rate = lane_aligned;\n    }\n    record_target(env);\n"),
        ("        add_log(env);\n        c_reset(env);", "        save_target_observation(env);\n        add_log(env);\n        c_reset(env);"),
    ]
    for old,new in inserts:
        if text.count(old) != 1:
            raise ValueError(f"Missing native lifecycle hook {old}")
        text = text.replace(old,new)
    (build_dir / "drive_observed.h").write_text(text)
    ray = PUFFER / "raylib-5.5_linux_amd64"
    tmp = binary.with_suffix(".tmp")
    subprocess.run(["gcc","-O2","-flto","-fPIC","-fwrapv","-DNDEBUG","-shared","-fopenmp",
                    "-fvisibility=hidden","-ffunction-sections","-fdata-sections","-Wl,--gc-sections",
                    "-Wl,-Bsymbolic-functions","-Wno-unused-result","-Wno-implicit-function-declaration",
                    "-I",str(build_dir),"-I",str(ROOT),"-I",str(source),"-I",str(ray/"include"),
                    str(ROOT/"native_batch.c"),str(ray/"lib/libraylib.a"),"-lm","-o",str(tmp)],check=True)
    tmp.replace(binary)

if __name__ == "__main__":
    build()
