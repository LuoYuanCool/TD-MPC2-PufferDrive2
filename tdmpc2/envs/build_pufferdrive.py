import argparse
from pathlib import Path
import shutil
import subprocess
import sysconfig
from tempfile import TemporaryDirectory

import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("pufferdrive", type=Path)
args = parser.parse_args()
repo = args.pufferdrive.resolve()
here = Path(__file__).resolve().parent
raylib = repo / "raylib-5.5_linux_amd64"
extension = here / f"_pufferdrive_sdc{sysconfig.get_config_var('EXT_SUFFIX')}"
with TemporaryDirectory(prefix=".pufferdrive-build-", dir=here) as directory:
    native = Path(directory)
    shutil.copyfile(repo / "pufferlib/ocean/drive/drive.h", native / "drive.h")
    subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p0", "-i", str(here / "pufferdrive_sdc.patch")],
                   cwd=native, check=True)
    temporary = native / extension.name
    subprocess.run([
        "gcc", "-O3", "-shared", "-fPIC", "-fopenmp", "-DPLATFORM_DESKTOP", "-Wl,-Bsymbolic-functions",
        f"-I{native}", f"-I{np.get_include()}", f"-I{sysconfig.get_path('include')}", f"-I{raylib / 'include'}",
        str(here / "pufferdrive_native.c"), str(raylib / "lib/libraylib.a"), "-lm", "-ldl", "-o", str(temporary),
    ], check=True)
    temporary.replace(extension)
