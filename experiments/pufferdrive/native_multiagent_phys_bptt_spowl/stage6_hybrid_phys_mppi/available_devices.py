"""Expose only physical GPU 1 after a new CUDA context can use the expected bus."""
import ctypes as ct
import os
import subprocess
import sys

GPU_UUID = "GPU-bb5138c2-a687-fffd-5731-2e707d1cfd97"
GPU_BUS = "0000:82:00.0"

def probe():
    driver = ct.CDLL("libcuda.so.1")
    count, device = ct.c_int(), ct.c_int()
    ctx = ct.c_void_p()
    addr = ct.create_string_buffer(32)
    if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)) or count.value != 1:
        return False
    if driver.cuDeviceGet(ct.byref(device), 0) or driver.cuDeviceGetPCIBusId(addr, len(addr), device):
        return False
    if addr.value.decode().lower() != GPU_BUS or driver.cuDevicePrimaryCtxRetain(ct.byref(ctx), device):
        return False
    return driver.cuDevicePrimaryCtxRelease_v2(device) == 0

if __name__ == "__main__":
    if "--probe" in sys.argv:
        sys.exit(0 if probe() else 1)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU_UUID)
    if subprocess.run([sys.executable, __file__, "--probe"], env=env, timeout=30).returncode == 0:
        print(GPU_UUID)
