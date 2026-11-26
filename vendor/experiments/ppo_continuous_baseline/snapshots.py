"""Checkpoint live native workers through PufferLib's existing notify channel."""
import ctypes as ct
import os
import pickle
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pufferlib.vector as vector
from pufferlib.ocean.drive import drive
from policy import ROOT

STAGE = ROOT / "build/worker-state"
INDEX = None
ORIGINAL_WORKER = vector._worker_process
ARRAYS = ("observations", "actions", "rewards", "terminals", "truncations", "masks")
lib = ct.CDLL(str(ROOT / "build/native_state.so"))
lib.snapshot_bytes.argtypes = [ct.c_void_p]
lib.snapshot_bytes.restype = ct.c_size_t
lib.snapshot_copy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
lib.libc_rng.argtypes = [ct.c_void_p, ct.c_int]
lib.libc_rng.restype = None


@contextmanager
def maps(batch):
    original = drive.binding.shared
    drive.binding.shared = lambda **kw: (batch["offsets"], batch["maps"], len(batch["maps"]))
    try:
        yield
    finally:
        drive.binding.shared = original


def native_copy(ptr, data=None):
    size = lib.snapshot_bytes(ptr)
    block = ct.create_string_buffer(size)
    if data is not None:
        if len(data) != size:
            raise ValueError("Different native scene size on resume")
        block.raw = data
    if not lib.snapshot_copy(ptr, block, size, data is not None):
        raise ValueError("Different scene track order on resume")
    return block.raw if data is None else None


def rng_copy(data=None):
    block = ct.create_string_buffer(128)
    if data is not None:
        block.raw = data
    lib.libc_rng(block, data is not None)
    return block.raw


def capture(env):
    return dict(maps=env.map_ids, offsets=env.agent_offsets, tick=env.tick,
                actors=[native_copy(p) for p in env.env_ids],
                arrays={k: getattr(env, k).copy() for k in ARRAYS},
                numpy=np.random.get_state(), python=random.getstate(), libc=rng_copy())


def restore(env, state):
    with maps(state):
        env.resample_maps()
    for ptr, data in zip(env.env_ids, state["actors"], strict=True):
        native_copy(ptr, data)
    for k, a in state["arrays"].items():
        getattr(env, k)[:] = a
    env.tick = state["tick"]
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    rng_copy(state["libc"])


def notify(env):
    path = STAGE / f"{INDEX}.pkl"
    if (STAGE / "restore").is_file():
        with path.open("rb") as f:
            restore(env, pickle.load(f))
    else:
        with path.open("wb") as f:
            pickle.dump(capture(env), f, protocol=5)


def worker(*args):
    global INDEX
    INDEX = args[10]
    ORIGINAL_WORKER(*args)


def install():
    STAGE.mkdir(parents=True, exist_ok=True)
    drive.Drive.notify = notify
    vector._worker_process = worker


def wait_for(vec, check):
    until = time.monotonic() + 180
    while not check():
        if any(not p.is_alive() for p in vec.processes) or time.monotonic() > until:
            raise RuntimeError("Native worker checkpoint handshake failed")
        time.sleep(0.008)


def workers(vec, backup=None):
    # No steps are issued between updates. Preserve outstanding infos without awaiting a new rollout.
    wait_for(vec, lambda: (vec.buf["semaphores"] >= vector.MAIN).all())
    for i, pipe in enumerate(vec.recv_pipes):
        if vec.buf["semaphores"][i] == vector.INFO and i not in vec.ready_workers:
            vec.infos[i] = pipe.recv()
            vec.buf["semaphores"][i] = vector.MAIN
    flag = STAGE / "restore"
    files = [STAGE / f"{i}.pkl" for i in range(vec.num_workers)]
    if backup is None:
        flag.unlink(missing_ok=True)
    else:
        for f, data in zip(files, backup["workers"], strict=True):
            f.write_bytes(data)
        flag.touch()
    vec.notify()
    wait_for(vec, lambda: not vec.buf["notify"].any())
    if backup is None:
        result = dict(workers=[f.read_bytes() for f in files], ready=vec.ready_workers.copy(),
                      waiting=vec.waiting_workers.copy(), infos=vec.infos.copy(), initialized=vec.initialized)
    else:
        vec.ready_workers = backup["ready"]
        vec.waiting_workers = backup["waiting"]
        vec.infos = backup["infos"]
        vec.initialized = backup["initialized"]
        result = None
    for f in files:
        f.unlink()
    flag.unlink(missing_ok=True)
    return result
