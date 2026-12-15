"""One cached compilation for the native reduction trees on SM90."""

import ctypes
import fcntl
import functools
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import torch


def cache_root():
    path = Path("/tmp") / ("ouro-fast-" + str(os.getuid()))
    path.mkdir(mode=0o700, exist_ok=True)
    s = path.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_mode & 0o077 or s.st_uid != os.getuid():
        raise PermissionError(
            f"Expected a private cache owned by the current user at {path}"
        )
    return path


@functools.lru_cache(maxsize=1)
def compile_norms():
    source = Path(__file__).with_name("ordered.cu")
    compiler = (
        os.environ.get("NVCC")
        or shutil.which("nvcc")
        or "/usr/local/cuda-12.4/bin/nvcc"
    )
    flags = [
        "-O3",
        "-arch=sm_90",
        "-std=c++17",
        "--shared",
        "-Xcompiler=-fPIC",
        "--fmad=false",
        "--cudart=shared",
    ]
    version = subprocess.check_output([compiler, "--version"])
    key = hashlib.sha256(
        source.read_bytes() + version + str(flags).encode()
    ).hexdigest()
    root = cache_root()
    path = root / (key + ".so")
    with (root / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.is_file():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                out = Path(tmp) / "ordered.so"
                subprocess.run(
                    [compiler, *flags, str(source), "-o", str(out)], check=True
                )
                os.replace(out, path)
        lib = ctypes.CDLL(str(path))
    P = ctypes.c_void_p
    I = ctypes.c_int
    lib.single.argtypes = [P, P, P, P, I, I, P]
    lib.pair.argtypes = [P, P, P, P, P, P, I, I, P]
    lib.single.restype = lib.pair.restype = I
    return lib


def _check(x, w):
    if (
        not x.is_cuda
        or x.device != w.device
        or x.device.index != torch.cuda.current_device()
        or not x.is_contiguous()
        or not w.is_contiguous()
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.size(-1) != 2048
        or w.shape != (2048,)
        or x.data_ptr() % 8
    ):
        raise ValueError(
            "Expected aligned contiguous BF16 input and 2048 weights on current CUDA device"
        )
    return x.numel() // 2048


def rms(x, w):
    rows = _check(x, w)
    width = 32 if rows >= 128 else {1: 512, 4: 128, 8: 64}[rows]
    out = torch.empty_like(x)
    code = compile_norms().single(
        x.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
        None,
        rows,
        width,
        torch.cuda.current_stream().cuda_stream,
    )
    if code:
        raise RuntimeError(f"CUDA ordered RMS error {code}")
    return out


def both(x, w, res, w2):
    rows = _check(x, w)
    if res.shape != x.shape or _check(res, w2) != rows:
        raise ValueError("Residual shape mismatch")
    width = {1: 512, 4: 128, 8: 64}[rows]
    out = torch.empty_like(x)
    nxt = torch.empty_like(x)
    code = compile_norms().pair(
        x.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
        w2.data_ptr(),
        nxt.data_ptr(),
        res.data_ptr(),
        rows,
        width,
        torch.cuda.current_stream().cuda_stream,
    )
    if code:
        raise RuntimeError(f"CUDA ordered paired RMS error {code}")
    return out, nxt
