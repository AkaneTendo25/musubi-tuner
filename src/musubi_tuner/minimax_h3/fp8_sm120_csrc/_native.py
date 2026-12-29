# SPDX-License-Identifier: Apache-2.0
"""Stream-ordered FP8 attention gradient kernels."""

import ctypes as ct
import logging
import os
import threading
from pathlib import Path

import torch

from . import _build

_log = logging.getLogger(__name__)
_lock = threading.RLock()
_ready: dict[int, tuple[Path, ct.CDLL]] = {}
_failed: set[int] = set()


def ensure_built(device: torch.device | str = "cuda") -> Path:
    """Warm the library and opt-in dynamic shared memory before graph capture."""
    with torch.cuda.device(device), _lock:
        index = torch.cuda.current_device()
        if index not in _ready:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up native attention before graph capture")
            arch = _build._ARCHES.get(torch.cuda.get_device_capability(index))
            if os.name != "posix" or arch is None:
                raise RuntimeError("Native FP8 backward requires Linux SM120/121")
            path = _build.build(arch)
            lib = ct.CDLL(str(path))
            lib.h3_setup.argtypes = []
            lib.h3_setup.restype = ct.c_int
            argtypes = [
                ct.POINTER(ct.c_void_p),
                *([ct.c_int] * 3),
                *([ct.c_longlong] * 3),
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
            ]
            for entry in (
                lib.h3_backward,
                lib.h3_backward_dkdv,
                lib.h3_backward_dq,
            ):
                entry.argtypes = argtypes
                entry.restype = ct.c_int
            if status := lib.h3_setup():
                raise RuntimeError(f"FP8 attention CUDA setup failed ({status})")
            _ready[index] = path, lib
            _failed.discard(index)
        return _ready[index][0]


def _library(device: torch.device) -> ct.CDLL | None:
    index = device.index
    if index in _ready:
        return _ready[index][1]
    if index in _failed or os.name != "posix" or torch.cuda.get_device_capability(device) not in _build._ARCHES:
        return None
    with _lock:
        if index in _failed or torch.cuda.is_current_stream_capturing():
            return None
        try:
            ensure_built(device)
        except Exception as exc:
            _failed.add(index)
            _log.warning("Native FP8 attention setup failed, falling back to Triton: %s", exc)
            return None
        return _ready[index][1]


def _validate(tensors: tuple[torch.Tensor, ...]) -> tuple[int, int, int]:
    dq, dk, dv = tensors[13:]
    if dq.ndim != 4 or dq.shape[3] != 128 or min(dq.shape) < 1:
        raise ValueError("Expected positive [B,S,H,128] outputs")
    b, s, h, _ = dq.shape
    m = (s + 127) // 128 * 128
    if b * h * m > 2**31 - 1:
        raise ValueError("TMA coordinates exceed int32")
    if dq.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Expected FP16 or BF16 gradients")
    normal = (b, h, m, 128)
    trans = (b, h, 128, m)
    scales = (b, h, m // 128)
    stats = (b, h, m)
    shapes = (normal, trans, normal, trans, normal, normal, trans, scales, scales, (b, h), scales, stats, stats)
    for i, t in enumerate(tensors):
        shape = shapes[i] if i < 13 else dq.shape
        dtype = torch.float8_e4m3fn if i < 7 else torch.float32 if i < 13 else dq.dtype
        if t.shape != shape or t.device != dq.device:
            raise ValueError(f"Tensor {i} must have shape {shape} on {dq.device}")
        if t.dtype != dtype:
            raise TypeError(f"Tensor {i} must have dtype {dtype}")
        if i < 13 and not t.is_contiguous():
            raise ValueError(f"Tensor {i} must be contiguous")
        if i < 7 and t.data_ptr() % 16:
            raise ValueError("TMA requires 16-byte alignment")
    if dq.stride(-1) != 1 or dk.stride() != dq.stride() or dv.stride() != dq.stride():
        raise ValueError("Expected matching output strides and unit last stride")
    if not dq.is_cuda:
        raise ValueError("Expected CUDA tensors")
    return b, s, h


def try_backward(*tensors: torch.Tensor, hadamard: bool) -> bool:
    """Inputs q,qt,k,kt,v,do,dot,qs,ks,vs,dos,lse,delta followed by dq,dk,dv."""
    if os.environ.get("H3_FP8_ATTN_NATIVE_BWD", "1") == "0":
        return False
    device = tensors[0].device
    with torch.cuda.device(device):
        lib = _library(device)
        if lib is None:
            return False
        b, s, h = _validate(tensors)
        stream = torch.cuda.current_stream(device)
        for t in tensors:
            t.record_stream(stream)
        ptrs = (ct.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))
        dq = tensors[13]
        status = lib.h3_backward(
            ptrs, b, s, h, *dq.stride()[:3], int(hadamard), int(dq.dtype == torch.bfloat16), stream.cuda_stream
        )
        if status:
            raise RuntimeError(f"Native FP8 attention launch failed ({status})")
        return True
