# Copyright (c) 2025-2026, IST Austria, developed by Erik Schultheis
# SPDX-License-Identifier: Apache-2.0
#
# Vendored from Quartet-II (github.com/IST-DASLab/Quartet-II) @5f2a47e8 with the
# h3-tuner current-stream port. Modifications: the nanobind/DLPack call is
# replaced by a ctypes call into the lazily compiled libh3nvfp4.so; `fn` is the
# exported entry-point name resolved on the target device. Device discovery,
# the torch.cuda.device guard, the explicit current-stream capture and
# Tensor.record_stream lifetime handling are unchanged from the port. Unlike
# upstream, host tensors are rejected outright: the raw-pointer ABI cannot
# distinguish them from device pointers, and the only CPU argument upstream
# had (the int64 seed) now crosses the boundary by value.

import ctypes

import torch

from . import _build


def native_call(fn, *args, **kwargs):
    if "stream" in kwargs:
        raise TypeError("stream is supplied by native_call")

    device = None
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor) and value.is_cuda:
            if device is None:
                device = value.device
            elif value.device != device:
                raise ValueError("native call arguments must be on one CUDA device")
    if device is None:
        raise ValueError("native call requires a CUDA tensor")

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        if isinstance(fn, str):
            if fn in ("rht128_eden", "rht128_eden_padded", "rht128_requant"):
                # The device guard and the native launch cache must use the same ordinal.
                kwargs["device"] = device.index
            fn = getattr(_build.get_lib(device), fn)

        def convert(value):
            if isinstance(value, torch.Tensor):
                if not value.is_cuda:
                    raise ValueError(f"native call arguments must be CUDA tensors ({value.device} is not)")
                value.record_stream(stream)
                return ctypes.c_void_p(value.data_ptr())
            return value

        converted_args = tuple(convert(value) for value in args)
        converted_kwargs = {key: convert(value) for key, value in kwargs.items()}
        return fn(*converted_args, **converted_kwargs, stream=stream.cuda_stream)


def ensure_built(device) -> None:
    """Compile and load the shared library for this device ahead of probing."""
    _build.get_lib(torch.device(device))
