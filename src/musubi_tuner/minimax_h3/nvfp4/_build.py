# SPDX-License-Identifier: Apache-2.0
"""Lazy single-toolchain build for the vendored H3 NVFP4 shared library.

The .so is compiled with the nvcc already on the machine (no CMake, ninja,
scikit-build or package downloads) into a user cache directory and loaded via
ctypes. Nothing is built or loaded at import time; importing this module or the
rest of the package is always safe on CPU-only BF16 paths.

Cache layout:  <H3_NVFP4_CACHE or ~/.cache>/musubi_tuner/nvfp4/<key>/
where <key> deterministically covers the vendored sources, the nvcc version
output, the target SM arch and the compile flags. Builds run in a private
temporary directory inside the same filesystem and the finished library is
published with os.replace, so a partially written file is never observed and
concurrent builders producing identical content cannot corrupt each other.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import torch

_CSRC = Path(__file__).resolve().parent / "csrc"
_COMPILE_SOURCES = (
    "h3nvfp4_abi.cu",
    "round_four_six.cu",
    "round_eden_fp4.cu",
    "rht128_eden.cu",
    "rht128_requant.cu",
    "group_transform_and_eden.cu",
)
_KEY_SOURCES = _COMPILE_SOURCES + ("had128_utils.cuh", "strided_iter.cuh", "utils.cuh", "vec.cuh")
_LIB_NAME = "libh3nvfp4.so"
_KEY_VERSION = 1

# The vendored kernels need SM90+-class features (TMA, mma bf16); the upstream
# build targeted the arch-specific 'a' variants accepted by the H3 gate.
_ARCHES = {(10, 0): "100a", (10, 3): "103a", (12, 0): "120a"}

_MISSING_NVCC = (
    'the Quartet-II NVFP4 runtime needs the CUDA toolkit compiler "nvcc" '
    "(CUDA 12.9+ / 13.x for SM120a) but none was found. Install the CUDA toolkit, "
    "or set the environment variable H3_NVFP4_NVCC to the absolute nvcc path "
    "(CUDA_HOME / CUDA_PATH and PATH are also searched). Ordinary BF16 training "
    "does not require it; this error only appears with --h3_quartet2_ffn."
)

_LIBS: dict[str, "_NativeLib"] = {}
_LIB_LOCK = threading.Lock()


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=180)


def _find_nvcc() -> Path:
    candidates: list[Path] = []
    override = os.environ.get("H3_NVFP4_NVCC")
    if override:
        candidates.append(Path(override))
    found = shutil.which("nvcc")
    if found:
        candidates.append(Path(found))
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root) / "bin" / "nvcc")
    candidates += (Path("/usr/local/cuda/bin/nvcc"), Path("/opt/cuda/bin/nvcc"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise RuntimeError(_MISSING_NVCC)


def _nvcc_report(nvcc: Path) -> str:
    try:
        result = _run([str(nvcc), "--version"], _CSRC)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"cannot run the configured nvcc at {nvcc}: {exc}") from exc
    if result.returncode != 0:
        raise RuntimeError(f"cannot run the configured nvcc at {nvcc}: {result.stderr.strip()[-400:]}")
    return result.stdout


def _toolkit_dirs(nvcc: Path) -> tuple[Path, list[Path]]:
    root = nvcc.parent.parent
    lib_candidates = [
        root / "lib64",
        root / "lib",
        root / "lib64" / "stubs",
        root / "lib" / "stubs",
        root / "targets" / "x86_64-linux" / "lib",
        root / "targets" / "x86_64-linux" / "lib" / "stubs",
    ]
    return root, [path for path in lib_candidates if path.is_dir()]


def _cache_root() -> Path:
    override = os.environ.get("H3_NVFP4_CACHE")
    if override:
        # A relative override would make the published .so path CWD-dependent
        # and ctypes.CDLL would resolve it against whatever directory happens
        # to be current at load time; pin it to an absolute path instead.
        return Path(override).expanduser().resolve()
    return (Path.home() / ".cache" / "musubi_tuner" / "nvfp4").resolve()


def _source_key(nvcc_report: str, arch: str) -> str:
    digest = hashlib.blake2b(digest_size=20, person=b"h3-nvfp4-src-v1")
    digest.update(_KEY_VERSION.to_bytes(2, "little"))
    digest.update(arch.encode())
    digest.update(nvcc_report.encode())
    for name in _KEY_SOURCES:
        digest.update(name.encode())
        digest.update((_CSRC / name).read_bytes())
    for flag in _compile_flags(arch):
        digest.update(flag.encode())
    return digest.hexdigest()


def _compile_flags(arch: str) -> list[str]:
    return [
        "-std=c++20",
        "-O3",
        "--use_fast_math",
        "-lineinfo",
        "-Xcompiler",
        "-fPIC",
        "-gencode",
        f"arch=compute_{arch},code=sm_{arch}",
    ]


def _compile(nvcc: Path, arch: str, destination: Path) -> None:
    root, lib_dirs = _toolkit_dirs(nvcc)
    include_flags = ["-I", str(_CSRC), "-I", str(root / "include"), "-I", str(root / "include" / "cccl")]
    flags = _compile_flags(arch)
    objects: list[Path] = []
    for name in _COMPILE_SOURCES:
        obj = destination / (name + ".o")
        command = [str(nvcc), *flags, *include_flags, "-c", str(_CSRC / name), "-o", str(obj)]
        result = _run(command, destination)
        if result.returncode != 0:
            raise RuntimeError(
                f"h3 nvfp4 build failed compiling {name} for sm_{arch} with {nvcc}\n"
                f"command: {' '.join(command)}\n{result.stdout[-1500:]}{result.stderr[-3000:]}"
            )
        objects.append(obj)
    lib = destination / _LIB_NAME
    link = [str(nvcc), "-shared", "-o", str(lib), *(str(obj) for obj in objects), "--cudart", "static"]
    for directory in lib_dirs:
        link += ["-L", str(directory)]
    link += ["-lcuda", "-lrt", "-lpthread", "-ldl"]
    result = _run(link, destination)
    if result.returncode != 0:
        raise RuntimeError(
            f"h3 nvfp4 build failed linking {_LIB_NAME} for sm_{arch} with {nvcc}\n"
            f"command: {' '.join(link)}\n{result.stdout[-1500:]}{result.stderr[-3000:]}"
        )


def ensure_built(device: torch.device) -> Path:
    """Return the compiled library path for this device, building it if needed."""
    if os.name != "posix":
        raise RuntimeError("the Quartet-II NVFP4 runtime is currently supported on Linux only")
    device = torch.device(device)
    capability = torch.cuda.get_device_capability(device)
    arch = _ARCHES.get(tuple(capability))
    if arch is None:
        raise RuntimeError(f"Quartet-II NVFP4 kernels are only ported for SM100a/103a/120a, not SM{capability[0]}{capability[1]}")
    nvcc = _find_nvcc()
    key = _source_key(_nvcc_report(nvcc), arch)
    target_dir = _cache_root() / key
    lib = target_dir / _LIB_NAME
    if lib.is_file():
        return lib
    staging_parent = _cache_root()
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".build-{key[:16]}-", dir=staging_parent))
    try:
        _compile(nvcc, arch, staging)
        built = staging / _LIB_NAME
        target_dir.mkdir(parents=True, exist_ok=True)
        os.replace(built, lib)
        try:
            (target_dir / "meta.json").write_text(
                json.dumps({"arch": f"sm_{arch}", "nvcc": str(nvcc), "key": key, "nvcc_version": _nvcc_report(nvcc)}, indent=2)
                + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return lib


class _NativeLib:
    """ctypes binding: raw tensor pointers, int64 scalars by value, and the
    caller's current stream. Argument validation lives in quant.py."""

    _VP = ctypes.c_void_p
    _LL = ctypes.c_longlong
    _DB = ctypes.c_double
    _IN = ctypes.c_int
    _SIG = {
        "h3nvfp4_four_six_fp4": [_VP, _VP, _VP, _VP, _VP, _DB, _LL, _LL, _VP],
        "h3nvfp4_four_six_fp4_padded": [_VP, _VP, _VP, _VP, _VP, _DB, _LL, _LL, _LL, _VP],
        "h3nvfp4_rtn_fp4": [_VP, _VP, _VP, _VP, _VP, _DB, _LL, _LL, _VP],
        "h3nvfp4_eden_fp4": [_VP, _VP, _VP, _VP, _VP, _DB, _LL, _LL, _LL, _VP],
        "h3nvfp4_rht128_eden": [_VP, _VP, _VP, _VP, _VP, _VP, _VP, _LL, _LL, _LL, _DB, _DB, _IN, _IN, _VP],
        "h3nvfp4_rht128_eden_padded": [_VP, _VP, _VP, _VP, _VP, _VP, _VP, _LL, _LL, _LL, _LL, _DB, _DB, _IN, _IN, _VP],
        "h3nvfp4_rht128_requant": [_VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _LL, _LL, _LL, _DB, _DB, _IN, _VP],
    }

    def __init__(self, path: Path):
        self.path = path
        try:
            self._dll = ctypes.CDLL(str(path))
        except OSError as exc:
            raise RuntimeError(f"cannot load the compiled NVFP4 library {path}: {exc}") from exc
        for name, signature in self._SIG.items():
            function = getattr(self._dll, name)
            function.restype = ctypes.c_char_p
            function.argtypes = signature

    @staticmethod
    def _check(name: str, error) -> None:
        if error is not None:
            raise RuntimeError(f"h3 nvfp4 {name} failed: {error.decode('utf-8', 'replace')}")

    def four_six_fp4(self, y, s, global_scale, x, amax, scale_override, rows, cols, *, stream):
        self._check(
            "four_six_fp4",
            self._dll.h3nvfp4_four_six_fp4(y, s, global_scale, x, amax, scale_override, rows, cols, ctypes.c_void_p(stream)),
        )

    def four_six_fp4_padded(self, y, s, global_scale, x, amax, scale_override, padded_rows, valid_rows, cols, *, stream):
        self._check(
            "four_six_fp4_padded",
            self._dll.h3nvfp4_four_six_fp4_padded(
                y, s, global_scale, x, amax, scale_override, padded_rows, valid_rows, cols, ctypes.c_void_p(stream)
            ),
        )

    def rtn_fp4(self, y, s, global_scale, x, amax, scale_override, rows, cols, *, stream):
        self._check(
            "rtn_fp4", self._dll.h3nvfp4_rtn_fp4(y, s, global_scale, x, amax, scale_override, rows, cols, ctypes.c_void_p(stream))
        )

    def eden_fp4(self, y, s, global_scale, x, amax, scale_override, seed, rows, cols, *, stream):
        self._check(
            "eden_fp4",
            self._dll.h3nvfp4_eden_fp4(y, s, global_scale, x, amax, scale_override, seed, rows, cols, ctypes.c_void_p(stream)),
        )

    def rht128_eden(
        self, y, s, global_scale, scratch, max_scale, h, x, seed, rows, cols, *, fp4_max, fp8_max, transpose, device, stream
    ):
        self._check(
            "rht128_eden",
            self._dll.h3nvfp4_rht128_eden(
                y,
                s,
                global_scale,
                scratch,
                max_scale,
                h,
                x,
                seed,
                rows,
                cols,
                fp4_max,
                fp8_max,
                int(transpose),
                device,
                ctypes.c_void_p(stream),
            ),
        )

    def rht128_eden_padded(
        self,
        y,
        s,
        global_scale,
        scratch,
        max_scale,
        h,
        x,
        seed,
        padded_rows,
        valid_rows,
        cols,
        *,
        fp4_max,
        fp8_max,
        transpose,
        device,
        stream,
    ):
        self._check(
            "rht128_eden_padded",
            self._dll.h3nvfp4_rht128_eden_padded(
                y,
                s,
                global_scale,
                scratch,
                max_scale,
                h,
                x,
                seed,
                padded_rows,
                valid_rows,
                cols,
                fp4_max,
                fp8_max,
                int(transpose),
                device,
                ctypes.c_void_p(stream),
            ),
        )

    def rht128_requant(
        self,
        y,
        s,
        global_scale,
        scratch,
        max_scale,
        h,
        x,
        x_scales,
        x_global_scale,
        seed,
        rows,
        cols,
        *,
        fp4_max,
        fp8_max,
        device,
        stream,
    ):
        self._check(
            "rht128_requant",
            self._dll.h3nvfp4_rht128_requant(
                y,
                s,
                global_scale,
                scratch,
                max_scale,
                h,
                x,
                x_scales,
                x_global_scale,
                seed,
                rows,
                cols,
                fp4_max,
                fp8_max,
                device,
                ctypes.c_void_p(stream),
            ),
        )


def get_lib(device: torch.device) -> _NativeLib:
    device = torch.device(device)
    capability = tuple(torch.cuda.get_device_capability(device))
    arch = _ARCHES.get(capability)
    if arch is None:
        raise RuntimeError(f"Quartet-II NVFP4 kernels are only ported for SM100a/103a/120a, not SM{capability[0]}{capability[1]}")
    lib = _LIBS.get(arch)
    if lib is None:
        with _LIB_LOCK:
            lib = _LIBS.get(arch)
            if lib is None:
                lib = _NativeLib(ensure_built(device))
                _LIBS[arch] = lib
    return lib
