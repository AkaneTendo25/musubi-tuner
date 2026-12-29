# SPDX-License-Identifier: Apache-2.0
"""Lazy Linux nvcc build. No toolchain or GPU discovery at import time."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

_CSRC = Path(__file__).resolve().parent / "csrc"
_ARCHES = {(12, 0): "120a", (12, 1): "121a"}
_LIB = "libh3fp8attn.so"


def _find_nvcc() -> Path:
    for key in ("H3_FP8_ATTN_NVCC", "H3_NVFP4_NVCC", "CUDA_HOME", "CUDA_PATH"):
        if value := os.getenv(key):
            path = Path(value).expanduser()
            if key.startswith("CUDA_"):
                path = path / "bin" / "nvcc"
            if path.is_file():
                return path.resolve()
    if found := shutil.which("nvcc"):
        return Path(found).resolve()
    raise FileNotFoundError("Set H3_FP8_ATTN_NVCC to a CUDA toolkit nvcc")


def _flags(arch: str) -> list[str]:
    return [
        "-std=c++20",
        "-O3",
        "--use_fast_math",
        "-lineinfo",
        "-Xcompiler",
        "-fPIC",
        "-gencode",
        f"arch=compute_{arch},code=sm_{arch}",
        "-Xptxas=-v",
        "-shared",
        "--cudart",
        "static",
    ]


def _source_key(report: str, arch: str) -> str:
    digest = hashlib.blake2b(digest_size=20, person=b"h3-fp8-attn-v1")
    digest.update("\0".join([report, *_flags(arch)]).encode())
    for path in sorted(_CSRC.glob("*.cu*")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build(arch: str) -> Path:
    nvcc = _find_nvcc()
    report = subprocess.check_output([str(nvcc), "--version"], text=True, timeout=15)
    root = Path(os.getenv("H3_FP8_ATTN_CACHE") or Path.home() / ".cache" / "musubi_tuner" / "fp8_sm120")
    dest = root.expanduser().resolve() / _source_key(report, arch) / _LIB
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    cuda = nvcc.parent.parent
    libs = [cuda / "lib64", cuda / "lib", cuda / "targets" / "x86_64-linux" / "lib"]
    search = [f"-L{p}" for p in libs + [p / "stubs" for p in libs] if p.is_dir()]
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        result = subprocess.run(
            [str(nvcc), *_flags(arch), str(_CSRC / "h3fp8attn_abi.cu"), *search, "-lcuda", "-lrt", "-lpthread", "-ldl", "-o", _LIB],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=240,
        )
        if result.returncode:
            raise RuntimeError(f"nvcc sm_{arch} failed: {result.stdout[-500:]} {result.stderr[-3000:]}")
        (Path(tmp) / "ptxas.log").write_text(result.stderr, encoding="utf-8")
        os.replace(Path(tmp) / "ptxas.log", dest.with_suffix(".log"))
        os.replace(Path(tmp) / _LIB, dest)
    return dest
