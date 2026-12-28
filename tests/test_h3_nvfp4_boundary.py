"""CPU regression checks for the self-contained NVFP4 boundary review fixes.

Every case must reject without loading the compiled library: the autouse
fixture makes _build.get_lib and _build.ensure_built explode, and the custom
ops validate arguments before native_call is ever reached.
"""

import ctypes
import re
import sys
from pathlib import Path

import pytest
import torch

from musubi_tuner.minimax_h3.nvfp4 import _build, linear, quant  # noqa: F401 - linear registers fp4_mm


@pytest.fixture(autouse=True)
def no_native_load(monkeypatch):
    def explode(device):
        raise AssertionError("native library must not load in boundary tests")

    monkeypatch.setattr(_build, "get_lib", explode)
    monkeypatch.setattr(_build, "ensure_built", explode)


def _quant_args(x_dtype=torch.bfloat16):
    x = torch.zeros(128, 256, dtype=x_dtype)
    o = torch.zeros(128, 128, dtype=torch.uint8)
    s = torch.zeros(128, 16, dtype=torch.float8_e4m3fn)
    t = torch.zeros((), dtype=torch.float32)
    amax = torch.zeros((), dtype=torch.float32)
    return o, s, t, x, amax


def _rht_args():
    x = torch.zeros(128, 256, dtype=torch.bfloat16)
    h = torch.zeros(16, 128, dtype=torch.bfloat16)
    o = torch.zeros(128, 128, dtype=torch.uint8)
    s = torch.zeros(128, 16, dtype=torch.float8_e4m3fn)
    t = torch.zeros((), dtype=torch.float32)
    scratch = torch.zeros(128 * 256 // 16, dtype=torch.bfloat16)
    max_scale = torch.empty((), dtype=torch.uint32)
    return o, s, t, scratch, max_scale, h, x


def _requant_args():
    x = torch.zeros(256, 64, dtype=torch.uint8)
    h = torch.zeros(16, 128, dtype=torch.bfloat16)
    o = torch.zeros(128, 128, dtype=torch.uint8)
    s = torch.zeros(128, 16, dtype=torch.float8_e4m3fn)
    t = torch.zeros((), dtype=torch.float32)
    x_scales = torch.zeros(256, 8, dtype=torch.float8_e4m3fn).view(torch.uint8)
    x_ts = torch.zeros((), dtype=torch.float32)
    scratch = torch.zeros(256 * 64 // 8, dtype=torch.bfloat16)
    max_scale = torch.empty((), dtype=torch.uint32)
    return o, s, t, scratch, max_scale, h, x, x_scales, x_ts


def test_custom_ops_isolated_to_h3nvfp4_namespace():
    ops = torch.ops.h3nvfp4
    for name in ("four_six", "rtn", "eden", "rht128_eden", "had128_requant", "fp4_mm"):
        assert callable(getattr(ops, name)), name
        assert str(getattr(ops, name).default._schema).startswith("h3nvfp4::")
    # The negative check is only meaningful when no real quartet2 package could
    # have registered those ops itself.
    if "quartet2" not in sys.modules:
        assert not hasattr(torch.ops.quartet2, "four_six")
        assert not hasattr(torch.ops.quartet2, "fp4_mm")


def test_seed_ops_take_int_seed_not_tensor():
    for name in ("eden", "rht128_eden", "had128_requant"):
        schema = str(getattr(torch.ops.h3nvfp4, name).default._schema)
        assert "SymInt seed" in schema, schema


@pytest.mark.parametrize("op_name", ["four_six", "rtn"])
@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda a: a, "must be a CUDA tensor"),
        (lambda a: a[:3] + (a[3].float(),) + a[4:], "x must be torch.bfloat16"),
        (lambda a: a[:3] + (a[3].flatten(),) + a[4:], "x must be 2-D"),
        (lambda a: a[:3] + (a[3].t(),) + a[4:], "x must be contiguous"),
        (lambda a: (a[0].view(torch.uint16),) + a[1:], "o must be an 8-bit type"),
        (lambda a: (a[0][:64],) + a[1:], "o must pack"),
        (lambda a: a[:1] + (torch.zeros(128, 8, dtype=torch.float8_e4m3fn),) + a[2:], "s must hold"),
        (lambda a: a[:2] + (a[2].reshape(1),) + a[3:], "t must be 0-D"),
        (lambda a: a[:2] + (a[2].to(torch.bfloat16),) + a[3:], "t must be torch.float32"),
        (lambda a: a[:4] + (a[4].to(torch.float64),) + a[5:], "amax must be torch.float32"),
        (lambda a: a[:4] + (torch.empty(0, dtype=torch.float32),) + a[5:], "amax must contain at least one value"),
        (lambda a: a[:3] + (torch.zeros(64, 64, dtype=torch.bfloat16),) + a[4:], "divisible by 128"),
    ],
    ids=[
        "cpu-valid",
        "x-dtype",
        "x-dims",
        "x-contig",
        "o-esize",
        "o-shape",
        "s-capacity",
        "t-dims",
        "t-dtype",
        "amax-dtype",
        "amax-empty",
        "x-div",
    ],
)
def test_quant_ops_reject_bad_inputs_without_native_load(op_name, mutate, match):
    o, s, t, x, amax = _quant_args()
    o, s, t, x, amax = mutate((o, s, t, x, amax))
    with pytest.raises(RuntimeError, match=match):
        getattr(torch.ops.h3nvfp4, op_name)(o, s, t, x, amax, 1.0)


def test_quant_ops_reject_scale_aliasing_amax():
    o, s, t, x, amax = _quant_args()
    with pytest.raises(RuntimeError, match="must not alias"):
        torch.ops.h3nvfp4.four_six(o, s, amax, x, amax, 1.0)


def test_eden_op_rejects_cpu_and_validates_int_seed():
    o, s, t, x, amax = _quant_args()
    with pytest.raises(RuntimeError, match="must be a CUDA tensor"):
        torch.ops.h3nvfp4.eden(o, s, t, x, amax, 1.0, 5)
    with pytest.raises((TypeError, RuntimeError)):
        torch.ops.h3nvfp4.eden(o, s, t, x, amax, 1.0, torch.zeros((), dtype=torch.int64))


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda a: a, "must be a CUDA tensor"),
        (lambda a: a[:6] + (torch.zeros(128, 64, dtype=torch.bfloat16),), "divisible by 128"),
        (lambda a: a[:5] + (torch.zeros(8, 128, dtype=torch.bfloat16),) + a[6:], "16x128 hadamard"),
        (lambda a: (torch.zeros(128, 64, dtype=torch.uint8),) + a[1:], "o must have shape"),
        (lambda a: a[:1] + (torch.zeros(128, 8, dtype=torch.float8_e4m3fn),) + a[2:], "s must have shape"),
        (lambda a: a[:3] + (torch.zeros(100, dtype=torch.bfloat16),) + a[4:], "scratch_scales must hold"),
        (lambda a: a[:3] + (torch.zeros(2048, dtype=torch.float32),) + a[4:], "scratch_scales must be torch.bfloat16"),
        (lambda a: a[:4] + (torch.zeros((), dtype=torch.int32),) + a[5:], "scratch_max must be torch.uint32"),
        (lambda a: a[:4] + (torch.zeros(2, dtype=torch.uint32),) + a[5:], "scratch_max must be 0-D"),
    ],
    ids=[
        "cpu-valid",
        "x-div",
        "h-numel",
        "o-shape",
        "s-shape",
        "scratch-capacity",
        "scratch-dtype",
        "max-dtype",
        "max-dims",
    ],
)
def test_rht128_eden_rejects_bad_inputs_without_native_load(mutate, match):
    args = mutate(_rht_args())
    with pytest.raises(RuntimeError, match=match):
        torch.ops.h3nvfp4.rht128_eden(*args, 7, 6.0, 256.0, False)


def test_rht128_eden_transpose_shape_rules():
    o, s, t, scratch, max_scale, h, x = _rht_args()
    o_t = torch.zeros(256, 64, dtype=torch.uint8)
    s_t = torch.zeros(256, 8, dtype=torch.float8_e4m3fn)
    # Valid transpose layout on CPU: only the device check may fire.
    with pytest.raises(RuntimeError, match="must be a CUDA tensor"):
        torch.ops.h3nvfp4.rht128_eden(o_t, s_t, t, scratch, max_scale, h, x, 7, 6.0, 256.0, True)
    # The untransposed output must be rejected under transpose=True.
    with pytest.raises(RuntimeError, match="o must have shape"):
        torch.ops.h3nvfp4.rht128_eden(o, s, t, scratch, max_scale, h, x, 7, 6.0, 256.0, True)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda a: a, "must be a CUDA tensor"),
        (lambda a: a[:6] + (torch.zeros(128, 32, dtype=torch.uint8),) + a[7:], "packed cols by 64"),
        (lambda a: a[:6] + (torch.zeros(256, 64, dtype=torch.bfloat16),) + a[7:], "x must be torch.uint8"),
        (lambda a: (torch.zeros(128, 64, dtype=torch.uint8),) + a[1:], "o must have shape"),
        (lambda a: a[:7] + (torch.zeros(256, 4, dtype=torch.uint8),) + a[8:], "x_group_scales must have shape"),
        (lambda a: a[:8] + (torch.zeros(1, dtype=torch.float32),) + a[9:], "x_tensor_scale must be 0-D"),
        (lambda a: a[:3] + (torch.zeros(100, dtype=torch.bfloat16),) + a[4:], "scratch_scales must hold"),
    ],
    ids=["cpu-valid", "x-div", "x-dtype", "o-shape", "xgs-shape", "xts-dims", "scratch-capacity"],
)
def test_rht128_requant_rejects_bad_inputs_without_native_load(mutate, match):
    args = mutate(_requant_args())
    with pytest.raises(RuntimeError, match=match):
        torch.ops.h3nvfp4.had128_requant(*args, 7, 6.0, 256.0)


def test_check_meta_rejects_non_tensor():
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        quant._check_meta("not-a-tensor", "x", "op")


def test_resolve_seed_draws_once_from_cpu_generator(monkeypatch):
    calls = []
    real_randint = torch.randint

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_randint(*args, **kwargs)

    monkeypatch.setattr(torch, "randint", spy)
    torch.manual_seed(0)
    value = quant._resolve_seed(None, "op")
    assert calls and calls[0].get("device") == "cpu"
    torch.manual_seed(0)
    expected = int(real_randint(0, 2**32, (), dtype=torch.int64).item())
    assert value == expected


def test_public_rht_helpers_consume_exactly_one_cpu_draw():
    h = torch.zeros(16, 128, dtype=torch.bfloat16)
    x = torch.zeros(128, 256, dtype=torch.bfloat16)
    xq = torch.zeros(256, 64, dtype=torch.uint8)
    xgs = torch.zeros(256, 8, dtype=torch.float8_e4m3fn)
    xts = torch.zeros((), dtype=torch.float32)

    for call in (
        lambda: quant.rht128_quant_eden(h=h, x=x),
        lambda: quant.rht128_requant(h=h, x=xq, x_group_scales=xgs, x_tensor_scale=xts),
    ):
        torch.manual_seed(0)
        torch.randint(0, 2**32, (), dtype=torch.int64)
        second = torch.randint(0, 2**32, (), dtype=torch.int64)
        torch.manual_seed(0)
        with pytest.raises(AssertionError):
            call()
        assert torch.equal(torch.randint(0, 2**32, (), dtype=torch.int64), second)


def test_resolve_seed_accepts_int_and_cpu_scalar_tensor():
    assert quant._resolve_seed(123, "op") == 123
    tensor = torch.tensor(2**40 + 5, dtype=torch.int64)
    assert quant._resolve_seed(tensor, "op") == 2**40 + 5


@pytest.mark.parametrize(
    "seed, exc, match",
    [
        (torch.tensor(1.5), RuntimeError, "CPU int64 scalar"),
        (torch.zeros(1, dtype=torch.int64), RuntimeError, "CPU int64 scalar"),
        (torch.zeros((), dtype=torch.int32), RuntimeError, "CPU int64 scalar"),
        (1.5, TypeError, "must be an int"),
        ("5", TypeError, "must be an int"),
        (2**63, RuntimeError, "must fit in int64"),
        (-(2**63) - 1, RuntimeError, "must fit in int64"),
        (-(2**63), None, None),
    ],
    ids=["float-tensor", "non-scalar", "int32-tensor", "float", "str", "overflow", "underflow", "int64-min"],
)
def test_resolve_seed_rejects_bad_values(seed, exc, match):
    if exc is None:
        assert quant._resolve_seed(seed, "op") == seed
    else:
        with pytest.raises(exc, match=match):
            quant._resolve_seed(seed, "op")


def test_ctypes_signatures_match_exported_arity_and_seed_by_value():
    csrc = Path(quant.__file__).resolve().parent / "csrc" / "h3nvfp4_abi.cu"
    text = csrc.read_text(encoding="utf-8")
    for name, signature in _build._NativeLib._SIG.items():
        match = re.search(rf'extern "C" const char\* {name}\(([^)]*)\)', text)
        assert match is not None, name
        params = [p for p in match.group(1).split(",") if p.strip()]
        assert len(signature) == len(params), (name, len(signature), len(params))
    assert "const long*" not in text
    for name, index in (("h3nvfp4_eden_fp4", 6), ("h3nvfp4_rht128_eden", 7), ("h3nvfp4_rht128_requant", 9)):
        signature = _build._NativeLib._SIG[name]
        assert signature[index] is ctypes.c_longlong, name


def test_cache_root_resolves_to_absolute(tmp_path, monkeypatch):
    monkeypatch.setenv("H3_NVFP4_CACHE", "relative-cache-dir")
    root = _build._cache_root()
    assert root.is_absolute() and root.name == "relative-cache-dir"
    monkeypatch.delenv("H3_NVFP4_CACHE")
    root = _build._cache_root()
    assert root.is_absolute() and root.name == "nvfp4"


def test_quant_layout_padded_rejects_overlapping_outputs():
    x = torch.empty((1, 128), dtype=torch.bfloat16)
    o = torch.empty((128, 64), dtype=torch.uint8)
    s_overlap = o.flatten()[:1024]
    t = torch.empty((), dtype=torch.float32)
    amax = torch.ones((), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="o must not alias s"):
        quant._check_quant_layout_padded("four_six_fp4_padded", o, s_overlap, t, x, amax)
