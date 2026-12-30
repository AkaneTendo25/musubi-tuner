# SPDX-License-Identifier: Apache-2.0
"""Offline fragment contracts and real, fallback-proof SM120 backward tests."""

import ctypes as ct
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from musubi_tuner.minimax_h3 import fp8_sm120_attention as attn
from musubi_tuner.minimax_h3.attention_cache import AttentionCache
from musubi_tuner.minimax_h3.fp8_sm120_csrc import _build, _native


def test_source_key(monkeypatch, tmp_path):
    key = _build._source_key
    base = key("13.0", "120a")
    assert base == key("13.0", "120a")
    assert base != key("13.1", "120a")
    assert base != key("13.0", "121a")
    monkeypatch.setattr(_build, "_CSRC", tmp_path)
    src = tmp_path / "kernel.cuh"
    src.write_text("one")
    before = key("13.0", "120a")
    src.write_text("two")
    assert before != key("13.0", "120a")


def test_nvcc_search(monkeypatch, tmp_path):
    monkeypatch.delenv("CUDA_PATH", raising=False)
    paths = [tmp_path / "primary", tmp_path / "secondary", tmp_path / "bin" / "nvcc", tmp_path / "fallback"]
    for p in paths:
        p.parent.mkdir(exist_ok=True)
        p.touch()
    monkeypatch.setenv("H3_FP8_ATTN_NVCC", str(paths[0]))
    monkeypatch.setenv("H3_NVFP4_NVCC", str(paths[1]))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(_build.shutil, "which", lambda _: str(paths[3]) if paths[3].exists() else None)
    for p in paths:
        assert _build._find_nvcc() == p.resolve()
        p.unlink()
    with pytest.raises(FileNotFoundError):
        _build._find_nvcc()


def _args(seq=17):
    m = (seq + 127) // 128 * 128
    normal = torch.empty(1, 2, m, 128, dtype=torch.float8_e4m3fn)
    trans = torch.empty(1, 2, 128, m, dtype=normal.dtype)
    scale = torch.empty(1, 2, m // 128)
    stats = torch.empty(1, 2, m)
    out = torch.empty(1, seq, 2, 128, dtype=torch.bfloat16)
    return (
        normal,
        trans,
        normal,
        trans,
        normal,
        normal,
        trans,
        scale,
        scale,
        torch.empty(1, 2),
        scale,
        stats,
        stats,
        out,
        out,
        out,
    )


def test_validation():
    args = _args(129)
    with pytest.raises(ValueError, match="CUDA"):
        _native._validate(args)
    with pytest.raises(ValueError, match="positive"):
        _native._validate(_args(0))
    with pytest.raises(TypeError, match="dtype"):
        _native._validate((args[0].float(), *args[1:]))
    with pytest.raises(ValueError, match="shape"):
        _native._validate((args[1], *args[1:]))
    with pytest.raises(ValueError, match="contiguous"):
        _native._validate((args[1].transpose(-1, -2), *args[1:]))
    with pytest.raises(ValueError, match="strides"):
        _native._validate((*args[:13], *(torch.empty(1, 129, 2, 256, dtype=torch.bfloat16)[..., ::2],) * 3))

    # Optional transpose slots (1, 3, 6) may be None when native PTX backward is active;
    # required tensors must still reject None.
    opt_none = tuple(None if i in (1, 3, 6) else t for i, t in enumerate(args))
    with pytest.raises(ValueError, match="CUDA"):
        _native._validate(opt_none)
    for req_idx in (0, 2, 4, 5, 13):
        bad = list(opt_none)
        bad[req_idx] = None
        with pytest.raises(ValueError, match="None"):
            _native._validate(tuple(bad))


def test_is_backward_available_and_fallback_materializes_transposes(monkeypatch):
    a = _args()
    assert _native.is_backward_available(torch.device("cpu")) is False
    monkeypatch.setenv("H3_FP8_ATTN_NATIVE_BWD", "0")
    assert _native.is_backward_available(torch.device("cuda:0")) is False

    # Force skip-transpose path on, pretend native is available during quantization,
    # then make try_backward return False to exercise Triton transpose materialization.
    monkeypatch.setenv("H3_FP8_ATTN_NATIVE_BWD", "1")
    monkeypatch.setenv("H3_FP8_ATTN_SKIP_NATIVE_TRANS", "1")
    from musubi_tuner.minimax_h3 import fp8_sm120_csrc

    monkeypatch.setattr(fp8_sm120_csrc, "is_backward_available", lambda _dev: True)
    monkeypatch.setattr(fp8_sm120_csrc, "try_backward", lambda *_a, **_kw: False)
    monkeypatch.setattr(attn, "_ensure_triton_allocator", lambda: None)
    monkeypatch.setattr(attn, "_quant_bshd_fp8_pad", lambda *args, **kwargs: (a[5], None, a[10], 128))
    captured_dkdv = []
    captured_dq = []
    delta_k = Mock()
    monkeypatch.setattr(attn, "_bwd_delta_bshd_kernel", {(2, 2): delta_k, (1, 2): delta_k}, raising=False)
    dkdv_fn = lambda *ka, **kw: captured_dkdv.append(ka)
    dq_fn = lambda *ka, **kw: captured_dq.append(ka)
    monkeypatch.setattr(attn, "_bwd_dkdv_tma_kernel", {(2, 2): dkdv_fn, (1, 2): dkdv_fn}, raising=False)
    monkeypatch.setattr(attn, "_bwd_dq_tma_kernel", {(2, 2): dq_fn, (1, 2): dq_fn}, raising=False)

    attn._launch_bwd_prequant(a[13], a[13], a[0], None, a[2], None, a[4], *a[7:10], a[11], hadamard=False)
    assert delta_k.call_count == 1
    assert len(captured_dkdv) == 1 and len(captured_dq) == 1
    # Transposed q8t / k8t / do8t must be materialized as contiguous [B, H, 128, M].
    trans_tensors = [
        t
        for call in (captured_dkdv[0], captured_dq[0])
        for t in call
        if isinstance(t, torch.Tensor) and t.shape == (1, 2, 128, 128)
    ]
    assert len(trans_tensors) >= 3
    assert all(t.is_contiguous() and t.dtype == torch.float8_e4m3fn for t in trans_tensors)


@pytest.mark.parametrize("error", [None, FileNotFoundError("nvcc"), RuntimeError("compile")])
def test_triton_fallback(monkeypatch, caplog, error):
    a = _args()
    monkeypatch.setenv("H3_FP8_ATTN_NATIVE_BWD", "0" if error is None else "1")
    monkeypatch.setattr(_native, "os", SimpleNamespace(name="posix", environ=os.environ))
    monkeypatch.setattr(_native, "_ready", {})
    monkeypatch.setattr(_native, "_failed", set())
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    setup = Mock(side_effect=error)
    monkeypatch.setattr(_native, "ensure_built", setup)
    monkeypatch.setattr(attn, "_ensure_triton_allocator", lambda: None)
    monkeypatch.setattr(attn, "_quant_bshd_fp8_pad", lambda *args, **kwargs: (a[5], a[6], a[10], 128))
    launches = []
    for name in ("_bwd_delta_bshd_kernel", "_bwd_dkdv_tma_kernel", "_bwd_dq_tma_kernel"):
        kernel = Mock()
        launches.append(kernel)
        monkeypatch.setattr(attn, name, {(2, 2): kernel, (1, 2): kernel}, raising=False)
    for _ in range(2):
        attn._launch_bwd_prequant(a[13], a[13], *a[:5], *a[7:10], a[11], hadamard=False)
    assert all(k.call_count == 2 for k in launches)
    assert setup.call_count == int(error is not None)
    assert caplog.text.count("falling back to Triton") == setup.call_count


def test_register_hadamard(monkeypatch):
    monkeypatch.setattr(attn, "_HADAMARD_CACHE", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    h = attn._get_hadamard_matrix(torch.device("cpu"), torch.float32)
    cols = torch.tensor([[16 * (j // 4) + 4 * lane + j % 4 for j in range(32)] for lane in range(4)])
    x = torch.eye(128)
    z = x[:, cols]
    for bit in (1, 2, 4, 8, 16):
        idx = torch.arange(32)
        z = z[:, :, idx ^ bit] + torch.where((idx & bit) == 0, z, -z)
    for bit in (1, 2):
        lane = torch.arange(4)
        z = z[:, lane ^ bit] + torch.where(((lane & bit) == 0)[:, None], z, -z)
    assert torch.equal(z / 128**0.5, h[:, cols])
    assert torch.equal(z.flatten(1) @ z.flatten(1).T, 128 * x)


def test_transposed_ldmatrix_prmt_and_mma():
    # Tag every FP8 byte by its logical (K, N), then model TMA sector placement
    # independently of the consumer's byte-address calculation.
    tile = [None] * (64 * 128)
    for k in range(64):
        for n in range(128):
            tile[k * 128 + (n ^ ((k % 8) * 16))] = (k, n)
    visited = set()
    for k0 in (0, 32):
        for n0 in range(0, 128, 16):
            rows = []
            for lane in range(32):
                offset = lane * 128 + n0
                addr = k0 * 128 + (offset ^ (((offset >> 7) & 7) << 4))
                assert addr % 16 == 0 and addr not in visited
                visited.add(addr)
                rows.append(tile[addr : addr + 16])
            for group in range(8):
                for t in range(4):
                    # Transpose b16, preserving the two FP8 bytes within each element.
                    regs = [
                        [rows[8 * matrix + 2 * t + r][2 * group + b] for r in range(2) for b in range(2)] for matrix in range(4)
                    ]
                    a = [k0 + 8 * j + 2 * t + z for j in range(4) for z in range(2)]
                    for odd, selector in enumerate((0x6420, 0x7531)):
                        for half in range(2):
                            xy = regs[2 * half] + regs[2 * half + 1]
                            for byte in range(4):
                                # m16n8k32 uses identical physical K slots for A and B.
                                slot = 16 * half + 4 * t + byte
                                k = a[4 * half + byte]
                                assert k == k0 + (slot & 16) + 8 * ((slot >> 1) & 1) + 2 * t + (slot & 1)
                                assert xy[(selector >> (4 * byte)) & 7] == (k, n0 + 2 * group + odd)
    assert visited == set(range(0, len(tile), 16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gradient_store(dtype):
    expected = torch.arange(-64, 64).to(dtype).view(torch.int16)
    for start in range(4):
        out = torch.full((132,), -1, dtype=torch.int16)
        for j in range(8):
            for t in range(4):
                # MMA C columns 2*t+z index the even and odd B groups separately.
                regs = [None] * 4
                for odd in range(2):
                    for z in range(2):
                        col = 16 * j + 2 * (2 * t + z) + odd
                        regs[odd + 2 * z] = expected[col]
                dst = start + 16 * j + 4 * t
                vec = torch.stack(regs)
                if dst % 4:
                    for i in range(4):
                        out[dst + i] = vec[i]
                else:
                    out[dst : dst + 4].view(torch.int32).copy_(vec.view(torch.int32))
        assert torch.equal(out[start : start + 128], expected)
        assert (out[:start] == -1).all() and (out[start + 128 :] == -1).all()


@pytest.mark.parametrize("stages", [2, 3])
def test_tma_ring_and_tail(stages):
    for seq in range(1, 7034):
        count = (seq + 63) // 64
        slots = [None] * stages
        parity = [0] * stages
        for t in range(count):
            for tile in range(0 if t == 0 else t + stages - 1, min(count, t + stages)):
                assert slots[tile % stages] is None
                slots[tile % stages] = tile
            slot = t % stages
            assert slots[slot] == t and parity[slot] == (t // stages) & 1
            slots[slot] = None
            parity[slot] ^= 1
            assert t // 2 == (64 * t + 63) // 128
            assert (t < seq // 64) == (64 * t + 64 <= seq)
        assert all(x is None for x in slots)


def test_k64_accumulation():
    assert 64 * attn._BWD_P_SCALE * attn._BWD_DO_MAX < torch.finfo(torch.float16).max
    assert 64 * attn._DS_FP8_MAX * attn._QK_FP8_MAX < torch.finfo(torch.float16).max
    grad = torch.arange(16 * 64).reshape(16, 64).float() - 300
    quad = grad.reshape(16, 2, 4, 4, 2).abs().amax(dim=(1, 2, 4))
    for bit in (1, 2):
        quad = torch.maximum(quad, quad[:, torch.arange(4) ^ bit])
    torch.testing.assert_close(quad, grad.abs().amax(dim=1, keepdim=True).expand_as(quad))


def test_capture_never_initializes_library(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setattr(_native, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(_native, "_ready", {})
    monkeypatch.setattr(_native, "_failed", set())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    setup = Mock()
    monkeypatch.setattr(_native, "ensure_built", setup)
    assert _native._library(device) is None
    lib = object()
    _native._ready[0] = (None, lib)
    assert _native._library(device) is lib
    setup.assert_not_called()


def _is_sm120_native_cuda():
    return os.name == "posix" and attn.sm120_fp8_attention_available()[0] and torch.cuda.get_device_capability() in _build._ARCHES


cuda = pytest.mark.skipif(not _is_sm120_native_cuda(), reason="requires Linux SM120/121 and Triton TMA")


@pytest.fixture
def native(monkeypatch):
    _native.ensure_built()
    monkeypatch.setenv("H3_FP8_ATTN_NATIVE_BWD", "1")
    from musubi_tuner.minimax_h3 import fp8_sm120_csrc

    calls = []

    def checked(*args, **kwargs):
        result = _native.try_backward(*args, **kwargs)
        assert result == (os.environ["H3_FP8_ATTN_NATIVE_BWD"] != "0")
        if result:
            calls.append(True)
        return result

    monkeypatch.setattr(fp8_sm120_csrc, "try_backward", checked)
    yield calls
    assert calls


def _inputs(batch, seq, dtype):
    torch.manual_seed(42)
    qkv = torch.randn(batch, seq, 3, 2, 128, device="cuda", dtype=dtype)
    return tuple(x.requires_grad_() for x in qkv.unbind(2)), torch.randn(batch, seq, 2, 128, device="cuda", dtype=dtype) * 0.02


def _compare(actual, ref, seq, do, *, triton=False):
    for i, (a, r) in enumerate(zip(actual, ref, strict=True)):
        assert torch.isfinite(a).all() and torch.isfinite(r).all()
        a, r = a.float().flatten(), r.float().flatten()
        if seq == 1 and i < 2:
            # The exact softmax derivative vanishes. Quantized dP and
            # unquantized delta can leave a residual, so normalize by dO.
            assert (a - r).norm() < 0.18 * do.float().norm()
            continue
        cos = F.cosine_similarity(a, r, dim=0)
        rel = (a - r).norm() / r.norm()
        assert cos > (0.996 if triton else 0.99), (i, cos, rel)
        assert rel < (0.09 if triton else 0.145), (i, cos, rel)


@cuda
@pytest.mark.parametrize("seq", [1, 17, 63, 64, 65, 127, 128, 129, 257, 513, 2781])
@pytest.mark.parametrize("had", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch", [1, 2])
def test_cuda_oracles(native, monkeypatch, seq, had, dtype, batch):
    inputs, do = _inputs(batch, seq, dtype)
    fp = tuple(x.detach().float().requires_grad_() for x in inputs)
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in fp)).transpose(1, 2)
        ref = torch.autograd.grad(out, fp, do.float())

    def gradients():
        out = attn.sm120_fp8_attention(*inputs, hadamard=had)
        return torch.autograd.grad(out, inputs, do)

    actual = gradients()
    _compare(actual, ref, seq, do)
    monkeypatch.setenv("H3_FP8_ATTN_NATIVE_BWD", "0")
    _compare(actual, gradients(), seq, do, triton=True)


@cuda
def test_long_single_head(native, monkeypatch):
    inputs = tuple(torch.randn(1, 7033, 1, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    do = torch.randn_like(inputs[0]) * 0.02
    out = attn.sm120_fp8_attention(*inputs, hadamard=True)
    actual = torch.autograd.grad(out, inputs, do, retain_graph=True)
    monkeypatch.setenv("H3_FP8_ATTN_NATIVE_BWD", "0")
    ref = torch.autograd.grad(out, inputs, do)
    _compare(actual, ref, 7033, do, triton=True)


@cuda
def test_async_stress(native):
    assert os.getenv("CUDA_LAUNCH_BLOCKING") != "1"
    inputs, do = _inputs(2, 513, torch.bfloat16)
    out = attn.sm120_fp8_attention(*inputs, hadamard=True)
    results = [torch.autograd.grad(out, inputs, do, retain_graph=True) for _ in range(50)]
    assert len(native) == 50
    for grads in zip(*results, strict=True):
        x = torch.stack(grads)
        assert torch.isfinite(x).all()
        assert torch.equal(x, x[:1].expand_as(x))


@cuda
def test_compile_and_cache(native):
    inputs, do = _inputs(1, 257, torch.float16)

    @torch.compile(fullgraph=True)
    def compiled(q, k, v):
        return attn.sm120_fp8_attention(q, k, v, hadamard=True)

    ref = torch.autograd.grad(compiled(*inputs), inputs, do)
    assert native
    cache = AttentionCache()
    attn.sm120_fp8_attention_cached(*inputs, cache, hadamard=True)
    assert cache.state is not None
    before = len(native)
    actual = torch.autograd.grad(attn.sm120_fp8_attention_cached(*inputs, cache, hadamard=True), inputs, do)
    assert cache.state is None and len(native) > before
    _compare(actual, ref, 257, do, triton=True)


@cuda
def test_graph_and_strided_outputs(native, monkeypatch):
    from musubi_tuner.minimax_h3 import fp8_sm120_csrc

    inputs, do = _inputs(2, 129, torch.bfloat16)
    saved = []
    checked = fp8_sm120_csrc.try_backward

    def capture(*args, **kw):
        saved.extend(args[:13])
        return checked(*args, **kw)

    monkeypatch.setattr(fp8_sm120_csrc, "try_backward", capture)
    ref = torch.autograd.grad(attn.sm120_fp8_attention(*inputs, hadamard=True), inputs, do)
    buf = torch.full((2, 129, 3, 2, 129), float("nan"), device="cuda", dtype=do.dtype)
    outputs = buf[..., :128].unbind(2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert checked(*saved, *outputs, hadamard=True)
    graph.replay()
    assert buf[..., 128].isnan().all()
    for a, r in zip(outputs, ref, strict=True):
        assert torch.isfinite(a).all() and torch.equal(a, r)

    lib = _native._library(do.device)
    for output in outputs:
        output.fill_(float("nan"))
    assert saved[6] is None  # Native backward path skips unused dO transpose.
    ptrs = (ct.c_void_p * 16)(*(0 if t is None else t.data_ptr() for t in (*saved, *outputs)))
    args = (ptrs, 2, 129, 2, *outputs[0].stride()[:3], 1, 1, torch.cuda.current_stream().cuda_stream)
    for i in (1, 3, 6):
        ptrs[i] = None  # Neither native kernel consumes a transposed tensor.
    assert lib.h3_backward_dkdv(*args) == 0
    assert outputs[0].isnan().all()
    assert torch.equal(outputs[1], ref[1]) and torch.equal(outputs[2], ref[2])
    outputs[1].fill_(float("nan"))
    outputs[2].fill_(float("nan"))
    assert lib.h3_backward_dq(*args) == 0
    assert torch.equal(outputs[0], ref[0])
    assert outputs[1].isnan().all() and outputs[2].isnan().all()
    assert buf[..., 128].isnan().all()
