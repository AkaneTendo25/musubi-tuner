from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3 import mxfp8_attention as mx


@pytest.fixture
def mock_quant(monkeypatch):
    # Exercise the real _pack launcher even in CPU-only environments without Triton.
    name = "musubi_tuner.minimax_h3.mxfp8_attention_quant"
    spec = importlib.util.spec_from_file_location(name, Path(mx.__file__).with_name("mxfp8_attention_quant.py"))
    quant = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as imports:
        language = SimpleNamespace(constexpr=int)
        imports.setitem(sys.modules, "triton", SimpleNamespace(jit=lambda f: f, language=language))
        imports.setitem(sys.modules, "triton.language", language)
        spec.loader.exec_module(quant)
    monkeypatch.setitem(sys.modules, name, quant)
    monkeypatch.setattr(quant, "_check_matrix", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(mx, "_weight_cache", mx._WeightCache(512 << 20))
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(src, q, scales, s0, s1, rows, cols, width, blocks, seed, stochastic, pad_rows, pad_cols, **kwargs):
                assert (rows, cols) == src.shape and (s0, s1) == src.stride()
                assert q.shape == (mx._round128(rows), mx._round128(cols))
                assert scales.shape == (q.shape[0], q.shape[1] // 32)
                assert grid == (q.shape[0] // 8, q.shape[1] // 128)
                assert (width, blocks) == (q.shape[1], grid[1])
                assert (pad_rows, pad_cols) == (rows % 128 != 0, cols % 128 != 0)
                assert not stochastic and seed == 0
                launches.append((src.data_ptr(), src.shape, src.stride()))

            return launch

    quant._quantize_mx32_kernel = Kernel()
    quant._mm = lambda a, b: torch.zeros(a[0].shape[0], b[0].shape[0], dtype=torch.bfloat16)
    return launches


@pytest.mark.parametrize("rows,padded", [(1808, 1920), (4261, 4352), (7033, 7040)])
@pytest.mark.parametrize("width", [128, 129])
def test_unpadded_bf16_reaches_pack_kernel(monkeypatch, mock_quant, rows, padded, width):
    monkeypatch.setattr(F, "pad", lambda *_args, **_kwargs: pytest.fail("unexpected BF16 pad"))
    x = torch.empty(rows, width, dtype=torch.bfloat16)
    w = torch.empty(130, width, dtype=x.dtype)
    assert mx._round128(rows) == padded
    assert mx._native_mx(x, w).shape == (rows, 130)
    assert mock_quant == [(t.data_ptr(), t.shape, t.stride()) for t in (x, w)]


def test_cache_generation_rebind_and_clear(mock_quant):
    x = torch.ones(3, 7, dtype=torch.bfloat16)
    w = torch.nn.Parameter(torch.ones(5, 7, dtype=x.dtype))

    def project(expected_packs):
        mock_quant.clear()
        mx.project(x, w, True)
        assert [p for p, _, _ in mock_quant] == [x.data_ptr()] + [w.data_ptr()] * expected_packs

    project(1)
    project(0)
    alias = w.detach()
    assert alias.data_ptr() == w.data_ptr() and alias._version == w._version
    mx.project(x, alias, True)
    assert mock_quant[-1][0] == alias.data_ptr()
    with torch.no_grad():
        w.add_(1)
    project(1)
    with torch.no_grad():
        w.copy_(torch.zeros_like(w))
    project(1)
    version, ptr = w._version, w.data_ptr()
    w.data = torch.ones_like(w)
    assert w._version == version and w.data_ptr() != ptr
    project(1)
    project(0)
    mx.clear_mxfp8_weight_cache()
    assert not mx._weight_cache.entries
    project(1)
    owner = weakref.ref(w)
    w = None
    assert owner() is None and not mx._weight_cache.entries


def test_cache_checkpoint_replay_and_backward_retirement(mock_quant):
    x = torch.ones(3, 7, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.ones(5, 7, dtype=x.dtype))
    y = checkpoint(lambda z: mx.project(z, w, True), x, use_reentrant=False)
    y.sum().backward()
    # Two activation packs, one forward weight, then dY and the transposed dX weight.
    assert [shape for _, shape, _ in mock_quant] == [x.shape, w.shape, x.shape, y.shape, w.t().shape]
    assert mock_quant[-1][2] == w.t().stride()
    assert not mx._weight_cache.entries
    # Simulate a fused optimizer write outside the parameter's version counter.
    w.data.add_(1)
    mx.project(x, w, True)
    assert mock_quant[-1][0] == w.data_ptr()


@pytest.mark.parametrize("capacity", [2, 8])
def test_cache_byte_and_entry_limits(monkeypatch, mock_quant, capacity):
    entry_bytes = 128 * (128 + 4)
    budget = entry_bytes * (2 if capacity == 2 else 32)
    cache = mx._WeightCache(budget)
    monkeypatch.setattr(mx, "_weight_cache", cache)
    x = torch.ones(3, 7, dtype=torch.bfloat16)
    weights = [torch.ones(5, 7, dtype=x.dtype) for _ in range(capacity + 1)]
    for w in weights[:-1]:
        mx._native_mx(x, w)
    mx._native_mx(x, weights[0])  # Refresh the oldest entry.
    mx._native_mx(x, weights[-1])
    assert len(cache.entries) == capacity and id(weights[1]) not in cache.entries
    assert sum(entry.nbytes for entry in cache.entries.values()) <= budget
    mx._native_mx(x, weights[1])
    assert mock_quant[-1][0] == weights[1].data_ptr()
    oversized = torch.ones(128 * 33, 7, dtype=x.dtype)
    mx._native_mx(x, oversized)
    assert id(oversized) not in cache.entries and len(cache.entries) == capacity


def _assert_bits(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [1808, 4261, 7033])
@pytest.mark.parametrize("projection", ["qkv_proj", "out_proj"])
def test_cuda_masked_pack_matches_bf16_pad(rows, projection):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120 scaled_mm")
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _mm, _pack

    n, k = mx.PROJECTIONS[projection]
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    for w in (weight, weight.t()):
        x = torch.randn(rows, w.shape[1], device=w.device, dtype=w.dtype)
        q, scales = _pack(x)
        reference = _pack(F.pad(x, (0, 0, 0, (-rows) % 128)))
        _assert_bits(q, reference[0])
        _assert_bits(scales, reference[1])
        assert torch.count_nonzero(q[rows:].view(torch.uint8)) == 0
        # Undo 32_4_4 for the final 128 rows, independently of the reference pack.
        last = scales.view(torch.uint8).view(-1, w.shape[1] // 128, 32, 4, 4)[-1]
        logical = last.permute(2, 1, 0, 3).reshape(128, -1)
        assert torch.all(logical[rows % 128 :] == 127)
        expected = _mm(reference, _pack(w))[:rows]
        _assert_bits(mx._native_mx(x, w), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(128, 133), (133, 129)])
def test_cuda_partial_column_blocks_and_transpose(shape):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _pack

    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    padded = F.pad(x, (0, (-shape[1]) % 128, 0, (-shape[0]) % 128))
    for transpose in (False, True):
        actual = _pack(x, transpose=transpose)
        expected = _pack(padded, transpose=transpose)
        for a, b in zip(actual, expected, strict=True):
            _assert_bits(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("projection", ["qkv_proj", "out_proj"])
def test_cuda_checkpoint_cache_two_generations(monkeypatch, projection):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120 scaled_mm")
    from musubi_tuner.minimax_h3 import mxfp8_attention_quant as quant

    n, k = mx.PROJECTIONS[projection]
    initial = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1808, k, device=initial.device, dtype=initial.dtype)
    grad = torch.randn(1808, n, device=initial.device, dtype=initial.dtype)
    native, pack = mx._native_mx, quant._pack

    def run(budget):
        w = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.SGD([w], lr=0.01)
        generations = []
        monkeypatch.setattr(mx, "_weight_cache", mx._WeightCache(budget))

        def observe_native(a, weight, *, cache_weight=True):
            result = native(a, weight, cache_weight=cache_weight)
            if cache_weight:
                forwards.append(result)
            return result

        def count_pack(tensor, **kwargs):
            if tensor.data_ptr() == w.data_ptr() and tensor.shape == w.shape:
                packs.append(w._version)
            return pack(tensor, **kwargs)

        monkeypatch.setattr(mx, "_native_mx", observe_native)
        monkeypatch.setattr(quant, "_pack", count_pack)
        for generation in range(2):
            forwards, packs = [], []
            inp = x.detach().requires_grad_()
            y = checkpoint(lambda z: mx.project(z, w, True), inp, use_reentrant=False)
            y.backward(grad)
            assert len(forwards) == 2 and len(packs) == (1 if budget else 2)
            _assert_bits(forwards[0], forwards[1])
            generations.append((*forwards, inp.grad, w.grad))
            if generation == 0:
                # Backward normally retires the entry. Prime it again to exercise
                # version invalidation independently of that safeguard.
                if budget:
                    mx._weight_cache.pack(w, pack)
                    assert id(w) in mx._weight_cache.entries
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        assert not torch.equal(generations[0][0], generations[1][0])
        return generations

    uncached = run(0)
    cached = run(512 << 20)
    for actual, expected in zip(cached, uncached, strict=True):
        for a, b in zip(actual, expected, strict=True):
            _assert_bits(a, b)
