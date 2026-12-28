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
                assert kwargs.get("BLOCK_R") == 32
                assert grid == (q.shape[0] // 32, q.shape[1] // 128)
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

    def project(expected_packs, scope=None):
        mock_quant.clear()
        with mx.mxfp8_replay_scope_context(scope):
            mx.project(x, w, True)
        assert [p for p, _, _ in mock_quant] == [x.data_ptr()] + [w.data_ptr()] * expected_packs

    # Unscoped forward calls never cache, even when an external alias mutates storage.
    slot = torch.ones(5, 7, dtype=x.dtype)
    w.data = slot
    project(1)
    slot.zero_()
    project(1)
    assert not mx._weight_cache.entries

    # Inside a checkpoint replay scope, forward caches once and recompute consumes it.
    scope = mx.new_mxfp8_replay_scope()
    project(1, scope)
    project(0, scope)  # Replay hit pops the entry immediately (single-use).
    assert not mx._weight_cache.entries

    # A different scope sharing the exact same Parameter/data_ptr/_version (ring slot reuse) misses.
    other_scope = mx.new_mxfp8_replay_scope()
    project(1, scope)
    project(1, other_scope)

    alias = w.detach()
    assert alias.data_ptr() == w.data_ptr() and alias._version == w._version
    with mx.mxfp8_replay_scope_context(scope):
        mx.project(x, alias, True)
    assert mock_quant[-1][0] == alias.data_ptr()

    with torch.no_grad():
        w.add_(1)
    project(1, scope)
    with torch.no_grad():
        w.copy_(torch.zeros_like(w))
    project(1, scope)
    version, ptr = w._version, w.data_ptr()
    w.data = torch.ones_like(w)
    assert w._version == version and w.data_ptr() != ptr
    project(1, scope)
    project(0, scope)

    project(1, scope)
    mx.clear_mxfp8_weight_cache()
    assert not mx._weight_cache.entries

    # Dropping the replay scope releases cached packs even if the Parameter stays alive.
    transient_scope = mx.new_mxfp8_replay_scope()
    scope_ref = weakref.ref(transient_scope)
    project(1, transient_scope)
    assert len(mx._weight_cache.entries) == 1
    transient_scope = None
    assert scope_ref() is None and not mx._weight_cache.entries

    # Dropping the weight also releases cached packs.
    project(1, scope)
    owner = weakref.ref(w)
    w = None
    assert owner() is None and not mx._weight_cache.entries


def test_cache_checkpoint_replay_and_backward_retirement(mock_quant):
    x = torch.ones(3, 7, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.ones(5, 7, dtype=x.dtype))
    scope = mx.new_mxfp8_replay_scope()

    def block(z):
        with mx.mxfp8_replay_scope_context(scope):
            return mx.project(z, w, True)

    y = checkpoint(block, x, use_reentrant=False)
    y.sum().backward()
    # Two activation packs, one forward weight, then dY and the transposed dX weight.
    assert [shape for _, shape, _ in mock_quant] == [x.shape, w.shape, x.shape, y.shape, w.t().shape]
    assert mock_quant[-1][2] == w.t().stride()
    assert not mx._weight_cache.entries
    # Simulate a fused optimizer write outside the parameter's version counter.
    w.data.add_(1)
    with mx.mxfp8_replay_scope_context(mx.new_mxfp8_replay_scope()):
        mx.project(x, w, True)
    assert mock_quant[-1][0] == w.data_ptr()


def test_cache_alias_write_across_forward_only_calls_never_returns_stale_pack():
    cache = mx._WeightCache(512 << 20)
    slot = torch.ones(128, 128, dtype=torch.bfloat16)
    w = torch.nn.Parameter(torch.zeros_like(slot))
    w.data = slot
    snapshot = lambda tensor: (tensor.clone(), torch.zeros(128, 4, dtype=torch.uint8))  # noqa: E731
    first = cache.pack(w, snapshot)
    slot.zero_()
    second = cache.pack(w, snapshot)
    assert float(first[0].detach().sum().item()) == 128 * 128
    assert float(second[0].detach().sum().item()) == 0.0
    assert not cache.entries


def test_checkpointed_block_wires_replay_scope_for_mxfp8_cache(monkeypatch, mock_quant):
    from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer

    x = torch.ones(1, 3, 7, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.ones(5, 7, dtype=x.dtype))

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = SimpleNamespace(attention_cache_enabled=False, reference_sparse_layout=None)

        def forward(self, value, *_args):
            return mx.project(value, w, True)

    model = object.__new__(MiniMaxH3Transformer)
    model.blocks_to_swap = 0
    model.offloader = None
    model._quartet2_engine = None
    model.linear_cache_offloader = None
    model.activation_cpu_offloading = False
    model.reusable_activation_offloader = None
    model.checkpoint_keep = "none"

    y = model._checkpointed_block(_Block(), 0, x, None, None, (), None, False, None, None, None)
    y.sum().backward()
    assert [shape for _, shape, _ in mock_quant] == [(3, 7), (5, 7), (3, 7), (3, 5), (7, 5)]
    assert not mx._weight_cache.entries


@pytest.mark.parametrize("capacity", [2, 8])
def test_cache_byte_and_entry_limits(monkeypatch, mock_quant, capacity):
    entry_bytes = 128 * (128 + 4)
    budget = entry_bytes * (2 if capacity == 2 else 32)
    cache = mx._WeightCache(budget)
    monkeypatch.setattr(mx, "_weight_cache", cache)
    x = torch.ones(3, 7, dtype=torch.bfloat16)
    weights = [torch.ones(5, 7, dtype=x.dtype) for _ in range(capacity + 1)]
    scope = mx.new_mxfp8_replay_scope()
    with mx.mxfp8_replay_scope_context(scope):
        for w in weights:
            mx._native_mx(x, w)
        assert len(cache.entries) == capacity and (id(scope), id(weights[0])) not in cache.entries
        assert sum(entry.nbytes for entry in cache.entries.values()) <= budget
        # Re-packing evicted weights[0] must miss and run the kernel.
        mock_quant.clear()
        mx._native_mx(x, weights[0])
        assert mock_quant[-1][0] == weights[0].data_ptr()
        oversized = torch.ones(128 * 33, 7, dtype=x.dtype)
        mx._native_mx(x, oversized)
        assert (id(scope), id(oversized)) not in cache.entries and len(cache.entries) == capacity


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
            scope = mx.new_mxfp8_replay_scope()

            def block(z, _scope=scope):
                with mx.mxfp8_replay_scope_context(_scope):
                    return mx.project(z, w, True)

            y = checkpoint(block, inp, use_reentrant=False)
            y.backward(grad)
            assert len(forwards) == 2 and len(packs) == (1 if budget else 2)
            _assert_bits(forwards[0], forwards[1])
            generations.append((*forwards, inp.grad, w.grad))
            if generation == 0:
                if budget:
                    with mx.mxfp8_replay_scope_context(scope):
                        mx._weight_cache.pack(w, pack)
                    assert (id(scope), id(w)) in mx._weight_cache.entries
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        assert not torch.equal(generations[0][0], generations[1][0])
        return generations

    uncached = run(0)
    cached = run(512 << 20)
    for actual, expected in zip(cached, uncached, strict=True):
        for a, b in zip(actual, expected, strict=True):
            _assert_bits(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(1808, 5376), (133, 259)])
@pytest.mark.parametrize("stochastic", [False, True])
def test_cuda_pack_transposed_matches_reference_pack(shape, stochastic):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _pack, _pack_transposed

    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    seed = 777 if stochastic else 0
    actual = _pack_transposed(x, stochastic=stochastic, seed=seed)
    expected = _pack(x, transpose=True, stochastic=stochastic, seed=seed)
    for a, b in zip(actual, expected, strict=True):
        _assert_bits(a, b)
