"""Packed SM120 attention contracts and hardware parity checks."""

import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3 import fp8_sm120_attention as fp8
from musubi_tuner.minimax_h3 import fp8_sm120_csrc as native
from musubi_tuner.minimax_h3 import model as h3_model
from musubi_tuner.minimax_h3.attention_cache import AttentionCache, attention_cache_context, cached_attention
from musubi_tuner.minimax_h3.fp8_sm120_csrc import _native
from musubi_tuner.minimax_h3.model import (
    MiniMaxH3Attention,
    MiniMaxH3PackedState,
    _ClipSegments,
    _needs_packed_attention_mask,
    _pack_clip_states,
)


def test_clip_metadata_and_mask():
    def state(n):
        idx = torch.zeros(n, dtype=torch.long)
        x = torch.randn(1, n, 4)
        return MiniMaxH3PackedState(x, x[:, 0], idx, (x[0], x[0]), None, idx, idx, idx)

    meta = _pack_clip_states([state(2), state(3)], 8).varlen_metadata
    assert (meta.lengths, meta.pad) == ((2, 3), 3)
    assert _ClipSegments(meta.offsets, 8, None).lengths == ()
    assert meta.mask is not None
    attn = MiniMaxH3Attention(4, 1, 4, 1e-6)
    attn.fp8_attention_kernel = "sm120_fp8"
    x = torch.randn(1, 8, 1, 4)
    y = attn._attention_core(x, x, x, None, varlen_metadata=meta)
    torch.testing.assert_close(
        y[:, :2], torch.nn.functional.scaled_dot_product_attention(*(x[:, :2].transpose(1, 2),) * 3).squeeze(1)
    )
    with attention_cache_context(AttentionCache()), pytest.raises(ValueError, match="requires CUDA"):
        cached_attention(attn, x, x, x, None, varlen_metadata=meta)


@pytest.mark.parametrize("hadamard", [False, True])
def test_model_dispatch(monkeypatch, hadamard):
    attn = MiniMaxH3Attention(4, 1, 4, 1e-6)
    attn.fp8_attention_kernel = "sm120_fp8_hadamard" if hadamard else "sm120_fp8"
    x = SimpleNamespace(is_cuda=True, device=torch.device("cuda"))
    meta = _ClipSegments(torch.tensor([0, 2, 5, 8]), 8, None, (2, 3), 3)
    output = torch.randn(1, 8, 1, 4)
    plain, cached = Mock(return_value=output), Mock(return_value=output)
    monkeypatch.setattr(fp8, "sm120_fp8_attention_packed", plain)
    monkeypatch.setattr(fp8, "sm120_fp8_attention_packed_cached", cached)
    assert torch.equal(attn._attention_core(x, x, x, None, varlen_metadata=meta), output.flatten(2))
    plain.assert_called_once_with(x, x, x, (2, 3), pad=3, hadamard=hadamard)
    cache = AttentionCache()
    with attention_cache_context(cache):
        assert torch.equal(cached_attention(attn, x, x, x, None, varlen_metadata=meta), output.flatten(2))
        cached.assert_called_once_with(x, x, x, (2, 3), cache, pad=3, hadamard=hadamard)
        meta.mask = torch.eye(8, dtype=torch.bool)
        fallback = Mock(return_value=output)
        monkeypatch.setattr(attn, "_attention_core", fallback)
        assert cached_attention(attn, x, x, x, None, varlen_metadata=meta) is output
        fallback.assert_called_once()


def test_pack_mask_skipped_for_cuda_fp8_without_varlen_backends(monkeypatch):
    monkeypatch.setattr(h3_model, "flash_attn_varlen_func", None)
    monkeypatch.setattr(h3_model, "_torch_varlen", None)
    fake_cuda = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    fake_cpu = SimpleNamespace(is_cuda=False, dtype=torch.bfloat16)
    assert _needs_packed_attention_mask(fake_cuda, fp8_packed=False) is True
    assert _needs_packed_attention_mask(fake_cuda, fp8_packed=True) is False
    assert _needs_packed_attention_mask(fake_cpu, fp8_packed=True) is True


def test_current_cuda_device(monkeypatch):
    lib = object()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(_native, "_ready", {3: (None, lib)})
    assert _native._library(torch.device("cuda")) is lib


@pytest.mark.parametrize(
    "shape,lengths,pad",
    [((2, 2, 1, 4), (2,), 0), ((1, 2, 4), (2,), 0), ((1, 2, 1, 4), (1,), 0), ((1, 2, 1, 4), (-1, 3), 0), ((1, 2, 1, 4), (3,), -1)],
)
def test_invalid_layout(shape, lengths, pad):
    x = torch.empty(shape)
    with pytest.raises(ValueError):
        fp8.sm120_fp8_attention_packed(x, x, x, lengths, pad=pad)


@pytest.fixture
def launches(monkeypatch):
    calls = []

    def forward(q, k, v, *, out_buf, cache_meta_out, save_for_bwd, save_lse, hadamard):
        calls.append(("f", q.shape[:2], out_buf.data_ptr()))
        if cache_meta_out is not None:
            cache_meta_out["k_mean"] = q.mean()
        out_buf.copy_(q + k + v)
        return (out_buf, *(q for _ in range(8)), q.mean() if save_lse else None)

    def backward(g, o, *args, dq_buf, dk_buf, dv_buf, hadamard):
        calls.append(("b", o.shape[:2], o.data_ptr()))
        for buf in (dq_buf, dk_buf, dv_buf):
            assert buf.stride(-1) == 1
            buf.copy_(g)
        return dq_buf, dk_buf, dv_buf

    def cached(q, k, v, o, lse, g, meta, hadamard, **buffers):
        assert torch.equal(meta["k_mean"], lse)
        return backward(g, o, hadamard=hadamard, **buffers)

    monkeypatch.setenv("H3_FP8_ATTN_META_CACHE", "1")
    monkeypatch.setattr(fp8, "_launch_fwd", forward)
    monkeypatch.setattr(fp8, "_launch_bwd_prequant", backward)
    monkeypatch.setattr(fp8, "_cached_backward", cached)
    return calls


def _run(xs, lengths, pad, cached, grad):
    if cached:
        cache = AttentionCache()
        with torch.no_grad():
            first = fp8.sm120_fp8_attention_packed_cached(*xs, lengths, cache, pad=pad, hadamard=True)
        y = fp8.sm120_fp8_attention_packed_cached(*xs, lengths, cache, pad=pad, hadamard=True)
        assert y.data_ptr() == first.data_ptr()
    else:
        y = fp8.sm120_fp8_attention_packed(*xs, lengths, pad=pad, hadamard=True)
    grads = torch.autograd.grad(y, xs, grad)
    if cached:
        assert cache.state is None
    return y.detach(), *grads


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    "lengths,pad,shapes",
    [((3, 3), 0, [(2, 3)]), ((3, 3), 2, [(2, 3)]), ((2, 0, 3), 2, [(1, 2), (1, 3)]), ((0, 0), 3, []), ((), 0, [])],
)
def test_packed_buffers(launches, cached, lengths, pad, shapes):
    n = sum(lengths)
    xs = [torch.randn(1, n + pad, 2, 4, requires_grad=True) for _ in range(3)]
    g = torch.randn(1, n + pad, 4, 2).transpose(-1, -2)
    y, *grads = _run(xs, lengths, pad, cached, g)
    expected = [(s, y[:, start:].data_ptr()) for s, start in zip(shapes, (0, lengths[0] if lengths else 0))]
    assert launches == [(kind, s, ptr) for kind in ("f", "b") for s, ptr in expected]
    for actual, ref in zip((y, *grads), (sum(xs), g, g, g)):
        assert torch.equal(actual[:, :n], ref[:, :n])
        assert actual[:, n:].count_nonzero() == 0
    with torch.inference_mode():
        assert torch.equal(fp8.sm120_fp8_attention_packed(*xs, lengths, pad=pad), y)


def test_changed_replay_layout_rejected(launches):
    x = torch.randn(1, 5, 1, 4)
    cache = AttentionCache()
    fp8.sm120_fp8_attention_packed_cached(x, x, x, (2, 3), cache)
    with pytest.raises(ValueError, match="original clip layout"):
        fp8.sm120_fp8_attention_packed_cached(x, x, x, (3, 2), cache)


def test_failed_backward_clears_cache(launches, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("backward failed")

    monkeypatch.setattr(fp8, "_cached_backward", fail)
    x = torch.randn(1, 5, 1, 4, requires_grad=True)
    cache = AttentionCache()
    y = fp8.sm120_fp8_attention_packed_cached(x, x, x, (2, 3), cache)
    with pytest.raises(RuntimeError, match="backward failed"):
        y.sum().backward()
    assert cache.state is None and y.grad_fn.seg_metas is None


sm120 = pytest.mark.skipif(not fp8.sm120_fp8_attention_available()[0], reason="requires SM120 and Triton TMA")


@sm120
@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("lengths,pad", [((127, 129), 0), ((1984, 1984), 0), ((1984, 2318), 256)])
def test_cuda_parity_and_isolation(monkeypatch, lengths, pad, cached, use_native):
    monkeypatch.setenv("H3_FP8_ATTN_NATIVE_BWD", str(int(use_native)))
    if use_native and not native.is_backward_available(torch.device("cuda")):
        pytest.skip("native SM120 backward unavailable")
    backward = native.try_backward

    def checked(*args, **kwargs):
        result = backward(*args, **kwargs)
        assert result is use_native
        return result

    monkeypatch.setattr(native, "try_backward", checked)
    torch.manual_seed(42)
    xs = [torch.randn(1, sum(lengths) + pad, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    g = torch.randn_like(xs[0])
    actual = _run(xs, lengths, pad, cached, g)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        _run(xs, lengths, pad, cached, g)
    assert not any("cudaStreamSynchronize" in e.key for e in prof.key_averages())

    start = 0
    for length in lengths:
        span = slice(start, start + length)
        inputs = [x[:, span].detach().contiguous().requires_grad_() for x in xs]
        y = fp8.sm120_fp8_attention(*inputs, hadamard=True)
        for packed, ref in zip(actual, (y, *torch.autograd.grad(y, inputs, g[:, span]))):
            assert torch.equal(packed[:, span], ref)
        start += length
    for tensor in actual:
        assert tensor[:, start:].count_nonzero() == 0
    changed = [x.detach().clone() for x in xs]
    for x in changed:
        x[:, lengths[0] :].mul_(10)
        x.requires_grad_()
    for before, after in zip(actual, _run(changed, lengths, pad, cached, g)):
        assert torch.equal(before[:, : lengths[0]], after[:, : lengths[0]])


@sm120
@pytest.mark.parametrize("cached", [False, True])
def test_compiled_checkpoint_resume(cached):
    torch._dynamo.reset()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    block = MiniMaxH3Attention(256, 2, 128, 1e-6).to(device="cuda", dtype=torch.bfloat16)
    block.fp8_attention_kernel = "sm120_fp8_hadamard"
    block.attention_cache_enabled = cached
    compiled = torch.compile(block, backend=backend)
    optimizer = torch.optim.SGD(block.parameters(), lr=0.01, momentum=0.9)
    x = torch.randn(1, 272, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def step(lengths):
        cache = AttentionCache()
        offsets = torch.tensor([0, lengths[0], sum(lengths), 272], device="cuda", dtype=torch.int32)
        meta = _ClipSegments(offsets, 272, None, lengths, 272 - sum(lengths))

        def run(hidden):
            with attention_cache_context(cache):
                return compiled(hidden, varlen_metadata=meta)

        optimizer.zero_grad(set_to_none=True)
        x.grad = None
        y = checkpoint(run, x, use_reentrant=False)
        assert (cache.state is not None) == cached
        y.float().square().mean().backward()
        assert cache.state is None and torch.isfinite(x.grad).all()
        optimizer.step()
        return y.detach()

    step((127, 129))
    count = len(graphs)
    assert count > 0
    checkpoint_file = io.BytesIO()
    torch.save((block.state_dict(), optimizer.state_dict()), checkpoint_file)
    expected = step((128, 128))
    checkpoint_file.seek(0)
    weights, state = torch.load(checkpoint_file, weights_only=True)
    block.load_state_dict(weights)
    optimizer.load_state_dict(state)
    assert torch.equal(step((128, 128)), expected)
    assert len(graphs) == count


def test_compiled_packed_bucket_reuses_graphs(launches):
    from musubi_tuner.minimax_h3.model import _packed_fp8_core

    torch._dynamo.reset()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    @torch.compile(backend=backend)
    def block(x, meta):
        q, k, v = (x * 2).chunk(3, dim=-1)
        if meta.mask is None:
            return _packed_fp8_core(q, k, v, meta, True).square()
        raise AssertionError

    x = torch.randn(1, 8, 2, 12, requires_grad=True)
    counts = []
    for lengths in ((3, 3), (2, 5), (4, 4)):
        meta = _ClipSegments(torch.tensor([0, lengths[0], sum(lengths), 8]), 8, None, lengths, 8 - sum(lengths))
        checkpoint(block, x, meta, use_reentrant=False).sum().backward()
        counts.append(len(graphs))
    assert counts[0] and len(set(counts)) == 1
