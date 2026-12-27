"""Regression coverage for the eager trainable H3 indexed normalization paths."""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from h3_adaln_oracle import capture_kernels, check_case, check_compile, check_exact

from musubi_tuner.minimax_h3 import trainable_adaln as fused
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerBlock, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3.parsers import create_fft_parser, create_network_parser

cuda = pytest.mark.skipif(not torch.cuda.is_available() or not fused.HAS_TRITON, reason="requires CUDA Triton")


@pytest.mark.parametrize("factory", [create_network_parser, create_fft_parser])
def test_trainable_flag(factory):
    parser = factory()
    args = ["--sdpa", "--output_dir", ".", "--output_name", "run"]
    assert parser.parse_args(args).h3_fused_trainable_adaln is False
    assert parser.parse_args(args + ["--h3_fused_trainable_adaln"]).h3_fused_trainable_adaln is True


def test_toggle_cpu_fallback(monkeypatch):
    cfg = MiniMaxH3TransformerConfig(hidden_size=32, num_attention_heads=2, attention_head_dim=16, ffn_dim=64, time_embed_dim=16)
    model = SimpleNamespace(blocks=[MiniMaxH3TransformerBlock(cfg) for _ in range(2)])
    assert not any(b.fused_trainable_adaln for b in model.blocks)
    b = model.blocks[0]
    x = torch.randn(2, 7, 32, requires_grad=True)
    table = torch.randn(3, 32, requires_grad=True)
    idx = torch.arange(7) % 3
    expected = b._norm_and_modulate(b.norm1, x, table, table, idx)
    MiniMaxH3Transformer.enable_fused_trainable_adaln(model)
    assert all(b.fused_trainable_adaln and not b.fused_elementwise for b in model.blocks)
    reasons = []
    monkeypatch.setattr(fused, "record_fallback", lambda op, reason, **kw: reasons.append(reason))
    actual = b._norm_and_modulate(b.norm1, x, table, table, idx)
    assert torch.equal(actual, expected)
    assert fused.try_trainable_adaln(x, b.norm2.weight, table, table, idx, 1e-5, gate=table, branch=x) is None
    assert reasons == ["non_cuda"] * 2
    targets = (x, table, b.norm1.weight)
    got = torch.autograd.grad(actual.sum(), targets)
    ref = torch.autograd.grad(expected.sum(), targets)
    for a, b_grad in zip(got, ref):
        torch.testing.assert_close(a, b_grad, rtol=0, atol=0)


def test_fallback_layout_and_dtype(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(fused, "HAS_TRITON", True)
    with FakeTensorMode():
        x = torch.empty(2, 5, 32, device="cuda", dtype=torch.bfloat16)
        w = x.new_empty(32)
        h = x.new_empty(3, 32)
        idx = x.new_empty(2, 5, dtype=torch.int64)
        assert fused.fallback_reason(x, w, h, h, idx) is None
        assert fused.fallback_reason(x, w, h, h, idx, x, h) is None
        assert fused.fallback_reason(x, w.float(), h, h, idx) == "dtype"
        assert fused.fallback_reason(x.float(), w, h.float(), h.float(), idx) == "dtype"
        assert fused.fallback_reason(x, w, h, h, idx.float()) == "indices"
        assert fused.fallback_reason(x, w, h, h, idx, x) == "shape"
        assert fused.fallback_reason(x.transpose(0, 1), w, h, h, idx.T) == "stride"
        assert fused.fallback_reason(x, w, h, h, idx.cpu()) == "device_mismatch"


@pytest.mark.parametrize("tables", [1, 3, 137])
@pytest.mark.parametrize("batched", [False, True])
def test_segment_slots_cover_each_row_once(tables, batched):
    ids = torch.arange(202 if batched else 101, dtype=torch.int32) ** 2 % tables
    if batched:
        ids = ids.view(2, -1)
    order, bounds, starts, owners = fused._segments(ids, 202, tables, 32)
    assert starts[-1] == len(owners) == 202 // 32 + tables
    seen = []
    for slot, t in enumerate(owners):
        start = bounds[t] + (slot - starts[t]) * 32
        selected = order[start : min(start + 32, bounds[t + 1])]
        assert (ids.flatten()[selected % ids.numel()] == t).all()
        seen.extend(selected.tolist())
    assert sorted(seen) == list(range(202))


def test_compile_cpu():
    check_compile("cpu")


@cuda
def test_compile_cuda():
    check_compile("cuda")


@cuda
@pytest.mark.parametrize("rows,anchor", [(1808, 0.0), (4261, 0.999), (7033, 1.0)])
@pytest.mark.parametrize("width", [4096, MiniMaxH3TransformerConfig().hidden_size])
@pytest.mark.parametrize("boundary", [False, True])
def test_cuda_parity(request, rows, anchor, width, boundary):
    stats = set()
    stack = ExitStack()
    request.addfinalizer(stack.close)
    capture_kernels(stack, stats)
    for batched in (False, True):
        check_case(rows, width, boundary, batched, anchor)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            check_case(rows, width, boundary, batched, anchor, dtype=torch.float32)
    assert len({key for key, *_ in stats}) == 4
    if boundary:
        check_exact(width, rows)


@cuda
@pytest.mark.parametrize("mask", ["100000", "011001", "000010", "001100", "000001"])
def test_partial_cuda(mask):
    check_case(97, 80, True, False, 0.999, mask, torch.float16, False, batch=2, tables=41)
