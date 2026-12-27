"""Shared CUDA operator oracle, also usable on training hosts without pytest."""

from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from musubi_tuner.minimax_h3 import trainable_adaln as fused
from musubi_tuner.minimax_h3.adaln_indexing import gather_adaln


def _reference(x, w, h, s, idx, b, g, fma):
    def combine(a, u, v):
        return torch.addcmul(a, u, v) if fma else a + u * v

    if idx.ndim == 1:
        idx = idx.expand(x.shape[0], -1)
    r = x if b is None else combine(x, gather_adaln(g, idx), b)
    norm = torch.nn.functional.rms_norm(r, (x.shape[-1],), w, 1e-5)
    y = combine(gather_adaln(h, idx), norm, 1 + gather_adaln(s, idx))
    return (y,) if b is None else (r, y)


def check_compile(device):
    from torch._dynamo.testing import CompileCounter

    def call(x, w, h, s, idx):
        result = fused.try_trainable_adaln(x, w, h, s, idx, 1e-5, branch=x, gate=s)
        if result is None:
            result = _reference(x, w, h, s, idx, x, s, True)
        return result[1]

    counter = CompileCounter()
    compiled = torch.compile(call, backend=counter, fullgraph=True)
    x = torch.randn(1, 17, 32, device=device, requires_grad=True)
    w = x.new_ones(32, requires_grad=True)
    s = x.new_zeros(3, 32, requires_grad=True)
    idx = torch.arange(17, device=device) % 3
    for _ in range(3):
        compiled(x, w, s, s, idx).sum().backward()
    assert counter.frame_count == 1


def capture_kernels(stack, stats):
    for name in ("_forward", "_row_vjp", "_partials", "_finish"):
        kernel = getattr(fused, name)

        def run(*args, original=kernel.run, key=name, **kwargs):
            compiled = original(*args, **kwargs)
            stats.add((key, compiled.metadata.shared, compiled.n_regs, compiled.n_spills))
            assert compiled.metadata.shared <= 50688 and compiled.n_spills == 0
            return compiled

        stack.enter_context(patch.object(kernel, "run", run))


def check_case(rows, width, boundary, batched, anchor, mask="111111", dtype=torch.bfloat16, fma=True, batch=1, tables=3):
    torch.manual_seed(73)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype) * 0.125

    x = rand(batch, rows, width)
    w = 1 + rand(width)
    h, s, g = rand(tables, 3 * width).chunk(3, -1)
    h = h.detach()
    s = s.detach()
    g = g.detach()
    h[0].fill_(anchor)
    idx = torch.arange(rows * (batch if batched else 1), device="cuda", dtype=torch.int32) % tables
    if batched:
        idx = idx.view(batch, rows).long()
    values = [x, w, h, s] + ([rand(*x.shape), g] if boundary else [])
    if dtype == torch.float32:
        values[1] = w.bfloat16()
        if boundary:
            values[4] = values[4].bfloat16()
    for value, need in zip(values, mask):
        value.requires_grad_(need == "1")
    targets = [v for v in values if v.requires_grad]
    calls = []

    def op(x, w, h, s, b=None, g=None):
        calls.append(True)
        out = fused.try_trainable_adaln(x, w, h, s, idx, 1e-5, branch=b, gate=g, fma=fma)
        assert out is not None
        return out if boundary else (out,)

    with set_checkpoint_early_stop(False):
        got = checkpoint(op, *values, use_reentrant=False)
    expected = _reference(*values[:4], idx, *(values[4:] if boundary else [None, None]), fma)
    grads = tuple(rand(*x.shape) for _ in got)
    actual_grads = torch.autograd.grad(got, targets, grads)
    assert len(calls) == 2
    active = [(out, grad) for out, grad in zip(expected, grads) if out.requires_grad]
    outputs, vjps = zip(*active)
    ref_grads = torch.autograd.grad(outputs, targets, vjps)
    if boundary:
        torch.testing.assert_close(got[0], expected[0], rtol=0, atol=0)
    for a, b in zip((*got, *actual_grads), (*expected, *ref_grads)):
        if a.dtype == torch.float32:
            torch.testing.assert_close(a, b, rtol=2e-5, atol=5e-5)
        else:
            torch.testing.assert_close(a.float(), b.float(), rtol=0.01, atol=0.02)


def check_exact(width, rows):
    """Dyadic VJPs give an exact FP32 oracle, including repeated rows and an unused key."""
    x = torch.full((1, rows, width), 0.5, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    b = torch.ones_like(x, requires_grad=True)
    w = x.new_ones(width, requires_grad=True)
    g = x.new_full((4, width), 0.5, requires_grad=True)
    h = x.new_zeros(4, width, requires_grad=True)
    s = x.new_zeros(4, width, requires_grad=True)
    idx = torch.arange(rows, device=x.device) % 3
    r, y = fused.try_trainable_adaln(x, w, h, s, idx, 0.0, branch=b, gate=g)
    # The RMSNorm VJP of a constant vector in its radial direction vanishes.
    one = torch.ones_like(x)
    torch.testing.assert_close(r, one, atol=0, rtol=0)
    torch.testing.assert_close(y, one, atol=0, rtol=0)
    actual = torch.autograd.grad((r, y), (x, b, w, h, s, g), (one, one))
    counts = torch.stack([(idx == t).float().sum() for t in range(4)])[:, None].expand_as(g)
    expected = (one.float(), one.float() / 2, w.new_full(w.shape, rows, dtype=torch.float32), counts, counts, counts)
    for a, ref in zip(actual, expected):
        torch.testing.assert_close(a, ref.to(a.dtype), atol=0, rtol=0)
