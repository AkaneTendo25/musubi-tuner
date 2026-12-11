"""CPU regression tests for H3 Triton launch contracts."""

import ast
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from musubi_tuner.minimax_h3 import triton_kernels as kernels


def _mock_kernel(monkeypatch, name):
    kernel = MagicMock()
    monkeypatch.setattr(kernels, name, kernel, raising=False)
    return kernel.__getitem__.return_value


@pytest.fixture
def mock_triton(monkeypatch):
    monkeypatch.setattr(
        kernels,
        "triton",
        SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    )


@pytest.mark.parametrize("rows,wide", [(32, False), (74_898, False), (75_000, True), (150_000, True)])
def test_swiglu_dispatch_checks_full_projection(monkeypatch, mock_triton, rows, wide):
    fwd = _mock_kernel(monkeypatch, "_swiglu_fwd")
    bwd = _mock_kernel(monkeypatch, "_swiglu_bwd")
    projected = torch.empty(rows, 28_672, device="meta", requires_grad=True)
    output = kernels._FusedSwiGLU.apply(projected)
    if rows == 75_000:
        assert output.numel() < 2**31 < projected.numel()
    output.sum().backward()
    for launch in (fwd, bwd):
        assert launch.call_args.kwargs["USE_INT64_INDEX"] is wide


def test_index_boundary_counts_combined_strides_and_dense_outputs():
    assert not kernels._needs_int64_index(torch.empty(2**31 - 1, device="meta"))
    assert kernels._needs_int64_index(torch.empty(2**31, device="meta"))
    for last_stride, wide in [(2**30 - 1, False), (2**30, True)]:
        view = torch.empty_strided((2, 2), (2**30, last_stride), device="meta")
        assert kernels._needs_int64_index(view) is wide
    expanded = torch.empty((), device="meta").expand(2**16, 2**15)
    assert kernels._needs_int64_index(expanded)


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("sequence,wide_rope", [(16, None), (100_000, None), (16, "cos"), (16, "sin")])
def test_rope_dispatch_checks_chunked_qkv_and_rotary_views(monkeypatch, mock_triton, combined, sequence, wide_rope):
    prefix = "_combined_qk" if combined else "_rmsnorm_split_rope"
    fwd = _mock_kernel(monkeypatch, prefix + "_fwd")
    bwd = _mock_kernel(monkeypatch, prefix + "_bwd")
    qkv = torch.empty(1, sequence, 21_504, device="meta", requires_grad=True)
    query, key, _ = qkv.unflatten(-1, (168, 128)).chunk(3, dim=2)
    assert query.numel() < 2**31 and query.stride(1) == 21_504
    weight = torch.empty(128, device="meta")
    cos, sin = [
        torch.empty_strided((sequence, 128), (2**29 if wide_rope == name else 128, 1), device="meta") for name in ("cos", "sin")
    ]
    if combined:
        qo, ko = kernels._CombinedFusedQKRMSNormSplitRoPE.apply(query, key, weight, weight, cos, sin, 1e-6)
        (qo.sum() + ko.sum()).backward()
    else:
        kernels._FusedRMSNormSplitRoPE.apply(query, weight, cos, sin, 1e-6).sum().backward()
    for launch in (fwd, bwd):
        assert launch.call_args.kwargs["USE_INT64_INDEX"] is (sequence == 100_000 or wide_rope is not None)
        assert launch.call_args.args[-4:] == (*cos.stride(), *sin.stride())


def test_combined_rope_uses_dense_destinations_for_permuted_inputs(monkeypatch, mock_triton):
    _mock_kernel(monkeypatch, "_combined_qk_fwd")
    bwd = _mock_kernel(monkeypatch, "_combined_qk_bwd")
    query, key = [torch.empty(1, 2, 8, 128, device="meta", requires_grad=True).transpose(1, 2) for _ in range(2)]
    weight = torch.empty(128, device="meta")
    rope = torch.empty(8, 128, device="meta")
    qo, ko = kernels._CombinedFusedQKRMSNormSplitRoPE.apply(query, key, weight, weight, rope, rope, 1e-6)
    assert qo.is_contiguous() and ko.is_contiguous()
    (qo.sum() + ko.sum()).backward()
    dq, dk = bwd.call_args.args[10:12]
    assert dq.is_contiguous() and dk.is_contiguous()


@pytest.mark.parametrize("prefix", ["_swiglu", "_rmsnorm_split_rope", "_combined_qk"])
@pytest.mark.parametrize("direction", ["fwd", "bwd"])
def test_kernels_widen_before_index_arithmetic(prefix, direction):
    # These functions are defined only when Triton is installed.
    module = ast.parse(inspect.getsource(kernels))
    name = f"{prefix}_{direction}"
    kernel = next(node for node in ast.walk(module) if isinstance(node, ast.FunctionDef) and node.name == name)
    branch = next(node for node in kernel.body if isinstance(node, ast.If) and ast.unparse(node.test) == "USE_INT64_INDEX")
    first_arithmetic = min(node.lineno for node in ast.walk(kernel) if isinstance(node, ast.BinOp))
    assert branch.end_lineno < first_arithmetic
    assert sum(ast.unparse(node) == "tl.program_id(0)" for node in ast.walk(kernel) if isinstance(node, ast.Call)) == 1
    for index in ("pid",) if prefix == "_swiglu" else ("row", "offsets"):
        assert f"{index} = {index}.to(tl.int64)" in ast.unparse(branch)


@pytest.mark.parametrize("gradient", ["sum", "contiguous", "strided_rows", "strided_head"])
def test_sparse_backward_shares_unit_stride_gradient(monkeypatch, gradient):
    monkeypatch.setattr(kernels, "_launch_reference_block_sparse_fwd", lambda *args: args[7].zero_())
    dq = Mock(wraps=kernels._launch_reference_block_sparse_dq)
    dkv = Mock(wraps=kernels._launch_reference_block_sparse_dkv)
    monkeypatch.setattr(kernels, "_launch_reference_block_sparse_dq", dq)
    monkeypatch.setattr(kernels, "_launch_reference_block_sparse_dkv", dkv)
    dq_kernel = _mock_kernel(monkeypatch, "_reference_block_sparse_dq")
    dkv_kernel = _mock_kernel(monkeypatch, "_reference_block_sparse_dkv")
    query, key, value = [torch.randn(2, 4, 8, requires_grad=True) for _ in range(3)]
    routes = torch.zeros(2, 1, 1, dtype=torch.int32)
    output = kernels._ReferenceBlockSparseAttention.apply(
        query,
        key,
        value,
        routes,
        torch.ones_like(routes, dtype=torch.float32),
        torch.ones(4, dtype=torch.bool),
        torch.empty(0, dtype=torch.int32),
        4,
        False,
        False,
        4,
        4,
        4,
        1,
        4,
        4,
        1,
    )
    incoming = []
    output.register_hook(incoming.append)
    if gradient == "sum":
        output.sum().backward()
        assert incoming[0].stride() == (0, 0, 0)
        expected = torch.ones_like(output)
    else:
        expected = {
            "contiguous": torch.randn_like(output),
            "strided_rows": torch.randn(2, 8, 8)[:, ::2],
            "strided_head": torch.randn(2, 4, 16)[..., ::2],
        }[gradient]
        output.backward(expected)

    shared = dq.call_args.args[9]
    assert shared.stride(-1) == 1
    assert torch.equal(shared, expected)
    assert dkv.call_args.args[12] is shared
    assert dq_kernel.call_args.args[11] is dkv_kernel.call_args.args[12] is shared
    if expected.stride(-1) == 1 and gradient != "sum":
        assert shared.data_ptr() == expected.data_ptr()

    # A direct launcher call must enforce the same contract even without autograd.
    if gradient == "sum":
        for launch, index, kernel, kernel_index in ((dq, 9, dq_kernel, 11), (dkv, 12, dkv_kernel, 12)):
            args = list(launch.call_args.args)
            args[index] = incoming[0]
            launch(*args)
            actual = kernel.call_args.args[kernel_index]
            assert actual.stride(-1) == 1 and torch.equal(actual, expected)


def test_sparse_layout_rejects_unsupported_strides():
    lse = torch.empty(2, 4)
    head = torch.empty(2, 4, 8)
    kernels._check_sparse_layout(lse, head[:, ::2])
    with pytest.raises(ValueError, match="head dimensions"):
        kernels._check_sparse_layout(lse, head[..., ::2])
    with pytest.raises(ValueError, match="logsumexp"):
        kernels._check_sparse_layout(torch.empty(2, 8)[:, :4], head)
