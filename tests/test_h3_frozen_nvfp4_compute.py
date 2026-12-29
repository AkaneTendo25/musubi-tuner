"""Tests for frozen NVFP4 native compute modes (MXFP8/W4A4) and LoRA LinearCache."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3.frozen_nvfp4 import (
    decode_weight,
    pack_weight,
    prepare_linear,
    validate_options,
)
from musubi_tuner.minimax_h3.frozen_nvfp4_quant import (
    FROZEN_NVFP4_COMPUTE_MODES,
    convert_comfy_payload_to_native,
    decode_native_weight_reference,
    decode_nvfp4_to_mxfp8,
    decode_nvfp4_to_mxfp8_transposed,
    pack_weight_native,
)
from musubi_tuner.minimax_h3.linear_cache import (
    LinearOutputOffloader,
    linear_cache_context,
    wrap_cached_linear,
)
from musubi_tuner.minimax_h3.parsers import create_network_parser
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer


def _is_blackwell_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def test_convert_comfy_payload_to_native_bit_exact_decode() -> None:
    torch.manual_seed(0)
    w = torch.randn(128, 256, dtype=torch.bfloat16)
    comfy = pack_weight(w)
    native = convert_comfy_payload_to_native(comfy, 128, 256)
    assert native.numel() == comfy.numel()
    assert native.dtype == torch.uint8

    ref = decode_weight(comfy, 128, 256, torch.bfloat16)
    got = decode_native_weight_reference(native, 128, 256, torch.bfloat16)
    assert torch.equal(ref, got)


def test_pack_weight_native_cpu_and_validation() -> None:
    torch.manual_seed(1)
    w = torch.randn(128, 128, dtype=torch.bfloat16)
    native = pack_weight_native(w)
    decoded = decode_native_weight_reference(native, 128, 128, torch.bfloat16)
    assert _cos_sim(decoded, w) > 0.99

    for mode in FROZEN_NVFP4_COMPUTE_MODES:
        validate_options(
            blocks_to_swap=0,
            h2d_only=False,
            granularity="block",
            fp8_base=False,
            int8_base=False,
            convrot_int8=False,
            compute_mode=mode,
        )
    with pytest.raises(ValueError, match="unsupported --h3_frozen_nvfp4_compute"):
        validate_options(
            blocks_to_swap=0,
            h2d_only=False,
            granularity="block",
            fp8_base=False,
            int8_base=False,
            convrot_int8=False,
            compute_mode="int4",
        )

    parser = create_network_parser()
    trainer = MiniMaxH3NetworkTrainer()
    args = parser.parse_args(
        [
            "--dit",
            "dummy.safetensors",
            "--dataset_config",
            "dummy.toml",
            "--output_dir",
            "out",
            "--mixed_precision",
            "bf16",
            "--sdpa",
            "--network_module",
            "networks.lora_minimax_h3",
            "--h3_frozen_nvfp4_compute",
            "mxfp8",
        ]
    )
    with pytest.raises(ValueError, match="--h3_frozen_nvfp4_compute requires --h3_frozen_nvfp4"):
        trainer.handle_model_specific_args(args)


def test_prepare_linear_native_requires_128_alignment() -> None:
    lin = nn.Linear(64, 64, bias=False)
    payload = pack_weight(torch.randn(64, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="divisible by 128"):
        prepare_linear(lin, payload, compute_mode="mxfp8")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for LinearCache + FrozenNvfp4 test")
def test_frozen_nvfp4_bf16_linear_cache_lora_bit_exact() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    w1 = torch.randn(128, 128, device=device, dtype=torch.bfloat16)
    w2 = torch.randn(128, 128, device=device, dtype=torch.bfloat16)
    p1 = pack_weight(w1)
    p2 = pack_weight(w2)

    def _make_block():
        l1 = prepare_linear(nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16), p1.clone())
        l2 = prepare_linear(nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16), p2.clone())
        down1 = nn.Linear(128, 8, bias=False, device=device, dtype=torch.bfloat16)
        up1 = nn.Linear(8, 128, bias=False, device=device, dtype=torch.bfloat16)
        down2 = nn.Linear(128, 8, bias=False, device=device, dtype=torch.bfloat16)
        up2 = nn.Linear(8, 128, bias=False, device=device, dtype=torch.bfloat16)
        return l1, l2, down1, up1, down2, up2

    b_ref = _make_block()
    b_cache = _make_block()
    for p_dst, p_src in zip(
        [m.weight for m in b_cache[2:]],
        [m.weight for m in b_ref[2:]],
        strict=True,
    ):
        p_dst.data.copy_(p_src.data)

    wrap_cached_linear(b_cache[0], "fc1")
    wrap_cached_linear(b_cache[1], "fc2")

    x_ref = torch.randn(2, 37, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_cache = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 37, 128, device=device, dtype=torch.bfloat16)

    def _run_block(blk, x):
        l1, l2, d1, u1, d2, u2 = blk
        h = torch.nn.functional.silu(l1(x) + u1(d1(x)))
        return l2(h) + u2(d2(h))

    y_ref = checkpoint(lambda t: _run_block(b_ref, t), x_ref, use_reentrant=False)
    y_ref.backward(grad_out)

    offloader = LinearOutputOffloader()
    offloader.begin_forward()
    cache = offloader.make_block_cache(0, frozenset({"fc1", "fc2"}))

    def _cached_fwd(t):
        if cache.has_pending_recompute():
            cache.on_recompute_enter()
        with linear_cache_context(cache):
            return _run_block(b_cache, t)

    y_cache = checkpoint(_cached_fwd, x_cache, use_reentrant=False)
    y_cache.backward(grad_out)

    assert offloader.recompute_hits == 2
    assert torch.equal(y_ref, y_cache)
    assert torch.equal(x_ref.grad, x_cache.grad)
    for m_ref, m_c in zip(b_ref[2:], b_cache[2:], strict=True):
        assert torch.equal(m_ref.weight.grad, m_c.weight.grad)


@pytest.mark.skipif(not _is_blackwell_cuda(), reason="Blackwell SM100+/SM120+ CUDA required")
def test_fused_nvfp4_to_mxfp8_matches_reference_exact() -> None:
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _pack, _pack_transposed

    torch.manual_seed(42)
    device = torch.device("cuda")
    w = torch.randn(256, 384, device=device, dtype=torch.bfloat16)
    native = pack_weight_native(w)
    w_ref = decode_native_weight_reference(native, 256, 384, torch.bfloat16)

    q_ref, s_ref = _pack(w_ref)
    q_got, s_got = decode_nvfp4_to_mxfp8(native, 256, 384)
    assert torch.equal(q_ref.view(torch.uint8), q_got.view(torch.uint8))
    assert torch.equal(s_ref.view(torch.uint8), s_got.view(torch.uint8))

    qt_ref, st_ref = _pack_transposed(w_ref)
    qt_got, st_got = decode_nvfp4_to_mxfp8_transposed(native, 256, 384)
    assert torch.equal(qt_ref.view(torch.uint8), qt_got.view(torch.uint8))
    assert torch.equal(st_ref.view(torch.uint8), st_got.view(torch.uint8))


@pytest.mark.skipif(not _is_blackwell_cuda(), reason="Blackwell SM100+/SM120+ CUDA required")
@pytest.mark.parametrize(
    "compute_mode,min_cos_y,min_cos_dx",
    [
        ("mxfp8", 0.998, 0.998),
        ("w4a4_mxfp8", 0.985, 0.998),
        ("w4a4", 0.985, 0.975),
    ],
)
def test_frozen_nvfp4_native_compute_modes_accuracy_and_compile(compute_mode: str, min_cos_y: float, min_cos_dx: float) -> None:
    torch.manual_seed(123)
    device = torch.device("cuda")
    rows, width = 256, 384
    w = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
    bias = torch.randn(rows, device=device, dtype=torch.bfloat16)
    native = pack_weight_native(w)
    w_ref = decode_native_weight_reference(native, rows, width, torch.bfloat16)

    lin = prepare_linear(
        nn.Linear(width, rows, bias=True, device=device, dtype=torch.bfloat16),
        native,
        compute_mode=compute_mode,
    )
    lin.bias.data.copy_(bias)
    lin.bias.requires_grad_(False)

    # Non-128-multiple M tests padding + slicing path.
    x = torch.randn(173, width, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(173, rows, device=device, dtype=torch.bfloat16)

    y_ref = torch.nn.functional.linear(x.detach(), w_ref, bias)
    dx_ref = g @ w_ref

    compiled = torch.compile(lin, fullgraph=True)
    y = compiled(x)
    y.backward(g)

    assert _cos_sim(y, y_ref) >= min_cos_y
    assert _cos_sim(x.grad, dx_ref) >= min_cos_dx


def test_native_payload_cpu_unaligned_offset_and_shape_guards() -> None:
    torch.manual_seed(9)
    w = torch.randn(128, 128, dtype=torch.bfloat16)
    native = pack_weight_native(w)
    # Place native payload at a non-4-byte-aligned offset on CPU.
    slab = torch.empty(native.numel() + 1, dtype=torch.uint8)
    slab[1:].copy_(native)
    unaligned = slab[1:]
    assert unaligned.storage_offset() % 4 == 1
    ref = decode_native_weight_reference(native, 128, 128, torch.bfloat16)
    got = decode_native_weight_reference(unaligned, 128, 128, torch.bfloat16)
    assert torch.equal(ref, got)

    from musubi_tuner.minimax_h3.frozen_nvfp4_quant import frozen_nvfp4_backward_dx, frozen_nvfp4_forward

    for mode in ("mxfp8", "w4a4_mxfp8", "w4a4"):
        empty_x = torch.empty((2, 0, 128), dtype=torch.bfloat16)
        empty_y = frozen_nvfp4_forward(empty_x, native, None, 128, 128, mode)
        assert empty_y.shape == (2, 0, 128)
        empty_dx = frozen_nvfp4_backward_dx(empty_y, native, 128, 128, mode)
        assert empty_dx.shape == (2, 0, 128)
        with pytest.raises(ValueError, match="expected last dim 128"):
            frozen_nvfp4_forward(torch.zeros((2, 64), dtype=torch.bfloat16), native, None, 128, 128, mode)
        with pytest.raises(ValueError, match="expected last dim 128"):
            frozen_nvfp4_backward_dx(torch.zeros((2, 64), dtype=torch.bfloat16), native, 128, 128, mode)


def test_backend_and_integration_accept_frozen_nvfp4_compute() -> None:
    import inspect

    from musubi_tuner.minimax_h3 import backend, integration, model_loader

    for mod, fn_name in (
        (backend, "create_training_backend"),
        (integration, "create_training_backend"),
        (model_loader, "load_transformer"),
    ):
        sig = inspect.signature(getattr(mod, fn_name))
        assert "frozen_nvfp4_compute" in sig.parameters
        assert sig.parameters["frozen_nvfp4_compute"].default == "bf16"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_absmax_and_unit_scale_streams_and_graph():
    from musubi_tuner.minimax_h3.frozen_nvfp4_quant import _abs_max_bf16
    from musubi_tuner.minimax_h3.nvfp4.linear import _unit_scale

    results = []
    for stream in (torch.cuda.Stream(), torch.cuda.Stream()):
        with torch.cuda.stream(stream):
            x = torch.empty(4096 * 513 + 1, device="cuda", dtype=torch.bfloat16)
            unit = _unit_scale(x.device)
            assert _unit_scale(x.device) is unit
            for value in (91.0, -3.0, 0.0, float("inf"), float("nan")):
                x.zero_()
                x[-1] = value
                results.append((_abs_max_bf16(x), x.abs().max().float().clamp_min(1e-12)))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = _abs_max_bf16(x, clamp_min_eps=False) * _unit_scale(x.device)
            x.fill_(-5)
            graph.replay()
            results.append((y, x.abs().max().float()))
        torch.cuda.current_stream().wait_stream(stream)
    for y, expected in results:
        torch.testing.assert_close(y, expected, rtol=0, atol=0, equal_nan=True)
