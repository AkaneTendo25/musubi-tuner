"""Tests for self-contained SM120 FP8 E4M3 attention integration."""

from __future__ import annotations

from contextvars import ContextVar, copy_context
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3 import fp8_sm120_attention as fp8_attn_mod
from musubi_tuner.minimax_h3.attention_cache import AttentionCache, attention_cache_context, cached_attention
from musubi_tuner.minimax_h3.fp8_sm120_attention import (
    VALID_ATTENTION_KERNELS,
    sm120_fp8_attention,
    sm120_fp8_attention_available,
)
from musubi_tuner.minimax_h3.model import MiniMaxH3Attention, MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3.parsers import create_fft_parser, create_network_parser
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, h3_profile_category


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


def _is_sm120_cuda() -> bool:
    ok, _ = sm120_fp8_attention_available()
    return ok


def test_parser_accepts_h3_attention_kernel_choices() -> None:
    for factory in (create_network_parser, create_fft_parser):
        parser = factory()
        assert parser.parse_args([]).h3_attention_kernel == "default"
        for mode in VALID_ATTENTION_KERNELS:
            parsed = parser.parse_args(["--h3_attention_kernel", mode])
            assert parsed.h3_attention_kernel == mode
        with pytest.raises(SystemExit):
            parser.parse_args(["--h3_attention_kernel", "invalid_kernel"])


def test_validate_inputs_rejects_bad_shape_dtype_and_cpu() -> None:
    q = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    with pytest.raises((ValueError, RuntimeError)):
        sm120_fp8_attention(q, q, q)
    q_bad_dim = torch.randn(1, 16, 4, 64, dtype=torch.bfloat16)
    with pytest.raises((ValueError, RuntimeError)):
        sm120_fp8_attention(q_bad_dim, q_bad_dim, q_bad_dim)


def test_model_set_attention_kernel_validation() -> None:
    cfg = MiniMaxH3TransformerConfig(
        hidden_size=128,
        num_attention_heads=1,
        attention_head_dim=128,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=256,
        text_dim=64,
        time_embed_hidden_dim=128,
        time_embed_dim=64,
    )
    model = MiniMaxH3Transformer(cfg)
    with pytest.raises(ValueError, match="unsupported H3 attention kernel"):
        model.set_attention_kernel("bogus")

    with patch("musubi_tuner.minimax_h3.model.HAS_TRITON", True):
        model.set_attention_kernel("sm120_fp8")
        assert model.attention_kernel == "sm120_fp8"
        for module in model.modules():
            if isinstance(module, MiniMaxH3Attention):
                assert module.fp8_attention_kernel == "sm120_fp8"
        with pytest.raises(ValueError, match="cannot be combined"):
            model.set_int8_attention_mode("train")
        model.set_attention_kernel("default")
        assert model.attention_kernel == "default"


def test_trainer_validation_for_h3_attention_kernel() -> None:
    trainer = MiniMaxH3NetworkTrainer()
    parser = create_network_parser()
    base = parser.parse_args(["--sdpa", "--h3_attention_kernel", "sm120_fp8", "--compile"])
    base.gradient_checkpointing = True
    base.gradient_checkpointing_cpu_offload = False
    base.flash_attn = False
    base.flash3 = False
    base.flash4 = False
    base.blocks_to_swap = 0
    base.use_pinned_memory_for_block_swap = False
    base.block_swap_h2d_only = False
    base.block_swap_granularity = "block"
    base.fp8_base = False
    base.int8_convrot_base = False
    base.h3_convrot_int8 = False
    base.h3_convrot_int8_lora_fused = False

    # Compatible with --compile and --h3_attention_cache_blocks!
    base.h3_attention_cache_blocks = 12
    assert trainer.extra_metadata(base)["ss_h3_attention_kernel"] == "sm120_fp8"


def test_ensure_triton_allocator_respects_contextvar_and_existing() -> None:
    null_alloc = object()
    alloc_var: ContextVar[object] = ContextVar("fake_triton_allocator", default=null_alloc)
    fake_triton = SimpleNamespace(
        runtime=SimpleNamespace(_allocation=SimpleNamespace(_allocator=alloc_var, _NULL_ALLOCATOR=null_alloc)),
        set_allocator=alloc_var.set,
    )
    with patch.object(fp8_attn_mod, "HAS_TRITON", True), patch.object(fp8_attn_mod, "triton", fake_triton):
        # Context 1 (main thread) installs allocator.
        fp8_attn_mod._ensure_triton_allocator()
        assert alloc_var.get() is fp8_attn_mod._triton_cuda_allocator

        # Fresh context (simulating PyTorch CUDA autograd worker thread) starts with null_alloc and gets installed too.
        def _worker() -> object:
            alloc_var.set(null_alloc)
            fp8_attn_mod._ensure_triton_allocator()
            return alloc_var.get()

        assert copy_context().run(_worker) is fp8_attn_mod._triton_cuda_allocator

        # Existing non-null allocator (e.g. Inductor) must not be overwritten.
        custom_alloc = object()
        alloc_var.set(custom_alloc)
        fp8_attn_mod._ensure_triton_allocator()
        assert alloc_var.get() is custom_alloc


def test_profile_category_classifies_sm120_fp8_attention_kernels() -> None:
    assert h3_profile_category("_fwd_fp8_bshd_kernel") == "attention"
    assert h3_profile_category("_bwd_fp8_fused_tma_kernel") == "attention"
    assert h3_profile_category("_bwd_dkdv_tma_kernel") == "attention"
    assert h3_profile_category("_bwd_dq_tma_kernel") == "attention"
    assert h3_profile_category("_bwd_delta_bshd_kernel") == "attention"


def test_custom_op_fake_tensors_return_contiguous_strides() -> None:
    q = torch.empty((1, 2, 128, 128), dtype=torch.bfloat16).transpose(1, 2)
    assert not q.is_contiguous()
    out_infer = fp8_attn_mod._op_fwd_infer_fake(q, q, q, False)
    assert out_infer.shape == q.shape and out_infer.is_contiguous()
    out_train, q8, q8t, k8, k8t, v8, qs, ks, vs, lse = fp8_attn_mod._op_fwd_train_fake(q, q, q, False)
    assert out_train.shape == q.shape and out_train.is_contiguous()
    dq, dk, dv = fp8_attn_mod._op_bwd_prequant_fake(q, q, q8, q8t, k8, k8t, v8, qs, ks, vs, lse, False)
    for grad in (dq, dk, dv):
        assert grad.shape == q.shape and grad.is_contiguous()


@pytest.mark.skipif(not _is_sm120_cuda(), reason="requires Blackwell SM120+ CUDA GPU with Triton TMA")
@pytest.mark.parametrize("seq_len", [17, 64, 128, 137, 1808])
@pytest.mark.parametrize("hadamard", [False, True])
def test_sm120_fp8_attention_cuda_accuracy_fwd_bwd(seq_len: int, hadamard: bool) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    q = torch.randn(1, seq_len, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, seq_len, 8, 128, device=device, dtype=torch.bfloat16) + 0.5 * torch.randn(
        1, 1, 8, 128, device=device, dtype=torch.bfloat16
    )
    v = torch.randn(1, seq_len, 8, 128, device=device, dtype=torch.bfloat16)
    do = torch.randn(1, seq_len, 8, 128, device=device, dtype=torch.bfloat16) * 0.02

    qr, kr, vr = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        oref = F.scaled_dot_product_attention(qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2)).transpose(1, 2)
        oref.backward(do)

    qt, kt, vt = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    out = sm120_fp8_attention(qt, kt, vt, hadamard=hadamard)
    out.backward(do)

    assert torch.isfinite(out).all()
    assert torch.isfinite(qt.grad).all() and torch.isfinite(kt.grad).all() and torch.isfinite(vt.grad).all()
    assert _cos(out, oref) > 0.995
    assert _cos(qt.grad, qr.grad) > 0.993
    assert _cos(kt.grad, kr.grad) > 0.993
    assert _cos(vt.grad, vr.grad) > 0.995


@pytest.mark.skipif(not _is_sm120_cuda(), reason="requires Blackwell SM120+ CUDA GPU with Triton TMA")
def test_sm120_fp8_attention_cuda_fullgraph_compile_and_ckpt() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    q = torch.randn(1, 256, 8, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 256, 8, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 256, 8, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn(1, 256, 8, 128, device=device, dtype=torch.bfloat16) * 0.02

    @torch.compile(fullgraph=True)
    def compiled_fn(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return sm120_fp8_attention(a, b, c, hadamard=False)

    out = compiled_fn(q, k, v)
    out.backward(do)
    assert torch.isfinite(out).all()
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()

    # Gradient checkpointing + AttentionCache path
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    attn = MiniMaxH3Attention(1024, 8, 128, 1e-5, attention_mode="torch").to(device=device, dtype=torch.bfloat16)
    attn.fp8_attention_kernel = "sm120_fp8"
    cache = AttentionCache()

    def ckpt_fn(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        with attention_cache_context(cache):
            return cached_attention(attn, a, b, c, None)

    out_c = checkpoint(ckpt_fn, q2, k2, v2, use_reentrant=False)
    out_c.backward(do.flatten(2, 3))
    assert cache.state is None
    assert torch.isfinite(out_c).all()
    assert _cos(out_c.reshape_as(out), out) > 0.9999
    assert _cos(q2.grad, q.grad) > 0.999
    assert _cos(k2.grad, k.grad) > 0.999
    assert _cos(v2.grad, v.grad) > 0.999
