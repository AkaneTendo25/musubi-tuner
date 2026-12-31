"""Unit and CUDA tests for the fused QKV unpack + Q/K RMSNorm + split RoPE custom op."""

from __future__ import annotations

import copy

import pytest
import torch

from musubi_tuner.minimax_h3 import fused_qkv_norm_rope, perf_telemetry
from musubi_tuner.minimax_h3.model import (
    MiniMaxH3Attention,
    MiniMaxH3TransformerBlock,
    MiniMaxH3TransformerConfig,
    _apply_rotary_emb,
)


def _eager_reference(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.unflatten(-1, (heads, head_dim))
    k = k.unflatten(-1, (heads, head_dim))
    v = v.unflatten(-1, (heads, head_dim))
    q = torch.nn.functional.rms_norm(q, (head_dim,), qw, eps)
    k = torch.nn.functional.rms_norm(k, (head_dim,), kw, eps)
    q = _apply_rotary_emb(q.float(), cos.float(), sin.float()).to(qkv.dtype)
    k = _apply_rotary_emb(k.float(), cos.float(), sin.float()).to(qkv.dtype)
    return q, k, v


def test_try_fused_qkv_norm_rope_cpu_falls_back_and_records_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    perf_telemetry.reset_fallback_counts()
    monkeypatch.delenv("MUSUBI_TUNER_H3_PERF_WARN", raising=False)

    qkv = torch.randn(1, 4, 3 * 2 * 16, dtype=torch.bfloat16)
    qw = torch.ones(16, dtype=torch.bfloat16)
    kw = torch.ones(16, dtype=torch.bfloat16)
    cos = torch.ones(4, 12, dtype=torch.float32)
    sin = torch.zeros(4, 12, dtype=torch.float32)

    assert fused_qkv_norm_rope.try_fused_qkv_norm_rope(qkv, qw, kw, cos, sin, 2, 16, 1e-6) is None
    counts = perf_telemetry.get_fallback_counts()
    assert any(op == "qkv_norm_rope" for op, _reason in counts)
    perf_telemetry.reset_fallback_counts()


def test_cpu_custom_op_reference_matches_eager_fwd_and_bwd() -> None:
    torch.manual_seed(0)
    batch, seq, heads, head_dim, rot_dim = 2, 11, 3, 16, 12
    eps = 1e-5
    qkv_ref = torch.randn(batch, seq, 3 * heads * head_dim, dtype=torch.bfloat16, requires_grad=True)
    qw_ref = torch.randn(head_dim, dtype=torch.bfloat16, requires_grad=True)
    kw_ref = torch.randn(head_dim, dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(seq, rot_dim, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()

    qkv_op = qkv_ref.detach().clone().requires_grad_(True)
    qw_op = qw_ref.detach().clone().requires_grad_(True)
    kw_op = kw_ref.detach().clone().requires_grad_(True)

    qr, kr, vr = _eager_reference(qkv_ref, qw_ref, kw_ref, cos, sin, heads, head_dim, eps)
    qo, ko, vo, _, _ = fused_qkv_norm_rope._qkv_norm_rope_fwd_op(qkv_op, qw_op, kw_op, cos, sin, heads, head_dim, eps)

    torch.testing.assert_close(qo, qr, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(ko, kr, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(vo, vr, rtol=0.0, atol=0.0)
    assert qo.is_contiguous() and ko.is_contiguous() and vo.is_contiguous()

    gq, gk, gv = torch.randn_like(qr), torch.randn_like(kr), torch.randn_like(vr)
    (qr * gq + kr * gk + vr * gv).sum().backward()
    (qo * gq + ko * gk + vo * gv).sum().backward()

    torch.testing.assert_close(qkv_op.grad, qkv_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(qw_op.grad, qw_ref.grad, rtol=3e-2, atol=5e-2)
    torch.testing.assert_close(kw_op.grad, kw_ref.grad, rtol=3e-2, atol=5e-2)


def test_try_fused_qkv_norm_rope_fullgraph_compile_leaves_telemetry_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    perf_telemetry.reset_fallback_counts()
    monkeypatch.setattr(fused_qkv_norm_rope, "HAS_TRITON", False)

    def _run(qkv, qw, kw, cos, sin):
        assert fused_qkv_norm_rope.try_fused_qkv_norm_rope(qkv, qw, kw, cos, sin, 2, 16, 1e-6) is None
        return qkv

    compiled = torch.compile(_run, fullgraph=True, backend="eager")
    qkv = torch.randn(1, 4, 3 * 2 * 16, dtype=torch.bfloat16)
    qw = torch.ones(16, dtype=torch.bfloat16)
    kw = torch.ones(16, dtype=torch.bfloat16)
    cos = torch.ones(4, 12, dtype=torch.float32)
    sin = torch.zeros(4, 12, dtype=torch.float32)
    compiled(qkv, qw, kw, cos, sin)
    assert perf_telemetry.get_fallback_counts() == {}


def test_project_qkv_dispatches_to_fused_helper_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    attn = MiniMaxH3Attention(32, 2, 16, 1e-6, attention_mode="torch").bfloat16()
    attn.fused_qk_norm_rope = True
    called = []

    def _fake_fused(qkv, qw, kw, cos, sin, heads, head_dim, eps):
        called.append((tuple(qkv.shape), heads, head_dim, eps))
        q, k, v = qkv.chunk(3, dim=-1)
        return (
            q.unflatten(-1, (heads, head_dim)).contiguous(),
            k.unflatten(-1, (heads, head_dim)).contiguous(),
            v.unflatten(-1, (heads, head_dim)).contiguous(),
        )

    monkeypatch.setattr("musubi_tuner.minimax_h3.model.try_fused_qkv_norm_rope", _fake_fused)
    x = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    rotary = (torch.ones(5, 12, dtype=torch.float32), torch.zeros(5, 12, dtype=torch.float32))
    q, k, v = attn.project_qkv(x, rotary)
    assert called == [((1, 5, 96), 2, 16, 1e-6)]
    assert q.shape == k.shape == v.shape == (1, 5, 2, 16)


def test_project_qkv_cpu_fallback_records_single_telemetry_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    perf_telemetry.reset_fallback_counts()
    monkeypatch.delenv("MUSUBI_TUNER_H3_PERF_WARN", raising=False)
    attn = MiniMaxH3Attention(32, 2, 16, 1e-6, attention_mode="torch").bfloat16()
    attn.fused_qk_norm_rope = True
    x = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    rotary = (torch.ones(5, 12, dtype=torch.bfloat16), torch.zeros(5, 12, dtype=torch.bfloat16))
    attn.project_qkv(x, rotary)
    counts = perf_telemetry.get_fallback_counts()
    assert any(op == "qkv_norm_rope" for op, _reason in counts)
    assert not any(op == "qk_norm_rope" for op, _reason in counts)
    perf_telemetry.reset_fallback_counts()


def test_cpu_custom_op_opcheck_and_dynamic_compile() -> None:
    torch.manual_seed(3)
    for batch, seq in ((1, 7), (1, 1)):
        qkv = torch.randn(batch, seq, 3 * 2 * 16, dtype=torch.bfloat16, requires_grad=True)
        qw = torch.randn(16, dtype=torch.bfloat16, requires_grad=True)
        kw = torch.randn(16, dtype=torch.bfloat16, requires_grad=True)
        angles = torch.randn(seq, 12, dtype=torch.float32)
        cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
        torch.library.opcheck(
            fused_qkv_norm_rope._qkv_norm_rope_fwd_op,
            (qkv, qw, kw, cos, sin, 2, 16, 1e-5),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
        )
        qo, ko, vo, q_inv, k_inv = fused_qkv_norm_rope._qkv_norm_rope_fwd_op(qkv, qw, kw, cos, sin, 2, 16, 1e-5)
        assert vo.untyped_storage().data_ptr() != qkv.untyped_storage().data_ptr()
        assert not q_inv.requires_grad and not k_inv.requires_grad

    qkv = torch.randn(1, 7, 3 * 2 * 16, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.randn(16, dtype=torch.bfloat16, requires_grad=True)
    kw = torch.randn(16, dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(7, 12, dtype=torch.float32)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()

    def _fn(t_qkv, t_qw, t_kw, t_cos, t_sin):
        qo, ko, vo, _, _ = fused_qkv_norm_rope._qkv_norm_rope_fwd_op(t_qkv, t_qw, t_kw, t_cos, t_sin, 2, 16, 1e-5)
        return (qo + ko + vo).sum()

    compiled = torch.compile(_fn, fullgraph=True, dynamic=True, backend="aot_eager")
    loss = compiled(qkv, qw, kw, cos, sin)
    loss.backward()
    assert qkv.grad is not None and qw.grad is not None and kw.grad is not None


def test_custom_op_input_validation_and_rope_grad_guards() -> None:
    qkv = torch.randn(1, 4, 3 * 2 * 16, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(16, dtype=torch.bfloat16, requires_grad=True)
    kw = torch.ones(16, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.ones(4, 12, dtype=torch.float32)
    sin = torch.zeros(4, 12, dtype=torch.float32)

    with pytest.raises(ValueError, match="qw and kw"):
        fused_qkv_norm_rope._qkv_norm_rope_fwd_op(qkv, torch.ones(8, dtype=torch.bfloat16), kw, cos, sin, 2, 16, 1e-5)
    with pytest.raises(ValueError, match="qkv last dim"):
        fused_qkv_norm_rope._qkv_norm_rope_fwd_op(qkv[..., :-1], qw, kw, cos, sin, 2, 16, 1e-5)
    with pytest.raises(ValueError, match="q_inv"):
        dq = torch.zeros(1, 4, 2, 16, dtype=torch.bfloat16)
        fused_qkv_norm_rope._qkv_norm_rope_bwd_op(
            dq,
            dq,
            dq,
            qkv,
            qw,
            kw,
            cos,
            sin,
            torch.ones(4, dtype=torch.float32),
            torch.ones(8, dtype=torch.float32),
            2,
            16,
            True,
            True,
        )
    with pytest.raises(ValueError, match="CUDA grid bounds"):
        fused_qkv_norm_rope._validate_cuda_launch_bounds((1 << 31), 2, 16)
    with pytest.raises(ValueError, match="CUDA grid bounds"):
        fused_qkv_norm_rope._validate_cuda_launch_bounds(4, 65536 * 4, 16)

    # Differentiable rotary inputs must not silently drop gradients
    cos_grad = cos.clone().requires_grad_(True)
    qo, ko, vo, _, _ = fused_qkv_norm_rope._qkv_norm_rope_fwd_op(qkv, qw, kw, cos_grad, sin, 2, 16, 1e-5)
    with pytest.raises(RuntimeError, match="rotary cos/sin"):
        (qo + ko + vo).sum().backward()

    # Direct mixed-dtype dv check on CPU reference path
    _, _, _, q_inv, k_inv = fused_qkv_norm_rope._qkv_norm_rope_fwd_op(qkv.detach(), qw.detach(), kw.detach(), cos, sin, 2, 16, 1e-5)
    dq = torch.randn(1, 4, 2, 16, dtype=torch.bfloat16)
    dk = torch.randn(1, 4, 2, 16, dtype=torch.bfloat16)
    dv_fp32 = torch.randn(1, 4, 2, 16, dtype=torch.float32)
    dqkv, _, _ = fused_qkv_norm_rope._qkv_norm_rope_bwd_op(
        dq, dk, dv_fp32, qkv.detach(), qw.detach(), kw.detach(), cos, sin, q_inv, k_inv, 2, 16, False, False
    )
    inner = 2 * 16
    assert torch.equal(dqkv[..., 2 * inner :], dv_fp32.to(torch.bfloat16).flatten(-2, -1))


def _eager_reference_fp32(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.unflatten(-1, (heads, head_dim))
    k = k.unflatten(-1, (heads, head_dim))
    v = v.unflatten(-1, (heads, head_dim))
    q = torch.nn.functional.rms_norm(q, (head_dim,), qw, eps)
    k = torch.nn.functional.rms_norm(k, (head_dim,), kw, eps)
    q = _apply_rotary_emb(q, cos.float(), sin.float())
    k = _apply_rotary_emb(k, cos.float(), sin.float())
    return q, k, v


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_qkv_norm_rope.HAS_TRITON,
    reason="requires CUDA and Triton",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch,seq,heads,head_dim,rot_dim", [(1, 137, 56, 128, 96), (2, 43, 5, 64, 48)])
def test_cuda_triton_fwd_and_bwd_match_eager_reference(
    dtype: torch.dtype, batch: int, seq: int, heads: int, head_dim: int, rot_dim: int
) -> None:
    torch.manual_seed(42)
    eps = 1e-5
    qkv_ref = torch.randn(batch, seq, 3 * heads * head_dim, device="cuda", dtype=dtype, requires_grad=True)
    qw_ref = torch.randn(head_dim, device="cuda", dtype=dtype, requires_grad=True)
    kw_ref = torch.randn(head_dim, device="cuda", dtype=dtype, requires_grad=True)
    angles = torch.randn(seq, rot_dim, device="cuda", dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()

    qkv_fp32 = qkv_ref.detach().float().requires_grad_(True)
    qw_fp32 = qw_ref.detach().float().requires_grad_(True)
    kw_fp32 = kw_ref.detach().float().requires_grad_(True)

    qkv_tri = qkv_ref.detach().clone().requires_grad_(True)
    qw_tri = qw_ref.detach().clone().requires_grad_(True)
    kw_tri = kw_ref.detach().clone().requires_grad_(True)

    qr, kr, vr = _eager_reference(qkv_ref, qw_ref, kw_ref, cos, sin, heads, head_dim, eps)
    qf, kf, vf = _eager_reference_fp32(qkv_fp32, qw_fp32, kw_fp32, cos, sin, heads, head_dim, eps)
    res = fused_qkv_norm_rope.try_fused_qkv_norm_rope(qkv_tri, qw_tri, kw_tri, cos, sin, heads, head_dim, eps)
    assert res is not None
    qt, kt, vt = res
    assert qt.is_contiguous() and kt.is_contiguous() and vt.is_contiguous()

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(qt, qr, rtol=tol, atol=tol)
    torch.testing.assert_close(kt, kr, rtol=tol, atol=tol)
    torch.testing.assert_close(vt, vr, rtol=0.0, atol=0.0)

    gq, gk, gv = torch.randn_like(qr), torch.randn_like(kr), torch.randn_like(vr)
    (qr * gq + kr * gk + vr * gv).sum().backward()
    (qf * gq.float() + kf * gk.float() + vf * gv.float()).sum().backward()
    (qt * gq + kt * gk + vt * gv).sum().backward()

    gtol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(qkv_tri.grad, qkv_ref.grad, rtol=gtol, atol=gtol)
    # Weight grads sum over B*S*H terms (up to 7672); the fused kernel keeps RoPE backward in FP32
    # without the intermediate BF16/FP16 cast of eager rms_norm->.float(), so check strict elementwise
    # parity against the FP32 oracle and tight relative-L2 parity against eager BF16/FP16.
    w_rtol = 1.5e-2 if dtype == torch.bfloat16 else 3e-3
    w_atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(qw_tri.grad, qw_fp32.grad.to(dtype), rtol=w_rtol, atol=w_atol)
    torch.testing.assert_close(kw_tri.grad, kw_fp32.grad.to(dtype), rtol=w_rtol, atol=w_atol)
    max_rel = 5e-3 if dtype == torch.bfloat16 else 1e-3
    assert _rel_l2(qw_tri.grad, qw_ref.grad) < max_rel
    assert _rel_l2(kw_tri.grad, kw_ref.grad) < max_rel


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_qkv_norm_rope.HAS_TRITON,
    reason="requires CUDA and Triton",
)
def test_cuda_triton_determinism_frozen_weights_and_mixed_dv_dtype() -> None:
    torch.manual_seed(7)
    batch, seq, heads, head_dim, rot_dim = 1, 257, 16, 128, 96
    qkv = torch.randn(batch, seq, 3 * heads * head_dim, device="cuda", dtype=torch.bfloat16)
    qw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(seq, rot_dim, device="cuda", dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()
    gq = torch.randn(batch, seq, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    gk = torch.randn(batch, seq, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    gv_fp32 = torch.randn(batch, seq, heads, head_dim, device="cuda", dtype=torch.float32)

    # Bitwise deterministic weight gradients across repeated runs
    grads = []
    for _ in range(2):
        qkv_i = qkv.clone().requires_grad_(True)
        qw_i = qw.clone().requires_grad_(True)
        kw_i = kw.clone().requires_grad_(True)
        qt, kt, vt = fused_qkv_norm_rope.try_fused_qkv_norm_rope(qkv_i, qw_i, kw_i, cos, sin, heads, head_dim, 1e-5)
        (qt.float() * gq.float() + kt.float() * gk.float() + vt.float() * gv_fp32).sum().backward()
        grads.append((qkv_i.grad.clone(), qw_i.grad.clone(), kw_i.grad.clone()))
    assert torch.equal(grads[0][0], grads[1][0])
    assert torch.equal(grads[0][1], grads[1][1])
    assert torch.equal(grads[0][2], grads[1][2])

    # Frozen q_weight / k_weight (LoRA regime) still computes dqkv cleanly
    qkv_lora = qkv.clone().requires_grad_(True)
    qt, kt, vt = fused_qkv_norm_rope.try_fused_qkv_norm_rope(qkv_lora, qw.detach(), kw.detach(), cos, sin, heads, head_dim, 1e-5)
    (qt * gq + kt * gk + vt * gv_fp32.to(torch.bfloat16)).sum().backward()
    assert qkv_lora.grad is not None and torch.isfinite(qkv_lora.grad).all()
    torch.testing.assert_close(qkv_lora.grad, grads[0][0], rtol=2e-2, atol=2e-2)

    # Direct mixed-dtype dv check on CUDA Triton backward op (bypasses autograd cast-back)
    _, _, _, q_inv, k_inv = fused_qkv_norm_rope._qkv_norm_rope_fwd_op(qkv, qw, kw, cos, sin, heads, head_dim, 1e-5)
    dqkv_mixed, _, _ = fused_qkv_norm_rope._qkv_norm_rope_bwd_op(
        gq, gk, gv_fp32, qkv, qw, kw, cos, sin, q_inv, k_inv, heads, head_dim, False, False
    )
    inner = heads * head_dim
    assert torch.equal(dqkv_mixed[..., 2 * inner :], gv_fp32.to(torch.bfloat16).flatten(-2, -1))

    # Differentiable rotary cos/sin falls back to eager instead of dropping rotary gradients
    perf_telemetry.reset_fallback_counts()
    cos_grad = cos.clone().requires_grad_(True)
    assert fused_qkv_norm_rope.try_fused_qkv_norm_rope(qkv, qw, kw, cos_grad, sin, heads, head_dim, 1e-5) is None
    assert perf_telemetry.get_fallback_counts().get(("qkv_norm_rope", "rope_grad"), 0) == 1
    perf_telemetry.reset_fallback_counts()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_qkv_norm_rope.HAS_TRITON,
    reason="requires CUDA and Triton",
)
def test_cuda_transformer_block_fullgraph_compile_with_checkpointing() -> None:
    torch.manual_seed(11)
    cfg = MiniMaxH3TransformerConfig(
        hidden_size=256,
        num_attention_heads=4,
        attention_head_dim=64,
        ffn_dim=512,
        time_embed_dim=128,
        num_layers=1,
        num_refiner_layers=1,
        rope_freq_dim=8,
    )
    ref_blk = MiniMaxH3TransformerBlock(cfg).to(device="cuda", dtype=torch.bfloat16)
    cand_blk = copy.deepcopy(ref_blk)
    ref_blk.attn.fused_qk_norm_rope = False
    cand_blk.attn.fused_qk_norm_rope = True

    compiled_cand = torch.compile(cand_blk, fullgraph=True)

    x_ref = torch.randn(1, 64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_cand = x_ref.detach().clone().requires_grad_(True)
    temb_ref = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    temb_cand = temb_ref.detach().clone().requires_grad_(True)
    adaln_idx = torch.arange(64, device="cuda", dtype=torch.int64) % 3
    angles = torch.randn(64, 48, device="cuda", dtype=torch.float32)
    rotary = (angles.cos(), angles.sin())

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ref = torch.utils.checkpoint.checkpoint(
            lambda h, t: ref_blk(h, t, adaln_idx, rotary, None), x_ref, temb_ref, use_reentrant=False
        )
        out_cand = torch.utils.checkpoint.checkpoint(
            lambda h, t: compiled_cand(h, t, adaln_idx, rotary, None), x_cand, temb_cand, use_reentrant=False
        )

    torch.testing.assert_close(out_cand, out_ref, rtol=3e-2, atol=3e-2)
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_cand.backward(grad_out)

    torch.testing.assert_close(x_cand.grad, x_ref.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(cand_blk.attn.q_norm.weight.grad, ref_blk.attn.q_norm.weight.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(cand_blk.attn.k_norm.weight.grad, ref_blk.attn.k_norm.weight.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(cand_blk.attn.qkv_proj.weight.grad, ref_blk.attn.qkv_proj.weight.grad, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_qkv_norm_rope.HAS_TRITON,
    reason="requires CUDA and Triton",
)
def test_cuda_triton_bf16_rope_full_rotary_and_large_token_grid() -> None:
    torch.manual_seed(19)
    # 1) Production-style BF16 cos/sin with rot_dim == head_dim (no host FP32 cast)
    batch, seq, heads, head_dim, rot_dim = 1, 64, 4, 64, 64
    qkv_ref = torch.randn(batch, seq, 3 * heads * head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw_ref = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kw_ref = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(seq, rot_dim, device="cuda", dtype=torch.float32)
    cos_bf16, sin_bf16 = angles.cos().bfloat16(), angles.sin().bfloat16()

    qkv_tri = qkv_ref.detach().clone().requires_grad_(True)
    qw_tri = qw_ref.detach().clone().requires_grad_(True)
    kw_tri = kw_ref.detach().clone().requires_grad_(True)

    qr, kr, vr = _eager_reference(qkv_ref, qw_ref, kw_ref, cos_bf16, sin_bf16, heads, head_dim, 1e-5)
    qt, kt, vt = fused_qkv_norm_rope.try_fused_qkv_norm_rope(qkv_tri, qw_tri, kw_tri, cos_bf16, sin_bf16, heads, head_dim, 1e-5)
    torch.testing.assert_close(qt, qr, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(kt, kr, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(vt, vr, rtol=0.0, atol=0.0)
    gq, gk, gv = torch.randn_like(qr), torch.randn_like(kr), torch.randn_like(vr)
    (qr * gq + kr * gk + vr * gv).sum().backward()
    (qt * gq + kt * gk + vt * gv).sum().backward()
    torch.testing.assert_close(qkv_tri.grad, qkv_ref.grad, rtol=3e-2, atol=3e-2)
    assert _rel_l2(qw_tri.grad, qw_ref.grad) < 5e-3
    assert _rel_l2(kw_tri.grad, kw_ref.grad) < 5e-3

    # 2) Regression for CUDA gridDim.y <= 65535: total_tokens > 65535 must launch on gridDim.x
    big_seq = 65537
    qkv_big = torch.randn(1, big_seq, 3 * 1 * 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw_big = torch.ones(16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kw_big = torch.ones(16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos_big = torch.ones(big_seq, 16, device="cuda", dtype=torch.bfloat16)
    sin_big = torch.zeros(big_seq, 16, device="cuda", dtype=torch.bfloat16)
    qb, kb, vb = fused_qkv_norm_rope.try_fused_qkv_norm_rope(qkv_big, qw_big, kw_big, cos_big, sin_big, 1, 16, 1e-5)
    assert qb.shape == (1, big_seq, 1, 16)
    (qb.sum() + kb.sum() + vb.sum()).backward()
    assert torch.isfinite(qkv_big.grad).all() and torch.isfinite(qw_big.grad).all() and torch.isfinite(kw_big.grad).all()
