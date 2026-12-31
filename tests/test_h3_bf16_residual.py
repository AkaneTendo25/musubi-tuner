"""Unit and autograd tests for the opt-in MiniMax H3 BF16 residual stream mode."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from musubi_tuner.minimax_h3.model import (
    MiniMaxH3Transformer,
    MiniMaxH3TransformerBlock,
    MiniMaxH3TransformerConfig,
    _bf16_rms_norm,
)
from musubi_tuner.minimax_h3.parsers import create_fft_parser, create_network_parser


def _tiny_config(*, num_layers: int = 3) -> MiniMaxH3TransformerConfig:
    return MiniMaxH3TransformerConfig(
        hidden_size=64,
        num_attention_heads=2,
        attention_head_dim=32,
        ffn_dim=128,
        time_embed_dim=32,
        num_layers=num_layers,
        num_refiner_layers=1,
        rope_freq_dim=4,
        in_channels=4,
        patch_size=(1, 2, 2),
        audio_in_channels=4,
        text_dim=32,
    )


def _tiny_inputs(
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 1,
    num_text: int = 4,
    num_video: int = 6,
    num_audio: int = 4,
    pad_last_text: bool = False,
) -> dict[str, torch.Tensor]:
    seq_len = num_text + num_video + num_audio
    video = torch.randn(batch_size, num_video, 4 * 4, device=device, dtype=dtype)
    audio = torch.randn(batch_size, num_audio, 4, device=device, dtype=dtype)
    text = torch.randn(batch_size, num_text, 32, device=device, dtype=dtype)
    timestep = torch.full((batch_size,), 0.5, device=device, dtype=torch.float32)
    timestep_indices = torch.zeros(seq_len, device=device, dtype=torch.int64)
    text_tags = torch.full((num_text,), 0, device=device, dtype=torch.int64)
    if pad_last_text:
        text_tags[-1] = -1
    token_tags = torch.cat(
        [
            text_tags,
            torch.full((num_video,), 1, device=device, dtype=torch.int64),
            torch.full((num_audio,), 2, device=device, dtype=torch.int64),
        ]
    )
    position_ids = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(-1).expand(seq_len, 3).contiguous()
    text_indices = torch.arange(0, num_text, device=device, dtype=torch.int64)
    video_indices = torch.arange(num_text, num_text + num_video, device=device, dtype=torch.int64)
    audio_indices = torch.arange(num_text + num_video, seq_len, device=device, dtype=torch.int64)
    return {
        "video_hidden_states": video,
        "audio_hidden_states": audio,
        "encoder_hidden_states": text,
        "timestep": timestep,
        "timestep_indices": timestep_indices,
        "token_tags": token_tags,
        "position_ids": position_ids,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
    }


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


def _patch_cuda_style_rmsnorm_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Emulate CUDA BF16 autocast promoting nn.RMSNorm outputs to FP32 when autocast is active."""
    orig_rms_norm = F.rms_norm

    def cuda_like_rms_norm(input, normalized_shape, weight=None, eps=None):
        if input.device.type == "cpu" and input.dtype == torch.bfloat16 and torch.is_autocast_enabled("cpu"):
            w = weight.float() if weight is not None else None
            return orig_rms_norm(input.float(), normalized_shape, w, eps)
        return orig_rms_norm(input, normalized_shape, weight, eps)

    monkeypatch.setattr(F, "rms_norm", cuda_like_rms_norm)


@pytest.mark.parametrize("factory", [create_network_parser, create_fft_parser])
def test_h3_bf16_residual_parser_default_and_opt_in(factory):
    parser = factory()
    base = ["--sdpa", "--output_dir", ".", "--output_name", "run"]
    assert parser.parse_args(base).h3_bf16_residual is False
    assert parser.parse_args(base + ["--h3_bf16_residual"]).h3_bf16_residual is True


def test_h3_bf16_residual_disables_autocast_on_norms_and_keeps_rope_fp32_on_cpu(monkeypatch):
    _patch_cuda_style_rmsnorm_autocast(monkeypatch)
    torch.manual_seed(0)
    cfg = _tiny_config(num_layers=4)
    ref_model = MiniMaxH3Transformer(cfg).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for blk in ref_model.blocks:
            blk.adaln_proj.linear.weight.mul_(0.1)
            blk.adaln_proj.linear.bias.zero_()
    bf16_model = copy.deepcopy(ref_model)
    assert bf16_model.bf16_residual is False
    assert bf16_model.token_refiner.bf16_residual is False
    assert not any(blk.bf16_residual for blk in bf16_model.blocks)

    bf16_model.enable_bf16_residual()
    assert bf16_model.bf16_residual is True
    assert bf16_model.token_refiner.bf16_residual is True
    assert all(blk.bf16_residual for blk in bf16_model.blocks)

    for m in (ref_model, bf16_model):
        m.enable_gradient_checkpointing()
        m.enable_fused_elementwise()

    inputs = _tiny_inputs()

    def run(model: MiniMaxH3Transformer):
        block_input_dtypes: list[torch.dtype] = []
        block_output_dtypes: list[torch.dtype] = []
        rope_dtypes: list[tuple[torch.dtype, torch.dtype]] = []
        norm_output_dtypes: list[torch.dtype] = []
        norm_autocast_states: list[bool] = []
        refiner_final_autocast: list[bool] = []
        final_layer_autocast: list[bool] = []

        def on_block(_m, inp, out):
            block_input_dtypes.append(inp[0].dtype)
            block_output_dtypes.append(out.dtype)
            rope_dtypes.append((inp[3][0].dtype, inp[3][1].dtype))

        def on_block_norm(_m, _inp, out):
            norm_output_dtypes.append(out.dtype)
            norm_autocast_states.append(torch.is_autocast_enabled("cpu"))

        def on_refiner_final(_m, _inp, _out):
            refiner_final_autocast.append(torch.is_autocast_enabled("cpu"))

        def on_final_layer_norm(_m, _inp, _out):
            final_layer_autocast.append(torch.is_autocast_enabled("cpu"))

        handles = [
            model.token_refiner.final_norm.register_forward_hook(on_refiner_final),
            model.final_layer.norm.register_forward_hook(on_final_layer_norm),
        ]
        for blk in model.blocks:
            handles.append(blk.register_forward_hook(on_block))
            handles.append(blk.norm1.register_forward_hook(on_block_norm))
            handles.append(blk.norm2.register_forward_hook(on_block_norm))
        try:
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out = model(**inputs)
            loss = out.video.float().square().mean() + out.audio.float().square().mean()
            loss.backward()
        finally:
            for handle in handles:
                handle.remove()
        return (
            out,
            block_input_dtypes,
            block_output_dtypes,
            rope_dtypes,
            norm_output_dtypes,
            norm_autocast_states,
            refiner_final_autocast,
            final_layer_autocast,
        )

    ref_out, ref_in, ref_out_dt, ref_rope, ref_norm, ref_ac, ref_refiner_ac, ref_final_ac = run(ref_model)
    bf16_out, bf16_in, bf16_out_dt, bf16_rope, bf16_norm, bf16_ac, bf16_refiner_ac, bf16_final_ac = run(bf16_model)

    assert all(dt == torch.float32 for dt in ref_in)
    assert all(dt == torch.float32 for dt in ref_out_dt)
    assert all(dt == torch.float32 for dt in ref_norm)
    assert all(ref_ac) and ref_refiner_ac == [True] and ref_final_ac == [True]
    assert all(pair == (torch.float32, torch.float32) for pair in ref_rope)

    assert all(dt == torch.bfloat16 for dt in bf16_in)
    assert all(dt == torch.bfloat16 for dt in bf16_out_dt)
    assert all(dt == torch.bfloat16 for dt in bf16_norm)
    assert not any(bf16_ac)
    assert bf16_refiner_ac == [False]
    assert bf16_final_ac == [True]
    assert all(pair == (torch.float32, torch.float32) for pair in bf16_rope)

    assert _cosine_similarity(ref_out.video, bf16_out.video) > 0.99
    assert _cosine_similarity(ref_out.audio, bf16_out.audio) > 0.99

    ref_params = dict(ref_model.named_parameters())
    for name, param in bf16_model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        ref_grad = ref_params[name].grad
        assert ref_grad is not None
        if ref_grad.float().norm().item() > 1e-4:
            assert _cosine_similarity(ref_grad, param.grad) > 0.97, f"Gradient divergence on {name}"


def test_h3_bf16_residual_padded_text_and_packed_forward_fused(monkeypatch):
    _patch_cuda_style_rmsnorm_autocast(monkeypatch)
    torch.manual_seed(1)
    model = MiniMaxH3Transformer(_tiny_config(num_layers=2)).to(dtype=torch.bfloat16)
    model.enable_bf16_residual()

    padded_inputs = _tiny_inputs(pad_last_text=True)
    seen_dtypes: list[torch.dtype] = []

    def on_block(_m, inp, _out):
        seen_dtypes.append(inp[0].dtype)

    handle = model.blocks[0].register_forward_hook(on_block)
    try:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = model(**padded_inputs)
            arm_a = _tiny_inputs(num_video=4, num_audio=2)
            arm_b = _tiny_inputs(num_video=4, num_audio=2)
            fused_outs = model.forward_fused([(arm_a, None), (arm_b, None)], pack_tokens=32)
        loss = (
            out.video.float().square().mean()
            + out.audio.float().square().mean()
            + sum(item.video.float().square().mean() + item.audio.float().square().mean() for item in fused_outs)
        )
        loss.backward()
    finally:
        handle.remove()

    assert seen_dtypes == [torch.bfloat16, torch.bfloat16]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_h3_bf16_residual_non_bf16_weights_and_fp32_inputs_are_safe_noops():
    torch.manual_seed(2)
    # FP32 master weights under BF16 autocast must not crash with a dtype mismatch.
    fp32_weights_model = MiniMaxH3Transformer(_tiny_config(num_layers=2)).to(dtype=torch.float32)
    fp32_weights_model.enable_bf16_residual()
    inputs_bf16 = _tiny_inputs(dtype=torch.bfloat16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = fp32_weights_model(**inputs_bf16)
    (out.video.float().square().mean() + out.audio.float().square().mean()).backward()
    assert torch.isfinite(out.video).all() and torch.isfinite(out.audio).all()

    # Pure FP32 without autocast must match the disabled path bit-for-bit.
    ref_fp32 = MiniMaxH3Transformer(_tiny_config(num_layers=2)).to(dtype=torch.float32)
    cand_fp32 = copy.deepcopy(ref_fp32)
    cand_fp32.enable_bf16_residual()
    inputs_fp32 = _tiny_inputs(dtype=torch.float32)
    with torch.no_grad():
        r_out = ref_fp32(**inputs_fp32)
        c_out = cand_fp32(**inputs_fp32)
    assert torch.equal(r_out.video, c_out.video)
    assert torch.equal(r_out.audio, c_out.audio)

    # Weightless RMSNorm (elementwise_affine=False) must also preserve BF16 under autocast.
    norm_no_weight = nn.RMSNorm(16, elementwise_affine=False)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y = _bf16_rms_norm(norm_no_weight, x)
    assert y.dtype == torch.bfloat16


def test_h3_bf16_residual_invalidates_frozen_refiner_cache(monkeypatch):
    _patch_cuda_style_rmsnorm_autocast(monkeypatch)
    torch.manual_seed(3)
    model = MiniMaxH3Transformer(_tiny_config(num_layers=1)).to(dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    inputs = _tiny_inputs()

    seen: list[torch.dtype] = []

    def on_block(_m, inp, _out):
        seen.append(inp[0].dtype)

    handle = model.blocks[0].register_forward_hook(on_block)
    try:
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            model(**inputs)
            assert model._refiner_cache is not None
            model.enable_bf16_residual()
            assert model._refiner_cache is None
            model(**inputs)
            # Toggling the refiner flag manually without clearing cache must still miss the cache key.
            model.token_refiner.bf16_residual = False
            model(**inputs)
    finally:
        handle.remove()

    assert seen == [torch.float32, torch.bfloat16, torch.float32]


def test_h3_bf16_residual_block_fullgraph_compile_and_checkpoint_cpu():
    torch.manual_seed(4)
    cfg = _tiny_config(num_layers=1)
    block = MiniMaxH3TransformerBlock(cfg).to(dtype=torch.bfloat16)
    block.bf16_residual = True
    compiled = torch.compile(block, backend="aot_eager", fullgraph=True)

    x = torch.randn(1, 8, cfg.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    temb = torch.randn(1, cfg.time_embed_dim, dtype=torch.bfloat16, requires_grad=True)
    adaln_idx = torch.arange(8, dtype=torch.int64) % 3
    cos = torch.randn(8, 24, dtype=torch.float32)
    sin = torch.randn(8, 24, dtype=torch.float32)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = torch.utils.checkpoint.checkpoint(
            lambda h: compiled(h, temb, adaln_idx, (cos, sin), None),
            x,
            use_reentrant=False,
        )
    assert out.dtype == torch.bfloat16
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.dtype == torch.bfloat16 and torch.isfinite(x.grad).all()
    assert temb.grad is not None and torch.isfinite(temb.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_h3_bf16_residual_block_fullgraph_inductor_cuda():
    torch.manual_seed(5)
    cfg = _tiny_config(num_layers=1)
    block = MiniMaxH3TransformerBlock(cfg).to(device="cuda", dtype=torch.bfloat16)
    block.attn.fused_qk_norm_rope = True
    block.bf16_residual = True
    compiled = torch.compile(block, fullgraph=True)

    x = torch.randn(1, 16, cfg.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    temb = torch.randn(1, cfg.time_embed_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    adaln_idx = torch.arange(16, device="cuda", dtype=torch.int64) % 3
    cos = torch.randn(16, 24, device="cuda", dtype=torch.float32)
    sin = torch.randn(16, 24, device="cuda", dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = torch.utils.checkpoint.checkpoint(
            lambda h: compiled(h, temb, adaln_idx, (cos, sin), None),
            x,
            use_reentrant=False,
        )
    assert out.dtype == torch.bfloat16
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.dtype == torch.bfloat16 and torch.isfinite(x.grad).all()
