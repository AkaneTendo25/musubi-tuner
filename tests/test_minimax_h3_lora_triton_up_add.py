"""Unit and CUDA/compile lifecycle tests for H3 Triton fused LoRA up+add (--h3_lora_triton_up_add)."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.hv_train_network import setup_parser_common
from musubi_tuner.minimax_h3 import frozen_nvfp4, lora_triton_up_add
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
from musubi_tuner.minimax_h3_train import setup_parser as minimax_h3_full_finetune_setup_parser
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser
from musubi_tuner.networks.lora import LoRAModule
from musubi_tuner.networks.lora_minimax_h3 import create_arch_network


def _make_pair(
    *,
    in_dim: int = 64,
    out_dim: int = 128,
    rank: int = 16,
    alpha: float | None = None,
    multiplier: float = 1.0,
    bias: bool = False,
    nora: str = "off",
    base_dtype: torch.dtype = torch.bfloat16,
    adapter_dtype: torch.dtype = torch.float32,
    use_frozen_nvfp4: bool = False,
    device: str = "cpu",
    split_dims=None,
):
    alpha = rank if alpha is None else alpha

    def _build(enabled: bool):
        torch.manual_seed(17)
        base = nn.Linear(in_dim, out_dim, bias=bias).to(device=device, dtype=base_dtype)
        if use_frozen_nvfp4:
            payload = frozen_nvfp4.pack_weight(base.weight.detach())
            frozen_nvfp4.prepare_linear(base, payload)
        adapter = LoRAModule(
            "test_lora",
            base,
            multiplier=multiplier,
            lora_dim=rank,
            alpha=alpha,
            split_dims=split_dims,
            nora=nora,
        )
        adapter.lora_down.to(device=device, dtype=adapter_dtype)
        adapter.lora_up.to(device=device, dtype=adapter_dtype)
        if isinstance(adapter.lora_up, nn.ModuleList):
            for up in adapter.lora_up:
                nn.init.normal_(up.weight, std=0.05)
        else:
            nn.init.normal_(adapter.lora_up.weight, std=0.05)
        adapter.lora_triton_up_add = enabled
        adapter.apply_to()
        return base, adapter

    return _build(False), _build(True)


def test_triton_up_add_cli_metadata_and_validation() -> None:
    parser = create_parser()
    default_args = parser.parse_args(["--sdpa"])
    assert default_args.h3_lora_triton_up_add is False
    assert MiniMaxH3NetworkTrainer().extra_metadata(default_args)["ss_h3_lora_triton_up_add"] == "False"

    enabled_args = parser.parse_args(["--sdpa", "--h3_lora_triton_up_add"])
    assert enabled_args.h3_lora_triton_up_add is True
    assert MiniMaxH3NetworkTrainer().extra_metadata(enabled_args)["ss_h3_lora_triton_up_add"] == "True"

    # Full fine-tuning rejects the LoRA-only flag.
    fft_parser = minimax_h3_full_finetune_setup_parser(setup_parser_common())
    fft_args = fft_parser.parse_args(
        [
            "--dit",
            "dummy.safetensors",
            "--dataset_config",
            "dummy.toml",
            "--output_dir",
            "out",
            "--mixed_precision",
            "bf16",
            "--full_bf16",
            "--sdpa",
            "--gradient_checkpointing",
            "--optimizer_type",
            "Adafactor",
            "--max_grad_norm",
            "0",
            "--h3_lora_triton_up_add",
        ]
    )
    with pytest.raises(ValueError, match="h3_lora_triton_up_add"):
        MiniMaxH3Trainer()._validate_full_finetune_args(fft_args)

    # SDS-LoRA rejects the flag.
    with pytest.raises(ValueError, match="h3_lora_triton_up_add"):
        MiniMaxH3NetworkTrainer._validate_sds_training_options(enabled_args)


def test_triton_up_add_cpu_fallback_identity() -> None:
    """On CPU, enabling lora_triton_up_add falls back cleanly with bitwise identity."""
    (ref_base, _), (cand_base, _) = _make_pair(device="cpu", base_dtype=torch.float32, adapter_dtype=torch.float32)
    x = torch.randn(2, 9, 64)
    torch.testing.assert_close(cand_base(x), ref_base(x), rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or lora_triton_up_add.triton is None,
    reason="CUDA + Triton required for LoRA Triton up+add kernel tests",
)
@pytest.mark.parametrize(
    "rank,alpha,multiplier,bias,nora,adapter_dtype,autocast,use_nvfp4",
    [
        (16, 16, 1.0, False, "off", torch.float32, True, True),
        (16, 8, 0.75, True, "off", torch.float32, True, False),
        (8, 8, 1.0, False, "off", torch.bfloat16, False, False),
        (32, 32, 1.0, False, "forward", torch.float32, True, True),
        (64, 32, 0.5, False, "off", torch.float32, True, False),
    ],
)
def test_triton_up_add_cuda_parity_and_dispatch(
    monkeypatch, rank, alpha, multiplier, bias, nora, adapter_dtype, autocast, use_nvfp4
) -> None:
    calls = []
    orig = lora_triton_up_add.triton_lora_up_add

    def _spy(org, lx, up_w, scale):
        calls.append((tuple(org.shape), tuple(lx.shape), scale))
        return orig(org, lx, up_w, scale)

    monkeypatch.setattr(lora_triton_up_add, "triton_lora_up_add", _spy)

    (ref_base, ref_lora), (cand_base, cand_lora) = _make_pair(
        in_dim=64,
        out_dim=192,
        rank=rank,
        alpha=alpha,
        multiplier=multiplier,
        bias=bias,
        nora=nora,
        base_dtype=torch.bfloat16,
        adapter_dtype=adapter_dtype,
        use_frozen_nvfp4=use_nvfp4,
        device="cuda",
    )
    torch.manual_seed(29)
    x = torch.randn(2, 35, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_c = x.detach().clone().requires_grad_(True)
    grad = torch.randn(2, 35, 192, device="cuda", dtype=torch.bfloat16)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        y_ref = ref_base(x)
        y_cand = cand_base(x_c)
    assert len(calls) == 1
    assert y_cand.dtype == y_ref.dtype == torch.bfloat16
    rel_y = (y_cand.float() - y_ref.float()).norm().item() / y_ref.float().norm().clamp_min(1e-12).item()
    assert rel_y < 1e-2

    y_ref.backward(grad)
    y_cand.backward(grad)
    for name, lhs, rhs in (
        ("dx", x_c.grad, x.grad),
        ("dA", cand_lora.lora_down.weight.grad, ref_lora.lora_down.weight.grad),
        ("dB", cand_lora.lora_up.weight.grad, ref_lora.lora_up.weight.grad),
    ):
        assert lhs is not None and rhs is not None, name
        assert lhs.dtype == rhs.dtype, name
        rel = (lhs.float() - rhs.float()).norm().item() / rhs.float().norm().clamp_min(1e-12).item()
        assert rel < 1e-2, f"{name} rel={rel}"


@pytest.mark.skipif(
    not torch.cuda.is_available() or lora_triton_up_add.triton is None,
    reason="CUDA + Triton required",
)
def test_triton_up_add_cuda_edge_cases_hooks_neg_view_and_no_grad_org(monkeypatch) -> None:
    calls = []
    orig = lora_triton_up_add.triton_lora_up_add

    def _spy(org, lx, up_w, scale):
        calls.append(1)
        return orig(org, lx, up_w, scale)

    monkeypatch.setattr(lora_triton_up_add, "triton_lora_up_add", _spy)

    # 1. Hook on lora_up must bypass Triton path so hooks observe standard Linear call.
    (ref_base, _), (cand_base, cand_lora) = _make_pair(device="cuda", adapter_dtype=torch.bfloat16)
    seen = []
    handle = cand_lora.lora_up.register_forward_hook(lambda _m, _inp, out: seen.append(out.shape))
    try:
        x = torch.randn(1, 17, 64, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(cand_base(x), ref_base(x), rtol=0, atol=0)
    finally:
        handle.remove()
    assert seen == [torch.Size((1, 17, 128))]
    assert not calls

    # 2. Negated view operands must preserve exact sign.
    org_neg = torch._neg_view(torch.ones((1, 16, 128), device="cuda", dtype=torch.bfloat16))
    lx = torch.ones((1, 16, 16), device="cuda", dtype=torch.bfloat16) * 0.25
    up_w = torch._neg_view(torch.ones((128, 16), device="cuda", dtype=torch.bfloat16) * 0.5)
    got = orig(org_neg, lx, up_w, 1.0)
    ref = org_neg + torch.matmul(lx, up_w.t())
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    # 3. Non-autocast FP32 adapter on BF16 base must fall back (preserves FP32 addition).
    calls.clear()
    (_, _), (mixed_base, _) = _make_pair(device="cuda", base_dtype=torch.bfloat16, adapter_dtype=torch.float32)
    mixed_base(torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16))
    assert not calls

    # 4. Input without requires_grad (e.g., block 0 frozen base) still computes dA/dB cleanly.
    calls.clear()
    (_, _), (nv_base, nv_lora) = _make_pair(
        device="cuda", base_dtype=torch.bfloat16, adapter_dtype=torch.float32, use_frozen_nvfp4=True
    )
    x_nograd = torch.randn(1, 19, 64, device="cuda", dtype=torch.bfloat16, requires_grad=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = nv_base(x_nograd)
    out.sum().backward()
    assert len(calls) == 1
    assert nv_lora.lora_down.weight.grad is not None
    assert nv_lora.lora_up.weight.grad is not None


@pytest.mark.skipif(
    not torch.cuda.is_available() or lora_triton_up_add.triton is None,
    reason="CUDA + Triton required for compiled mini-H3 LoRA lifecycle test",
)
def test_triton_up_add_cuda_compile_checkpoint_mini_h3_lifecycle() -> None:
    cfg = MiniMaxH3TransformerConfig(
        num_attention_heads=4,
        attention_head_dim=32,
        hidden_size=128,
        num_layers=4,
        num_refiner_layers=1,
        ffn_dim=256,
        in_channels=4,
        audio_in_channels=4,
        patch_size=(1, 1, 1),
        text_dim=32,
        freq_dim=16,
        time_embed_hidden_dim=64,
        time_embed_dim=64,
        rope_freq_dim=4,
    )
    device = torch.device("cuda")

    def _build(enable_triton: bool):
        torch.manual_seed(91)
        model = MiniMaxH3Transformer(cfg, attention_mode="torch").to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        for blk in model.blocks:
            for proj in (blk.attn.qkv_proj, blk.attn.out_proj, blk.mlp.fc1, blk.mlp.fc2):
                frozen_nvfp4.prepare_linear(proj, frozen_nvfp4.pack_weight(proj.weight.detach()))
        net = create_arch_network(1.0, 16, 16.0, None, None, model)
        net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        net.to(device=device, dtype=torch.float32)
        for m in net.modules():
            if hasattr(m, "lora_up"):
                nn.init.normal_(m.lora_up.weight, std=0.02)
            if hasattr(m, "lora_triton_up_add"):
                m.lora_triton_up_add = enable_triton
        model.enable_gradient_checkpointing(False)
        for i in range(len(model.blocks)):
            model.blocks[i] = torch.compile(model.blocks[i], fullgraph=True)
        return model, net

    g = torch.Generator(device="cpu").manual_seed(97)
    v_len, a_len, t_len = 8, 6, 4
    total = v_len + a_len + t_len
    inputs = {
        "video_hidden_states": torch.randn(1, v_len, cfg.in_channels, generator=g).to(device=device, dtype=torch.bfloat16),
        "audio_hidden_states": torch.randn(1, a_len, cfg.audio_in_channels, generator=g).to(device=device, dtype=torch.bfloat16),
        "encoder_hidden_states": torch.randn(1, t_len, cfg.text_dim, generator=g).to(device=device, dtype=torch.bfloat16),
        "timestep": torch.tensor([0.35], device=device, dtype=torch.float32),
        "timestep_indices": torch.zeros(total, device=device, dtype=torch.long),
        "token_tags": torch.tensor([0] * v_len + [2] * a_len + [1] * t_len, device=device, dtype=torch.long),
        "position_ids": torch.arange(total, device=device, dtype=torch.long).unsqueeze(1).repeat(1, 3),
        "video_indices": torch.arange(0, v_len, device=device, dtype=torch.long),
        "audio_indices": torch.arange(v_len, v_len + a_len, device=device, dtype=torch.long),
        "text_indices": torch.arange(v_len + a_len, total, device=device, dtype=torch.long),
    }

    m_ref, net_ref = _build(False)
    m_tri, net_tri = _build(True)

    torch._dynamo.utils.counters.clear()
    frames_after_s1 = 0
    for step in range(3):
        net_ref.zero_grad(set_to_none=True)
        net_tri.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o_ref = m_ref(**inputs)
            l_ref = o_ref.video.float().square().mean() + o_ref.audio.float().square().mean()
            if step == 2:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    o_tri = m_tri(**inputs)
                op_names = {evt.key for evt in prof.key_averages()}
                assert "h3_lora::triton_up_add" in op_names, (
                    f"h3_lora::triton_up_add was never dispatched inside compiled blocks; saw {sorted(op_names)[:20]}"
                )
            else:
                o_tri = m_tri(**inputs)
            l_tri = o_tri.video.float().square().mean() + o_tri.audio.float().square().mean()
        l_ref.backward()
        l_tri.backward()
        assert abs(float(l_ref.item()) - float(l_tri.item())) < 1e-2
        if step == 1:
            frames_after_s1 = int(torch._dynamo.utils.counters["frames"].get("ok", 0))

    post_recompiles = int(torch._dynamo.utils.counters["frames"].get("ok", 0)) - frames_after_s1
    assert post_recompiles == 0, f"unexpected post-warmup recompiles: {post_recompiles}"

    # Verify no_grad eval lifecycle after compiled train.
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        e_ref = m_ref(**inputs)
        e_tri = m_tri(**inputs)
    rel = (e_tri.video.float() - e_ref.video.float()).norm().item() / e_ref.video.float().norm().clamp_min(1e-12).item()
    assert rel < 1e-2

    # Check non-reentrant checkpoint directly on compiled single projection.
    (base_u, _), (base_t, _) = _make_pair(device="cuda", use_frozen_nvfp4=True, adapter_dtype=torch.float32)
    comp_t = torch.compile(base_t, fullgraph=True)
    x = torch.randn(1, 21, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = checkpoint(comp_t, x, use_reentrant=False)
    out.sum().backward()
    assert x.grad is not None


def test_triton_up_add_split_guards_and_fake_tensor() -> None:
    from musubi_tuner.minimax_h3.lora_triton_up_add import (
        _triton_up_add_split_fake,
        can_triton_up_add_split,
    )

    org = torch.empty((2, 16, 128), dtype=torch.bfloat16).transpose(0, 1)
    assert not org.is_contiguous()
    lx_stack = torch.empty((16, 2, 2, 8), dtype=torch.bfloat16)
    up_weights = torch.empty((2, 64, 8), dtype=torch.bfloat16)
    fake_out = _triton_up_add_split_fake(org, lx_stack, up_weights, 1.0)
    assert fake_out.shape == org.shape and fake_out.is_contiguous()

    # CPU tensors and unequal chunk widths must fail the guard cleanly.
    assert not can_triton_up_add_split(
        torch.empty((1, 8, 96), dtype=torch.bfloat16),
        [torch.empty((1, 8, 8), dtype=torch.bfloat16), torch.empty((1, 8, 8), dtype=torch.bfloat16)],
        [torch.empty((64, 8), dtype=torch.bfloat16), torch.empty((32, 8), dtype=torch.bfloat16)],
        autocast_bf16=True,
        scale=1.0,
    )
    assert not can_triton_up_add_split(
        torch.empty((1, 8, 64), dtype=torch.bfloat16),
        [torch.empty((1, 8, 8), dtype=torch.bfloat16)],
        [torch.empty((64, 8), dtype=torch.bfloat16)],
        autocast_bf16=True,
        scale=1.0,
    )

    # Dynamic float scales (SymFloat under Dynamo) must not break fullgraph=True.
    from musubi_tuner.minimax_h3.lora_triton_up_add import _is_finite_scale

    assert _is_finite_scale(1.0) and _is_finite_scale(0.0) and _is_finite_scale(-2.5)
    assert not _is_finite_scale(float("nan"))
    assert not _is_finite_scale(float("inf"))
    assert not _is_finite_scale(float("-inf"))

    def _dyn_scale_fn(x: torch.Tensor, scale: float) -> torch.Tensor:
        return x * float(scale) if _is_finite_scale(scale) else x

    torch._dynamo.reset()
    compiled_scale = torch.compile(_dyn_scale_fn, backend="eager", fullgraph=True)
    x_cpu = torch.ones(4)
    for s in (1.0, 0.5, 0.25):
        torch.testing.assert_close(compiled_scale(x_cpu, s), x_cpu * s)


@pytest.mark.skipif(
    not torch.cuda.is_available() or lora_triton_up_add.triton is None,
    reason="CUDA + Triton required for LoRA Triton split up+add kernel tests",
)
@pytest.mark.parametrize("split_dims", [[192, 192, 192], [256, 256]])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_triton_up_add_split_cuda_parity_and_fullgraph_compile(split_dims: list[int], scale: float) -> None:
    from musubi_tuner.minimax_h3.lora_triton_up_add import can_triton_up_add_split, triton_lora_up_add_split
    from musubi_tuner.networks.lora import LoRAModule

    torch.manual_seed(17)
    device = torch.device("cuda")
    m = 77
    in_dim = 128
    out_dim = sum(split_dims)
    rank = 16

    org_ref = torch.randn(1, m, out_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    org_tri = org_ref.detach().clone().requires_grad_(True)
    lxs_ref = [torch.randn(1, m, rank, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in split_dims]
    lxs_tri = [t.detach().clone().requires_grad_(True) for t in lxs_ref]
    ws_ref = [torch.randn(d, rank, device=device, dtype=torch.float32, requires_grad=True) for d in split_dims]
    ws_tri = [w.detach().clone().requires_grad_(True) for w in ws_ref]

    assert can_triton_up_add_split(org_tri, lxs_tri, ws_tri, autocast_bf16=True, scale=scale)
    ref = (
        org_ref.float()
        + torch.cat([lx.float() @ w.to(torch.bfloat16).float().t() for lx, w in zip(lxs_ref, ws_ref)], dim=-1) * scale
    )
    ref = ref.to(torch.bfloat16)

    def run_fused(o, l0, l1, w0, w1, l2=None, w2=None):
        ls = [l0, l1] if l2 is None else [l0, l1, l2]
        ws = [w0, w1] if w2 is None else [w0, w1, w2]
        return triton_lora_up_add_split(o, ls, ws, scale)

    torch._dynamo.reset()
    compiled = torch.compile(run_fused, fullgraph=True)
    if len(split_dims) == 2:
        got = compiled(org_tri, lxs_tri[0], lxs_tri[1], ws_tri[0], ws_tri[1])
    else:
        got = compiled(org_tri, lxs_tri[0], lxs_tri[1], ws_tri[0], ws_tri[1], lxs_tri[2], ws_tri[2])

    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
    grad_out = torch.randn_like(ref)
    ref.backward(grad_out)
    got.backward(grad_out)
    torch.testing.assert_close(org_tri.grad, org_ref.grad, atol=1e-3, rtol=1e-3)
    for lr, lt, wr, wt in zip(lxs_ref, lxs_tri, ws_ref, ws_tri):
        torch.testing.assert_close(lt.grad, lr.grad, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(wt.grad, wr.grad, atol=3e-2, rtol=3e-2)

    # Verify LoRAModule with split_dims dispatches h3_lora::triton_up_add_split under autocast + compile.
    base_lin = torch.nn.Linear(in_dim, out_dim, bias=False, device=device, dtype=torch.bfloat16)
    base_lin.weight.requires_grad_(False)
    mod = LoRAModule("lora_split_test", base_lin, multiplier=1.0, lora_dim=rank, alpha=rank * scale, split_dims=split_dims)
    mod.to(device=device, dtype=torch.float32)
    mod.lora_triton_up_add = True
    for up in mod.lora_up:
        torch.nn.init.normal_(up.weight, std=0.05)
    mod.apply_to()
    x = torch.randn(1, m, in_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    torch._dynamo.reset()
    comp_lin = torch.compile(base_lin, fullgraph=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _ = comp_lin(x)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            out_m = comp_lin(x)
    op_names = {evt.key for evt in prof.key_averages()}
    assert "h3_lora::triton_up_add_split" in op_names, f"expected triton_up_add_split dispatch, saw {sorted(op_names)[:20]}"
    out_m.sum().backward()
    assert x.grad is not None
