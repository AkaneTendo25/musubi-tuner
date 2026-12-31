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


def test_lora_lx_cache_checkpoint_recompute_cpu_parity_and_lifecycle() -> None:
    """LoraLxCache skips down-projection GEMM on checkpoint recompute with bit-exact parity."""
    from musubi_tuner.minimax_h3.lora_triton_up_add import LoraLxCache, lora_lx_cache_context

    for split_dims, nora in ((None, "off"), (None, "forward"), ([64, 64], "off")):
        (ref_base, ref_lora), (cand_base, cand_lora) = _make_pair(
            in_dim=64,
            out_dim=128,
            rank=16,
            nora=nora,
            base_dtype=torch.float32,
            adapter_dtype=torch.float32,
            device="cpu",
            split_dims=split_dims,
        )
        torch.manual_seed(77)
        x_ref = torch.randn(2, 11, 64, requires_grad=True)
        x_cand = x_ref.detach().clone().requires_grad_(True)
        grad = torch.randn(2, 11, 128)

        y_ref = checkpoint(ref_base, x_ref, use_reentrant=False)
        y_ref.backward(grad)

        lx_cache = LoraLxCache()

        def _run_cached(inp):
            with lora_lx_cache_context(lx_cache):
                return cand_base(inp)

        y_cand = checkpoint(_run_cached, x_cand, use_reentrant=False)
        expected_entries = 1 if split_dims is None else len(split_dims)
        assert lx_cache.recorded is True
        assert len(lx_cache.entries) == expected_entries
        assert lx_cache.recompute_hits == 0

        y_cand.backward(grad)
        assert lx_cache.recompute_hits == expected_entries
        assert lx_cache._cursor == expected_entries
        assert lx_cache._invalidated is False

        torch.testing.assert_close(y_cand, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(x_cand.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
        if split_dims is None:
            torch.testing.assert_close(cand_lora.lora_down.weight.grad, ref_lora.lora_down.weight.grad, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(cand_lora.lora_up.weight.grad, ref_lora.lora_up.weight.grad, rtol=1e-5, atol=1e-5)
        else:
            for d_c, d_r, u_c, u_r in zip(cand_lora.lora_down, ref_lora.lora_down, cand_lora.lora_up, ref_lora.lora_up):
                torch.testing.assert_close(d_c.weight.grad, d_r.weight.grad, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(u_c.weight.grad, u_r.weight.grad, rtol=1e-5, atol=1e-5)


def test_lora_lx_cache_edge_cases_hooks_exception_and_empty_fallback(monkeypatch) -> None:
    """Hooks/module_dropout bypass cached_down, exceptions keep recorded=False, empty queue falls back."""
    from musubi_tuner.minimax_h3.lora_triton_up_add import LoraLxCache, lora_lx_cache_context

    # 1. Exception inside forward leaves recorded=False and resets ContextVar cleanly.
    lx_cache = LoraLxCache()
    with pytest.raises(RuntimeError, match="boom"):
        with lora_lx_cache_context(lx_cache):
            raise RuntimeError("boom")
    assert lx_cache.recorded is False
    assert lora_triton_up_add._active_lora_lx_cache.get() is None

    # 2. Forward hook on lora_down must bypass cached_down so hook still observes the Linear call.
    (ref_base, _), (cand_base, cand_lora) = _make_pair(device="cpu", base_dtype=torch.float32, adapter_dtype=torch.float32)
    seen = []
    handle = cand_lora.lora_down.register_forward_hook(lambda _m, _inp, out: seen.append(out.shape))
    try:
        lx_cache2 = LoraLxCache()
        x = torch.randn(1, 5, 64)
        with lora_lx_cache_context(lx_cache2):
            y = cand_base(x)
        torch.testing.assert_close(y, ref_base(x), rtol=0, atol=0)
        assert seen == [(1, 5, 16)]
        assert len(lx_cache2.entries) == 0
    finally:
        handle.remove()

    # 3. Repeated backward (retain_graph=True) replays cleanly via per-replay cursor reset.
    (ref_base3, _), (cand_base3, _) = _make_pair(device="cpu", base_dtype=torch.float32, adapter_dtype=torch.float32)
    x_c = torch.randn(1, 7, 64, requires_grad=True)
    x_r = x_c.detach().clone().requires_grad_(True)
    lx_cache3 = LoraLxCache()

    def _run3(inp):
        with lora_lx_cache_context(lx_cache3):
            return cand_base3(inp)

    y_c = checkpoint(_run3, x_c, use_reentrant=False)
    y_r = checkpoint(ref_base3, x_r, use_reentrant=False)
    y_c.sum().backward(retain_graph=True)
    y_r.sum().backward(retain_graph=True)
    assert lx_cache3.recompute_hits == 1
    assert lx_cache3._invalidated is False
    # Second backward resets cursor to 0 and replays the same entry cleanly.
    y_c.sum().backward()
    y_r.sum().backward()
    assert lx_cache3.recompute_hits == 2
    assert lx_cache3._invalidated is False
    torch.testing.assert_close(x_c.grad, x_r.grad, rtol=1e-5, atol=1e-5)

    # 4. Silent misassociation guard: two projections with identical metadata replayed out of order
    # must fail closed (invalidate cache and recompute both cleanly) without consuming each other's Lx.
    torch.manual_seed(101)
    lin_a = nn.Linear(64, 128, bias=False)
    lin_b = nn.Linear(64, 128, bias=False)
    mod_a = LoRAModule("lora_unet_blocks_0_proj_a", lin_a, multiplier=1.0, lora_dim=16, alpha=16.0)
    mod_b = LoRAModule("lora_unet_blocks_0_proj_b", lin_b, multiplier=1.0, lora_dim=16, alpha=16.0)
    for mod in (mod_a, mod_b):
        nn.init.normal_(mod.lora_up.weight, std=0.05)
        mod.lora_triton_up_add = True
        mod.apply_to()

    x_in = torch.randn(1, 5, 64)
    lx_a_ref = torch.mm(x_in.reshape(-1, 64), mod_a.lora_down.weight.t()).view(1, 5, 16)
    lx_b_ref = torch.mm(x_in.reshape(-1, 64), mod_b.lora_down.weight.t()).view(1, 5, 16)
    assert not torch.allclose(lx_a_ref, lx_b_ref)

    mis_cache = LoraLxCache()
    with torch.no_grad():
        with lora_lx_cache_context(mis_cache):
            _ = mod_a._down_forward(mod_a.lora_down, x_in)
            _ = mod_b._down_forward(mod_b.lora_down, x_in)
    assert mis_cache.recorded is True and len(mis_cache.entries) == 2

    # Replay in swapped order [B, A]: must invalidate on first mismatch and recompute exact activations.
    with lora_lx_cache_context(mis_cache):
        got_b = mod_b._down_forward(mod_b.lora_down, x_in)
        got_a = mod_a._down_forward(mod_a.lora_down, x_in)
    assert mis_cache._invalidated is True
    assert mis_cache.invalidations == 1
    assert mis_cache.recompute_hits == 0
    assert len(mis_cache.entries) == 0
    torch.testing.assert_close(got_b, lx_b_ref, rtol=0, atol=0)
    torch.testing.assert_close(got_a, lx_a_ref, rtol=0, atol=0)

    # 5. Partial replay abort followed by full replay resets cursor to 0 (no stale suffix consumed).
    part_cache = LoraLxCache()
    with torch.no_grad():
        with lora_lx_cache_context(part_cache):
            _ = mod_a._down_forward(mod_a.lora_down, x_in)
            _ = mod_b._down_forward(mod_b.lora_down, x_in)
    with pytest.raises(RuntimeError, match="abort_mid_replay"):
        with lora_lx_cache_context(part_cache):
            got_a1 = mod_a._down_forward(mod_a.lora_down, x_in)
            torch.testing.assert_close(got_a1, lx_a_ref, rtol=0, atol=0)
            raise RuntimeError("abort_mid_replay")
    assert part_cache.recompute_hits == 1 and part_cache._invalidated is False
    with lora_lx_cache_context(part_cache):
        got_a2 = mod_a._down_forward(mod_a.lora_down, x_in)
        got_b2 = mod_b._down_forward(mod_b.lora_down, x_in)
    assert part_cache.recompute_hits == 3 and part_cache._invalidated is False
    torch.testing.assert_close(got_a2, lx_a_ref, rtol=0, atol=0)
    torch.testing.assert_close(got_b2, lx_b_ref, rtol=0, atol=0)

    # 6. Block-relative cache keys share FX graph strings across blocks while staying distinct within a block.
    lin_blk45 = nn.Linear(64, 128, bias=False)
    mod_a_blk45 = LoRAModule("lora_unet_blocks_45_proj_a", lin_blk45, multiplier=1.0, lora_dim=16, alpha=16.0)
    assert mod_a.lora_down._h3_lx_cache_key == mod_a_blk45.lora_down._h3_lx_cache_key
    assert mod_a.lora_down._h3_lx_cache_key != mod_b.lora_down._h3_lx_cache_key

    # 7. FP32 input under BF16 autocast (e.g. RMSNorm+modulate -> qkv_proj/fc1) hits LoraLxCache cleanly.
    (ref_fp32, ref_lora_fp32), (cand_fp32, cand_lora_fp32) = _make_pair(
        device="cpu", base_dtype=torch.bfloat16, adapter_dtype=torch.float32
    )
    x_fp32_c = torch.randn(1, 7, 64, dtype=torch.float32, requires_grad=True)
    x_fp32_r = x_fp32_c.detach().clone().requires_grad_(True)
    fp32_cache = LoraLxCache()

    def _run_fp32(inp):
        with lora_lx_cache_context(fp32_cache):
            return cand_fp32(inp)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        y_fp32_c = checkpoint(_run_fp32, x_fp32_c, use_reentrant=False)
        y_fp32_r = checkpoint(ref_fp32, x_fp32_r, use_reentrant=False)
    y_fp32_c.float().sum().backward()
    y_fp32_r.float().sum().backward()
    assert fp32_cache.recompute_hits == 1 and not fp32_cache._invalidated
    torch.testing.assert_close(y_fp32_c, y_fp32_r, rtol=0, atol=0)
    torch.testing.assert_close(x_fp32_c.grad, x_fp32_r.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(cand_lora_fp32.lora_down.weight.grad, ref_lora_fp32.lora_down.weight.grad, rtol=1e-2, atol=1e-2)


def test_frozen_nvfp4_custom_op_zero_graph_breaks_with_linear_cache() -> None:
    """h3_frozen::linear_fwd + linear_bwd_dx compile with fullgraph=True even when linear_cache_tag is set."""
    from musubi_tuner.minimax_h3.linear_cache import (
        LINEAR_CACHE_TAGS,
        LinearOutputOffloader,
        linear_cache_context,
        wrap_cached_linear,
    )

    torch.manual_seed(53)
    base = nn.Linear(64, 128, bias=True, dtype=torch.bfloat16)
    payload = frozen_nvfp4.pack_weight(base.weight.detach())
    frozen_nvfp4.prepare_linear(base, payload)
    wrap_cached_linear(base, "fc1")
    assert base._h3_linear_cache_tag == "fc1"

    x = torch.randn(2, 9, 64, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    # Eager reference without linear cache.
    y_ref = base(x_ref)
    y_ref.float().sum().backward()

    # Check dynamo graph break count == 0 via torch._dynamo.explain.
    torch._dynamo.reset()
    explained = torch._dynamo.explain(base)(x.detach().clone())
    assert explained.graph_break_count == 0, f"unexpected graph breaks: {explained.break_reasons}"

    # Verify compiled (AOTAutograd fullgraph) linear_cache record + replay works bit-exact on CPU.
    torch._dynamo.reset()
    compiled_base = torch.compile(base, backend="aot_eager", fullgraph=True)
    offloader = LinearOutputOffloader(dtype_mode="bf16", max_ram_gib=0.5)
    offloader.begin_forward()
    block_cache = offloader.make_block_cache(0, frozenset(LINEAR_CACHE_TAGS["ffn_out"]))

    def _run_block(inp):
        with linear_cache_context(block_cache):
            return compiled_base(inp)

    y_cached = checkpoint(_run_block, x, use_reentrant=False)
    assert block_cache._recorded is True
    assert offloader.recompute_hits == 0
    y_cached.float().sum().backward()
    assert offloader.recompute_hits == 1
    torch.testing.assert_close(y_cached, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)

    # Verify compiled (AOTAutograd fullgraph) streamed-payload snapshot survives ring-slot overwrite
    # between forward and backward (guards against min-cut rematerialization/elision of payload.clone).
    lin_str = nn.Linear(64, 128, bias=True, dtype=torch.bfloat16)
    lin_str.bias.data.copy_(base.bias.data)
    frozen_nvfp4.prepare_linear(lin_str, payload.clone())
    lin_str._musubi_h2d_streamed_weight = True
    payload_other = frozen_nvfp4.pack_weight(torch.randn(128, 64, dtype=torch.bfloat16))
    x_str = x_ref.detach().clone().requires_grad_(True)
    torch._dynamo.reset()
    comp_str = torch.compile(lin_str, backend="aot_eager", fullgraph=True)
    y_str = comp_str(x_str)
    lin_str.weight.data.copy_(payload_other)
    y_str.float().sum().backward()
    torch.testing.assert_close(y_str, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_str.grad, x_ref.grad, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or lora_triton_up_add.triton is None,
    reason="CUDA + Triton required for compiled frozen_nvfp4 Inductor streamed/cache regression",
)
def test_frozen_nvfp4_custom_op_cuda_inductor_streamed_overwrite_and_linear_cache() -> None:
    """Under CUDA Inductor fullgraph=True, streamed snapshot survives overwrite and linear_cache hits."""
    from musubi_tuner.minimax_h3.linear_cache import (
        LINEAR_CACHE_TAGS,
        LinearOutputOffloader,
        linear_cache_context,
        wrap_cached_linear,
    )

    torch.manual_seed(57)
    device = torch.device("cuda")
    lin_ref = nn.Linear(64, 128, bias=True, device=device, dtype=torch.bfloat16)
    p1 = frozen_nvfp4.pack_weight(lin_ref.weight.detach())
    p2 = frozen_nvfp4.pack_weight(torch.randn(128, 64, device=device, dtype=torch.bfloat16))
    frozen_nvfp4.prepare_linear(lin_ref, p1.clone())

    x_ref = torch.randn(2, 13, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    y_ref = lin_ref(x_ref)
    y_ref.float().sum().backward()

    # 1. Compiled streamed overwrite regression (full Inductor).
    lin_str = nn.Linear(64, 128, bias=True, device=device, dtype=torch.bfloat16)
    lin_str.bias.data.copy_(lin_ref.bias.data)
    frozen_nvfp4.prepare_linear(lin_str, p1.clone())
    lin_str._musubi_h2d_streamed_weight = True
    x_str = x_ref.detach().clone().requires_grad_(True)
    torch._dynamo.reset()
    comp_str = torch.compile(lin_str, fullgraph=True)
    y_str = comp_str(x_str)
    lin_str.weight.data.copy_(p2)
    y_str.float().sum().backward()
    torch.testing.assert_close(y_str, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_str.grad, x_ref.grad, rtol=0, atol=0)

    # 2. Compiled checkpoint + linear_cache record/replay (full Inductor).
    lin_lc = nn.Linear(64, 128, bias=True, device=device, dtype=torch.bfloat16)
    lin_lc.bias.data.copy_(lin_ref.bias.data)
    frozen_nvfp4.prepare_linear(lin_lc, p1.clone())
    wrap_cached_linear(lin_lc, "fc1")
    x_lc = x_ref.detach().clone().requires_grad_(True)
    torch._dynamo.reset()
    comp_lc = torch.compile(lin_lc, fullgraph=True)
    offloader = LinearOutputOffloader(dtype_mode="bf16", max_ram_gib=0.5)
    offloader.begin_forward()
    block_cache = offloader.make_block_cache(0, frozenset(LINEAR_CACHE_TAGS["ffn_out"]))

    def _run_lc(inp):
        with linear_cache_context(block_cache):
            return comp_lc(inp)

    y_lc = checkpoint(_run_lc, x_lc, use_reentrant=False)
    assert block_cache._recorded is True and offloader.recompute_hits == 0
    y_lc.float().sum().backward()
    assert offloader.recompute_hits == 1
    torch.testing.assert_close(y_lc, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_lc.grad, x_ref.grad, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or lora_triton_up_add.triton is None,
    reason="CUDA + Triton required for fused dLx+dB backward tests",
)
@pytest.mark.parametrize("shape", [(197, 384), (1537, 397)])
@pytest.mark.parametrize("rank", [1, 7, 16, 24, 32, 48, 64, 96, 128, 256])
@pytest.mark.parametrize("strided_g", [False, True])
def test_triton_up_bwd_dlx_db_cuda_parity_and_determinism(shape: tuple[int, int], rank: int, strided_g: bool) -> None:
    """Fused Triton dLx+dB matches cuBLAS BF16 GEMM (bounded ULP) across odd N-tails, cyclic M-tiles, and ranks 1..256."""
    m, n = shape
    torch.manual_seed(300 + rank + n)
    device = torch.device("cuda")
    if strided_g:
        g_full = torch.randn(m, n * 3, device=device, dtype=torch.bfloat16)
        g2 = g_full[:, n : 2 * n]
        assert not g2.is_contiguous() and g2.stride(1) == 1
    else:
        g2 = torch.randn(m, n, device=device, dtype=torch.bfloat16)
    lx2 = torch.randn(m, rank, device=device, dtype=torch.bfloat16)
    b2 = torch.randn(n, rank, device=device, dtype=torch.bfloat16)

    dlx_got, db_got = lora_triton_up_add._triton_up_bwd_dlx_db_op(g2, lx2, b2)
    assert dlx_got.dtype == torch.bfloat16 and dlx_got.shape == (m, rank)
    assert db_got.dtype == torch.bfloat16 and db_got.shape == (n, rank)

    # Compare directly against cuBLAS with strict FP32 accumulation (allow_bf16_reduced_precision_reduction=False)
    # and the exact FP32-rounded-to-BF16 oracle. PyTorch's default reduced-precision BF16 split-K reduction in cuBLAS
    # can introduce multi-ULP rounding noise on odd shapes while our Triton kernel reduces in FP32.
    prev_red = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        dlx_cublas = torch.mm(g2, b2)
        db_cublas = torch.mm(g2.t(), lx2)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_red
    dlx_fp32 = g2.float() @ b2.float()
    db_fp32 = g2.float().t() @ lx2.float()
    dlx_fp32_bf16 = dlx_fp32.to(torch.bfloat16)
    db_fp32_bf16 = db_fp32.to(torch.bfloat16)
    eps_f32 = torch.finfo(torch.float32).eps

    def _bf16_ulp(t: torch.Tensor) -> torch.Tensor:
        tb = t.to(torch.bfloat16).abs()
        nxt = torch.nextafter(tb, torch.full_like(tb, float("inf")))
        return (nxt.float() - tb.float()).abs()

    dlx_cond = g2.float().abs() @ b2.float().abs()
    db_cond = g2.float().t().abs() @ lx2.float().abs()
    dlx_err = (dlx_got.float() - dlx_cublas.float()).abs()
    db_err = (db_got.float() - db_cublas.float()).abs()
    assert torch.all(dlx_err <= _bf16_ulp(dlx_cublas) + 64.0 * eps_f32 * dlx_cond).item(), (
        f"shape={shape} rank={rank} strided={strided_g} max_dlx_err={dlx_err.max().item()}"
    )
    assert torch.all(db_err <= _bf16_ulp(db_cublas) + 64.0 * eps_f32 * db_cond).item(), (
        f"shape={shape} rank={rank} strided={strided_g} max_db_err={db_err.max().item()}"
    )
    assert torch.all((dlx_got.float() - dlx_fp32_bf16.float()).abs() <= _bf16_ulp(dlx_fp32_bf16) + 64.0 * eps_f32 * dlx_cond).item()
    assert torch.all((db_got.float() - db_fp32_bf16.float()).abs() <= _bf16_ulp(db_fp32_bf16) + 64.0 * eps_f32 * db_cond).item()
    rel_dlx = (dlx_got.float() - dlx_fp32).norm().item() / dlx_fp32.norm().clamp_min(1e-12).item()
    rel_db = (db_got.float() - db_fp32).norm().item() / db_fp32.norm().clamp_min(1e-12).item()
    assert rel_dlx < 1e-2, f"shape={shape} rank={rank} strided={strided_g} rel_dlx={rel_dlx}"
    assert rel_db < 1e-2, f"shape={shape} rank={rank} strided={strided_g} rel_db={rel_db}"

    # Deterministic mode and high ranks (> MAX_FUSED_BWD_LORA_RANK) must cleanly bypass the atomic Triton kernel.
    if shape == (197, 384) and not strided_g:
        expected_dispatch = rank <= lora_triton_up_add.MAX_FUSED_BWD_LORA_RANK
        assert lora_triton_up_add._can_fused_bwd_dlx_db(g2, rank, torch.bfloat16, torch.float32) is expected_dispatch
        prev = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            assert lora_triton_up_add._can_fused_bwd_dlx_db(g2, rank, torch.bfloat16, torch.float32) is False
        finally:
            torch.use_deterministic_algorithms(prev)


@pytest.mark.skipif(
    not torch.cuda.is_available() or lora_triton_up_add.triton is None,
    reason="CUDA + Triton required for fused vs legacy equivalence tests",
)
@pytest.mark.parametrize("scale", [0.3, 1.0 / 3.0, 1.37])
@pytest.mark.parametrize("cancellation", [False, True])
def test_triton_up_bwd_dlx_db_cuda_legacy_equivalence_and_cancellation(scale: float, cancellation: bool) -> None:
    """Category E rounding-boundary equivalence: fused vs legacy cuBLAS fallback + FP32 oracle on ordinary and split paths."""
    torch.manual_seed(707 + (1 if cancellation else 0))
    device = torch.device("cuda")
    m, n, rank = 1024, 768, 16
    eps_f32 = torch.finfo(torch.float32).eps

    def _bf16_ulp(t: torch.Tensor) -> torch.Tensor:
        tb = t.to(torch.bfloat16).abs()
        nxt = torch.nextafter(tb, torch.full_like(tb, float("inf")))
        return (nxt.float() - tb.float()).abs()

    def _rel(a: torch.Tensor, ref: torch.Tensor) -> float:
        return (a.float() - ref.float()).norm().item() / ref.float().norm().clamp_min(1e-12).item()

    if cancellation:
        # Balanced large +/- blocks along both M and N (and inside each 256-wide 3-way split!) plus small residual.
        half_m = m // 2
        chunk_n = n // 3
        half_c = chunk_n // 2
        g_chunks = []
        for _ in range(3):
            g_top = torch.randn(half_m, half_c, device=device, dtype=torch.bfloat16) * 16.0
            g_blk = torch.cat([torch.cat([g_top, -g_top], dim=1), torch.cat([-g_top, g_top], dim=1)], dim=0)
            g_chunks.append((g_blk + torch.randn(m, chunk_n, device=device, dtype=torch.bfloat16) * 0.25).to(torch.bfloat16))
        g = torch.cat(g_chunks, dim=1)
        lx_half = torch.randn(half_m, rank, device=device, dtype=torch.bfloat16) * 4.0
        lx = (torch.cat([lx_half, lx_half], dim=0) + torch.randn(m, rank, device=device, dtype=torch.bfloat16) * 0.1).to(
            torch.bfloat16
        )
        b_chunks = []
        for _ in range(3):
            bh = torch.randn(half_c, rank, device=device, dtype=torch.bfloat16) * 4.0
            b_chunks.append(
                (torch.cat([bh, bh], dim=0) + torch.randn(chunk_n, rank, device=device, dtype=torch.bfloat16) * 0.1).to(
                    torch.bfloat16
                )
            )
        b = torch.cat(b_chunks, dim=0)
    else:
        g = torch.randn(m, n, device=device, dtype=torch.bfloat16)
        lx = torch.randn(m, rank, device=device, dtype=torch.bfloat16)
        b = torch.randn(n, rank, device=device, dtype=torch.bfloat16)

    # 1. Ordinary path: fused vs legacy cuBLAS fallback (forced via deterministic mode) vs FP32 oracle.
    # Run legacy cuBLAS with strict FP32 reduction for elementwise ULP comparison (default cuBLAS BF16
    # split-K reduction loses significant digits under cancellation, whereas our Triton kernel accumulates in FP32).
    org = torch.randn(1, m, n, device=device, dtype=torch.bfloat16, requires_grad=True)
    lx_f = lx.unsqueeze(0).clone().requires_grad_(True)
    b_f = b.float().clone().requires_grad_(True)
    out_f = lora_triton_up_add.triton_lora_up_add(org, lx_f, b_f, scale)
    out_f.backward(g.unsqueeze(0))

    org_l = org.detach().clone().requires_grad_(True)
    lx_l = lx.unsqueeze(0).clone().requires_grad_(True)
    b_l = b.float().clone().requires_grad_(True)
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_red = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        out_l = lora_triton_up_add.triton_lora_up_add(org_l, lx_l, b_l, scale)
        out_l.backward(g.unsqueeze(0))
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_red
        torch.use_deterministic_algorithms(prev_det)

    dlx_fp32 = (g.float() @ b.float()) * scale
    db_fp32 = (g.float().t() @ lx.float()) * scale
    dlx_cond = (g.float().abs() @ b.float().abs()) * abs(scale)
    db_cond = (g.float().t().abs() @ lx.float().abs()) * abs(scale)

    # Elementwise bounded-ULP equivalence against strict-FP32-reduction legacy (including near-zero cancellation entries).
    assert torch.all(
        (lx_f.grad.squeeze(0).float() - lx_l.grad.squeeze(0).float()).abs()
        <= 2.0 * _bf16_ulp(lx_l.grad.squeeze(0)) + 64.0 * eps_f32 * dlx_cond
    ).item()
    assert torch.all((b_f.grad.float() - b_l.grad.float()).abs() <= 2.0 * _bf16_ulp(b_l.grad) + 64.0 * eps_f32 * db_cond).item()
    assert _rel(lx_f.grad.squeeze(0), dlx_fp32) <= max(_rel(lx_l.grad.squeeze(0), dlx_fp32) * 1.5, 5e-3)
    assert _rel(b_f.grad, db_fp32) <= max(_rel(b_l.grad, db_fp32) * 1.5, 5e-3)

    # 2. Split path (3-way equal split) with deliberately paired cancellation operands inside EACH split.
    chunk_n = n // 3
    if cancellation:
        half_m = m // 2
        half_c = chunk_n // 2
        lx_s_list = []
        b_s_list = []
        for _ in range(3):
            lh = torch.randn(half_m, rank, device=device, dtype=torch.bfloat16) * 4.0
            lx_s_list.append(
                (torch.cat([lh, lh], dim=0) + torch.randn(m, rank, device=device, dtype=torch.bfloat16) * 0.1).to(torch.bfloat16)
            )
            bh = torch.randn(half_c, rank, device=device, dtype=torch.bfloat16) * 4.0
            b_s_list.append(
                (torch.cat([bh, bh], dim=0) + torch.randn(chunk_n, rank, device=device, dtype=torch.bfloat16) * 0.1).float()
            )
        lx_s_base = torch.stack(lx_s_list, dim=-2).unsqueeze(0)
        b_s_base = torch.stack(b_s_list, dim=0)
    else:
        lx_s_base = torch.randn(1, m, 3, rank, device=device, dtype=torch.bfloat16)
        b_s_base = torch.randn(3, chunk_n, rank, device=device, dtype=torch.float32)

    org_sf = org.detach().clone().requires_grad_(True)
    lx_sf = lx_s_base.clone().requires_grad_(True)
    b_sf = b_s_base.clone().requires_grad_(True)
    out_sf = lora_triton_up_add._triton_up_add_split_op(org_sf, lx_sf, b_sf, scale)
    out_sf.backward(g.unsqueeze(0))

    org_sl = org.detach().clone().requires_grad_(True)
    lx_sl = lx_s_base.clone().requires_grad_(True)
    b_sl = b_s_base.clone().requires_grad_(True)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        out_sl = lora_triton_up_add._triton_up_add_split_op(org_sl, lx_sl, b_sl, scale)
        out_sl.backward(g.unsqueeze(0))
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_red
        torch.use_deterministic_algorithms(prev_det)

    # Explicit per-split FP32 reference matching the split pre-scaled BF16 rounding boundary + elementwise checks.
    g_split_eff = (g.float() * scale).to(torch.bfloat16) if scale != 1.0 else g
    for s_idx in range(3):
        g_s = g_split_eff[:, s_idx * chunk_n : (s_idx + 1) * chunk_n]
        b_s_bf16 = b_s_base[s_idx].to(torch.bfloat16)
        lx_s_bf16 = lx_s_base[0, :, s_idx, :]
        dlx_s_ref = g_s.float() @ b_s_bf16.float()
        db_s_ref = g_s.float().t() @ lx_s_bf16.float()
        dlx_s_cond = g_s.float().abs() @ b_s_bf16.float().abs()
        db_s_cond = g_s.float().t().abs() @ lx_s_bf16.float().abs()

        got_dlx = lx_sf.grad[0, :, s_idx, :]
        leg_dlx = lx_sl.grad[0, :, s_idx, :]
        got_db = b_sf.grad[s_idx]
        leg_db = b_sl.grad[s_idx]

        assert torch.all((got_dlx.float() - leg_dlx.float()).abs() <= _bf16_ulp(leg_dlx) + 64.0 * eps_f32 * dlx_s_cond).item()
        assert torch.all((got_db.float() - leg_db.float()).abs() <= _bf16_ulp(leg_db) + 64.0 * eps_f32 * db_s_cond).item()
        assert _rel(got_dlx, dlx_s_ref) <= max(_rel(leg_dlx, dlx_s_ref) * 1.5, 5e-3)
        assert _rel(got_db, db_s_ref) <= max(_rel(leg_db, db_s_ref) * 1.5, 5e-3)

    # 3. Exact deterministic counterexample (scale=0.3, G=[1,-3], B=[3,1]) on BOTH ordinary and split paths,
    #    placed across distinct N-tiles (> BN=128) so atomic_add actually reduces across multiple CTAs.
    if scale == 0.3 and cancellation:
        mc, chunk_c, rc = 4, 256, 2
        g_ce = torch.zeros(1, mc, 2 * chunk_c, device=device, dtype=torch.bfloat16)
        g_ce[:, :, 0] = 1.0
        g_ce[:, :, 128] = -3.0
        g_ce[:, :, chunk_c + 0] = 1.0
        g_ce[:, :, chunk_c + 128] = -3.0
        b_ce = torch.zeros(2, chunk_c, rc, device=device, dtype=torch.float32)
        b_ce[:, 0, 0] = 3.0
        b_ce[:, 128, 0] = 1.0
        lx_ce = torch.ones(1, mc, 2, rc, device=device, dtype=torch.bfloat16)
        org_ce = torch.zeros_like(g_ce)

        # Split path: both legacy and fused must produce exact 0.00390625 (matching pre-scaled BF16 G rounding).
        lx_s_f = lx_ce.clone().requires_grad_(True)
        b_s_f = b_ce.clone().requires_grad_(True)
        lora_triton_up_add._triton_up_add_split_op(org_ce.clone().requires_grad_(True), lx_s_f, b_s_f, 0.3).backward(g_ce)

        lx_s_l = lx_ce.clone().requires_grad_(True)
        b_s_l = b_ce.clone().requires_grad_(True)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            lora_triton_up_add._triton_up_add_split_op(org_ce.clone().requires_grad_(True), lx_s_l, b_s_l, 0.3).backward(g_ce)
        finally:
            torch.use_deterministic_algorithms(prev_det)

        assert torch.equal(lx_s_f.grad, lx_s_l.grad), f"split counterexample mismatch: {lx_s_f.grad} vs {lx_s_l.grad}"
        assert torch.equal(b_s_f.grad, b_s_l.grad), "split dB counterexample mismatch"
        assert lx_s_f.grad[0, 0, 0, 0].item() == pytest.approx(0.00390625, abs=0.0)

        # Ordinary path: both legacy and fused must produce exact 0.0 (post-GEMM scaling).
        g_ord = g_ce[:, :, :chunk_c].contiguous()
        org_ord = torch.zeros_like(g_ord)
        lx_o_f = lx_ce[:, :, 0, :].clone().requires_grad_(True)
        b_o_f = b_ce[0].clone().requires_grad_(True)
        lora_triton_up_add.triton_lora_up_add(org_ord.clone().requires_grad_(True), lx_o_f, b_o_f, 0.3).backward(g_ord)

        lx_o_l = lx_ce[:, :, 0, :].clone().requires_grad_(True)
        b_o_l = b_ce[0].clone().requires_grad_(True)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            lora_triton_up_add.triton_lora_up_add(org_ord.clone().requires_grad_(True), lx_o_l, b_o_l, 0.3).backward(g_ord)
        finally:
            torch.use_deterministic_algorithms(prev_det)

        assert torch.equal(lx_o_f.grad, lx_o_l.grad), f"ordinary counterexample mismatch: {lx_o_f.grad} vs {lx_o_l.grad}"
        assert torch.equal(b_o_f.grad, b_o_l.grad), "ordinary dB counterexample mismatch"
        assert lx_o_f.grad[0, 0, 0].item() == 0.0


def _run_mini_h3_lora_triton_cache_lifecycle(monkeypatch, *, device: torch.device, compile_backend: str) -> None:
    """Shared mini-H3 lifecycle oracle: frozen NVFP4 + linear_cache + LoRA Lx cache under fullgraph compile."""
    from musubi_tuner.minimax_h3 import model as h3_model_mod

    cfg = MiniMaxH3TransformerConfig(
        num_attention_heads=4,
        attention_head_dim=32,
        hidden_size=128,
        num_layers=2,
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
    lc_dtype = "fp8" if device.type == "cuda" else "bf16"

    def _build(enable_triton_cache: bool):
        torch.manual_seed(91)
        model = MiniMaxH3Transformer(cfg, attention_mode="torch").to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        for blk in model.blocks:
            for lin in (blk.attn.qkv_proj, blk.attn.out_proj, blk.mlp.fc1, blk.mlp.fc2):
                payload = frozen_nvfp4.pack_weight(lin.weight.detach())
                frozen_nvfp4.prepare_linear(lin, payload)
        net = create_arch_network(1.0, 16, 16.0, None, None, model)
        net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        net.to(device=device, dtype=torch.float32)
        for mod in net.unet_loras:
            nn.init.normal_(mod.lora_up.weight, std=0.02)
            mod.lora_triton_up_add = enable_triton_cache
        model.enable_gradient_checkpointing(False)
        if enable_triton_cache:
            model.set_linear_cache(blocks=2, mode="ffn_out", max_ram_gib=0.5, dtype=lc_dtype)
        return model, net

    ref_model, ref_net = _build(False)
    cand_model, cand_net = _build(True)

    torch._dynamo.reset()
    for i in range(len(cand_model.blocks)):
        cand_model.blocks[i] = torch.compile(cand_model.blocks[i], backend=compile_backend, fullgraph=True)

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

    with torch.autocast(device.type, dtype=torch.bfloat16):
        out_r = ref_model(**inputs)

    created_lx_caches: list[lora_triton_up_add.LoraLxCache] = []
    orig_lx_cache_cls = h3_model_mod.LoraLxCache

    def _capture_lx_cache():
        c = orig_lx_cache_cls()
        created_lx_caches.append(c)
        return c

    monkeypatch.setattr(h3_model_mod, "LoraLxCache", _capture_lx_cache)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        out_c = cand_model(**inputs)
    loss_r = out_r.video.float().square().mean() + out_r.audio.float().square().mean()
    loss_c = out_c.video.float().square().mean() + out_c.audio.float().square().mean()
    loss_r.backward()
    loss_c.backward()

    assert cand_model.linear_cache_offloader is not None
    assert cand_model.linear_cache_offloader.recompute_hits == 6
    assert len(created_lx_caches) == 2
    assert all(not c._invalidated for c in created_lx_caches)
    total_lx_hits = sum(c.recompute_hits for c in created_lx_caches)
    assert total_lx_hits >= 8, f"expected >=8 LoraLxCache recompute hits across 2 blocks, got {total_lx_hits}"
    rel_loss = abs(loss_c.item() - loss_r.item()) / max(abs(loss_r.item()), 1e-12)
    assert rel_loss < 2e-2, f"mini-H3 LoRA Triton+LC loss drift rel={rel_loss}"
    for m_r, m_c in zip(ref_net.unet_loras, cand_net.unet_loras):
        for name, gr, gc in (
            ("dA", m_r.lora_down.weight.grad, m_c.lora_down.weight.grad),
            ("dB", m_r.lora_up.weight.grad, m_c.lora_up.weight.grad),
        ):
            assert gr is not None and gc is not None
            rel = (gc.float() - gr.float()).norm().item() / gr.float().norm().clamp_min(1e-12).item()
            assert rel < 5e-2, f"{m_c.lora_name}.{name} rel={rel}"


def test_lora_triton_cpu_aot_compile_checkpoint_mini_h3_lx_and_linear_cache(monkeypatch) -> None:
    """Mini-H3 compiles fullgraph=True under AOTAutograd on CPU and hits both linear_cache and LoraLxCache."""
    _run_mini_h3_lora_triton_cache_lifecycle(monkeypatch, device=torch.device("cpu"), compile_backend="aot_eager")


@pytest.mark.skipif(
    not torch.cuda.is_available() or lora_triton_up_add.triton is None,
    reason="CUDA + Triton required for mini-H3 compiled LoRA Triton cache lifecycle test",
)
def test_lora_triton_cuda_compile_checkpoint_mini_h3_lx_and_linear_cache(monkeypatch) -> None:
    """Mini-H3 with frozen NVFP4 + linear_cache + LoRA triton_up_add compiles with fullgraph=True and hits both caches."""
    _run_mini_h3_lora_triton_cache_lifecycle(monkeypatch, device=torch.device("cuda"), compile_backend="inductor")
