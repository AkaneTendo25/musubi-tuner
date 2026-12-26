"""Unit and SM120 CUDA lifecycle tests for generalized H3 BF16 TMA dW."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.hv_train_network import setup_parser_common
from musubi_tuner.minimax_h3 import tma_qkv_dw
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
from musubi_tuner.minimax_h3_train import setup_parser as minimax_h3_full_finetune_setup_parser
from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
from musubi_tuner.utils.model_utils import disable_linear_from_compile


def _tiny_config(num_layers: int = 4) -> MiniMaxH3TransformerConfig:
    return MiniMaxH3TransformerConfig(
        num_attention_heads=4,
        attention_head_dim=32,
        hidden_size=128,
        num_layers=num_layers,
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


def _tiny_inputs(cfg: MiniMaxH3TransformerConfig, device: torch.device, dtype: torch.dtype, seed: int = 11) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    v_len, a_len, t_len = 6, 4, 3
    total = v_len + a_len + t_len
    return {
        "video_hidden_states": torch.randn(1, v_len, cfg.in_channels, generator=g).to(device=device, dtype=dtype),
        "audio_hidden_states": torch.randn(1, a_len, cfg.audio_in_channels, generator=g).to(device=device, dtype=dtype),
        "encoder_hidden_states": torch.randn(1, t_len, cfg.text_dim, generator=g).to(device=device, dtype=dtype),
        "timestep": torch.tensor([0.35], device=device, dtype=torch.float32),
        "timestep_indices": torch.zeros(total, device=device, dtype=torch.long),
        "token_tags": torch.tensor([0] * v_len + [2] * a_len + [1] * t_len, device=device, dtype=torch.long),
        "position_ids": torch.arange(total, device=device, dtype=torch.long).unsqueeze(1).repeat(1, 3),
        "video_indices": torch.arange(0, v_len, device=device, dtype=torch.long),
        "audio_indices": torch.arange(v_len, v_len + a_len, device=device, dtype=torch.long),
        "text_indices": torch.arange(v_len + a_len, total, device=device, dtype=torch.long),
    }


def _run_step(model: MiniMaxH3Transformer, inputs: dict) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    out = model(**inputs)
    loss = out.video.float().square().mean() + out.audio.float().square().mean()
    loss.backward()
    grads = {k: p.grad.detach().float().cpu().clone() for k, p in model.named_parameters() if p.grad is not None}
    return float(loss.item()), grads


def test_bf16_tma_dw_cpu_parity_and_linear_cache_order_independence(monkeypatch) -> None:
    """Standalone and linear-cache-composed TMA dW produce exact parity in either install order."""
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_compute = tma_qkv_dw.compute_weight_grad

    def _observe(dy: torch.Tensor, x: torch.Tensor, *, min_tokens: int = tma_qkv_dw.MIN_TMA_DW_TOKENS) -> torch.Tensor:
        calls.append((tuple(dy.shape), tuple(x.shape)))
        return orig_compute(dy, x, min_tokens=min_tokens)

    monkeypatch.setattr(tma_qkv_dw, "compute_weight_grad", _observe)

    cfg = _tiny_config(num_layers=4)
    torch.manual_seed(41)
    base = MiniMaxH3Transformer(cfg, attention_mode="torch").to(dtype=torch.float32)
    base.enable_gradient_checkpointing(False)
    inputs = _tiny_inputs(cfg, torch.device("cpu"), torch.float32, seed=43)
    base_loss, base_grads = _run_step(base, inputs)

    # 1. Standalone TMA dW (no linear cache)
    standalone = copy.deepcopy(base)
    assert standalone.set_bf16_tma_dw(True) == 4 * 4
    calls.clear()
    s_loss, s_grads = _run_step(standalone, inputs)
    assert len(calls) == 4 * 4
    assert abs(base_loss - s_loss) < 1e-6
    for k in base_grads:
        assert (base_grads[k] - s_grads[k]).abs().max().item() < 1e-5

    # 2. linear_cache installed BEFORE bf16_tma_dw (partial blocks=2, mode=ffn_out -> cached + uncached mix)
    lc_first = copy.deepcopy(base)
    lc_first.set_linear_cache(blocks=2, mode="ffn_out")
    assert lc_first.set_bf16_tma_dw(True) == 4 * 4
    calls.clear()
    l1_loss, l1_grads = _run_step(lc_first, inputs)
    assert len(calls) == 4 * 4
    assert lc_first.linear_cache_offloader is not None
    assert lc_first.linear_cache_offloader.recompute_hits == 2 * 3
    assert abs(base_loss - l1_loss) < 1e-6
    for k in base_grads:
        assert (base_grads[k] - l1_grads[k]).abs().max().item() < 1e-5

    # 3. bf16_tma_dw installed BEFORE linear_cache
    tma_first = copy.deepcopy(base)
    assert tma_first.set_bf16_tma_dw(True) == 4 * 4
    tma_first.set_linear_cache(blocks=2, mode="all")
    calls.clear()
    l2_loss, l2_grads = _run_step(tma_first, inputs)
    assert len(calls) == 4 * 4
    assert tma_first.linear_cache_offloader is not None
    assert tma_first.linear_cache_offloader.recompute_hits == 2 * 4
    assert abs(base_loss - l2_loss) < 1e-6
    for k in base_grads:
        assert (base_grads[k] - l2_grads[k]).abs().max().item() < 1e-5

    # 4. Disabling skips compute_weight_grad cleanly and no_grad bypasses custom autograd
    standalone.set_bf16_tma_dw(False)
    calls.clear()
    _run_step(standalone, inputs)
    assert len(calls) == 0


def test_bf16_tma_dw_skips_prewrapped_projections() -> None:
    """Projections already wrapped (e.g. by MXFP8 attention) are preserved untouched."""
    cfg = _tiny_config(num_layers=2)
    model = MiniMaxH3Transformer(cfg, attention_mode="torch")
    sentinels = []
    for block in model.blocks:
        orig_qkv = block.attn.qkv_proj.forward
        orig_out = block.attn.out_proj.forward

        def _wrap(fn):
            def _f(x):
                return fn(x)

            return _f

        fq = _wrap(orig_qkv)
        fo = _wrap(orig_out)
        block.attn.qkv_proj.forward = fq
        block.attn.out_proj.forward = fo
        sentinels.append((fq, fo))

    wrapped = model.set_bf16_tma_dw(True)
    # Only fc1 + fc2 across 2 blocks should be wrapped (4 total).
    assert wrapped == 4
    for block, (fq, fo) in zip(model.blocks, sentinels):
        assert block.attn.qkv_proj.forward is fq
        assert block.attn.out_proj.forward is fo
        assert getattr(block.mlp.fc1, "_h3_bf16_tma_dw", False) is True
        assert getattr(block.mlp.fc2, "_h3_bf16_tma_dw", False) is True


def _base_fft_args(**overrides):
    parser = minimax_h3_full_finetune_setup_parser(setup_parser_common())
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
            "--full_bf16",
            "--sdpa",
            "--gradient_checkpointing",
            "--optimizer_type",
            "Adafactor",
            "--max_grad_norm",
            "0",
        ]
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def test_bf16_tma_dw_cli_validation_and_preflight(monkeypatch) -> None:
    trainer = MiniMaxH3Trainer()
    default_args = _base_fft_args()
    assert default_args.h3_bf16_tma_dw is False

    # Valid combinations: standalone, with linear_cache, and with Quartet-II + MXFP8
    trainer._validate_full_finetune_args(_base_fft_args(h3_bf16_tma_dw=True))
    trainer._validate_full_finetune_args(_base_fft_args(h3_bf16_tma_dw=True, h3_linear_cache_blocks=44, h3_linear_cache_mode="all"))
    trainer._validate_full_finetune_args(
        _base_fft_args(h3_bf16_tma_dw=True, h3_attention_mxfp8="forward_dx_tma_qkv_dw", h3_quartet2_ffn=True, compile=True)
    )

    with pytest.raises(ValueError, match="compile_fullgraph"):
        trainer._validate_full_finetune_args(_base_fft_args(h3_bf16_tma_dw=True, compile=True, compile_fullgraph=True))
    with pytest.raises(ValueError, match="h3_checkpoint_keep"):
        trainer._validate_full_finetune_args(_base_fft_args(h3_bf16_tma_dw=True, h3_checkpoint_keep="qkv"))

    # Preflight rejects CPU / non-SM120
    with pytest.raises(RuntimeError, match="SM120"):
        tma_qkv_dw.preflight_bf16_tma_dw(torch.device("cpu"))

    # Trainer calls preflight when flag is set
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer

    accelerator = SimpleNamespace(device=torch.device("cuda"), num_processes=1)
    monkeypatch.setattr(MiniMaxH3NetworkTrainer, "_prepare_accelerator_and_dtypes", lambda _self, _args: (accelerator,))
    seen = []
    monkeypatch.setattr(tma_qkv_dw, "preflight_bf16_tma_dw", lambda dev: seen.append(dev))
    trainer._prepare_accelerator_and_dtypes(SimpleNamespace(h3_attention_mxfp8="off", h3_quartet2_ffn=False, h3_bf16_tma_dw=True))
    assert seen == [accelerator.device]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 CUDA required for BF16 TMA dW kernel tests",
)
def test_bf16_tma_dw_sm120_all_h3_shapes_parity_and_threshold(monkeypatch) -> None:
    """All four real H3 projection shapes dispatch to TMA at M>=1808 and match cuBLAS/FP64."""
    tma_qkv_dw.preflight_bf16_tma_dw(torch.device("cuda"))
    dispatches: list[tuple[tuple[int, int], tuple[int, int]]] = []
    orig_wg = tma_qkv_dw.weight_grad

    def _observe_wg(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        dispatches.append((tuple(dy.shape), tuple(x.shape)))
        return orig_wg(dy, x)

    monkeypatch.setattr(tma_qkv_dw, "weight_grad", _observe_wg)

    device = torch.device("cuda")
    torch.manual_seed(73)
    for out_dim, in_dim in ((21504, 5376), (5376, 7168), (28672, 5376), (5376, 14336)):
        dy = torch.randn((1808, out_dim), device=device, dtype=torch.bfloat16) * 0.05
        x = torch.randn((1808, in_dim), device=device, dtype=torch.bfloat16) * 0.05
        got = tma_qkv_dw.compute_weight_grad(dy, x)
        ref = torch.matmul(dy.t(), x)
        rel_l2 = float((got.float() - ref.float()).norm().item() / ref.float().norm().clamp(min=1e-12).item())
        assert rel_l2 < 1e-2, f"shape ({out_dim}, {in_dim}) rel_l2={rel_l2}"
    assert len(dispatches) == 4

    # Below threshold (e.g. 1-frame image batch M=512) falls back to cuBLAS cleanly.
    dispatches.clear()
    dy_small = torch.randn((512, 5376), device=device, dtype=torch.bfloat16)
    x_small = torch.randn((512, 7168), device=device, dtype=torch.bfloat16)
    got_small = tma_qkv_dw.compute_weight_grad(dy_small, x_small)
    assert len(dispatches) == 0
    torch.testing.assert_close(got_small, torch.matmul(dy_small.t(), x_small), rtol=0, atol=0)

    # Negated views must materialize sign before TMA descriptor creation.
    dy_neg = torch._neg_view(torch.ones((1808, 128), device=device, dtype=torch.bfloat16))
    x_pos = torch.ones((1808, 128), device=device, dtype=torch.bfloat16)
    got_neg = tma_qkv_dw.compute_weight_grad(dy_neg, x_pos)
    ref_neg = torch.matmul(dy_neg.t(), x_pos)
    torch.testing.assert_close(got_neg, ref_neg, rtol=0, atol=0)


def test_bf16_tma_dw_preserves_fp64_under_bf16_autocast() -> None:
    """Wrapped FP64 Linear must preserve double precision under BF16 autocast, matching stock nn.Linear."""
    ref = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    cand = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        ref.weight.fill_(1.0)
        cand.weight.fill_(1.0)
    assert tma_qkv_dw.wrap_bf16_tma_dw_linear(cand, enabled=True) is True

    x = torch.tensor([[1.001]], dtype=torch.float64, requires_grad=True)
    x_cand = x.detach().clone().requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ref = ref(x)
        out_cand = cand(x_cand)
    assert out_cand.dtype == torch.float64
    torch.testing.assert_close(out_cand, out_ref, rtol=0, atol=0)
    out_ref.sum().backward()
    out_cand.sum().backward()
    torch.testing.assert_close(cand.weight.grad, ref.weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(x_cand.grad, x.grad, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 CUDA required for ring+compile+linear_cache+TMA dW lifecycle test",
)
def test_bf16_tma_dw_sm120_ring3_compile_and_linear_cache_lifecycle(monkeypatch) -> None:
    """Mini-H3 with DisplacedRing(ring=3) + compile + linear_cache + bf16_tma_dw has 0 recompiles and parity."""
    cfg = MiniMaxH3TransformerConfig(
        num_attention_heads=4,
        attention_head_dim=64,
        hidden_size=256,
        num_layers=8,
        num_refiner_layers=1,
        ffn_dim=512,
        in_channels=8,
        audio_in_channels=8,
        patch_size=(1, 1, 1),
        text_dim=64,
        freq_dim=32,
        time_embed_hidden_dim=128,
        time_embed_dim=128,
        rope_freq_dim=8,
    )
    device = torch.device("cuda")
    # Lower token threshold for the tiny 13-token lifecycle test so real TMA kernel fires.
    monkeypatch.setattr(tma_qkv_dw, "MIN_TMA_DW_TOKENS", 1)
    orig_compute = tma_qkv_dw.compute_weight_grad
    tma_calls = [0]
    orig_wg = tma_qkv_dw.weight_grad

    def _observe_wg(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        tma_calls[0] += 1
        return orig_wg(dy, x)

    monkeypatch.setattr(tma_qkv_dw, "weight_grad", _observe_wg)
    monkeypatch.setattr(tma_qkv_dw, "compute_weight_grad", lambda dy, x, *, min_tokens=1: orig_compute(dy, x, min_tokens=1))

    swap_cfg = BlockSwapConfig(
        device=device,
        supports_backward=True,
        use_pinned_memory=True,
        trainable_ring=True,
        ring_size=3,
        pin_pool_blocks=3,
        split_trainable_ring=True,
    )

    def _build(use_tma: bool) -> MiniMaxH3Transformer:
        torch.manual_seed(97)
        m = MiniMaxH3Transformer(cfg, attention_mode="torch").to(dtype=torch.bfloat16)
        m.enable_gradient_checkpointing(False)
        m.set_linear_cache(blocks=4, mode="all")
        if use_tma:
            m.set_bf16_tma_dw(True)
        m.enable_block_swap(4, swap_cfg)
        m.move_to_device_except_swap_blocks(device)
        m.prepare_block_swap_before_forward()
        for i in range(len(m.blocks)):
            disable_linear_from_compile(m.blocks[i])
            m.blocks[i] = torch.compile(m.blocks[i])
        return m

    base = _build(False)
    cand = _build(True)
    inputs = _tiny_inputs(cfg, device, torch.bfloat16, seed=103)

    torch._dynamo.utils.counters.clear()
    frames_after_s1 = 0
    for s in range(3):
        base.zero_grad(set_to_none=True)
        ob = base(**inputs)
        lb = ob.video.float().square().mean() + ob.audio.float().square().mean()
        lb.backward()
        base.offloader.finish_truncated_backward(base.blocks)

        cand.zero_grad(set_to_none=True)
        oc = cand(**inputs)
        lc = oc.video.float().square().mean() + oc.audio.float().square().mean()
        lc.backward()
        cand.offloader.finish_truncated_backward(cand.blocks)

        assert abs(float(lb.item()) - float(lc.item())) < 1e-4
        if s == 1:
            frames_after_s1 = int(torch._dynamo.utils.counters["frames"].get("ok", 0))

    post_recompiles = int(torch._dynamo.utils.counters["frames"].get("ok", 0)) - frames_after_s1
    assert post_recompiles == 0, f"unexpected post-warmup recompiles: {post_recompiles}"
    # 3 steps * 8 blocks * 4 projections = 96 real SM120 TMA weight_grad launches (4 cached + 4 uncached blocks).
    assert tma_calls[0] == 3 * 8 * 4

    base.offload_block_swap_to_cpu()
    cand.offload_block_swap_to_cpu()
