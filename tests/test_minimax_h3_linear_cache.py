"""Unit and CUDA lifecycle tests for MiniMax H3 checkpoint-owned linear output cache."""

from __future__ import annotations

import copy
import gc
import inspect
import threading
from argparse import Namespace
from concurrent.futures import Future
from functools import wraps
from unittest.mock import Mock, call

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.hv_train_network import setup_parser_common
from musubi_tuner.minimax_h3 import linear_cache
from musubi_tuner.minimax_h3.linear_cache import (
    LINEAR_CACHE_MODES,
    LINEAR_CACHE_TAGS,
    LinearOutputOffloader,
    _pack_fp8,
    linear_cache_context,
    wrap_cached_linear,
)
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
from musubi_tuner.minimax_h3_train import setup_parser as minimax_h3_full_finetune_setup_parser
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer
from musubi_tuner.minimax_h3_train_network import setup_parser as minimax_h3_setup_parser
from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
from musubi_tuner.utils import model_utils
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


def _tiny_inputs(cfg: MiniMaxH3TransformerConfig, device: torch.device, dtype: torch.dtype, seed: int = 7, v_len: int = 6) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    a_len, t_len = 4, 3
    total = v_len + a_len + t_len
    return {
        "video_hidden_states": torch.randn(1, v_len, cfg.in_channels, generator=g).to(device=device, dtype=dtype),
        "audio_hidden_states": torch.randn(1, a_len, cfg.audio_in_channels, generator=g).to(device=device, dtype=dtype),
        "encoder_hidden_states": torch.randn(1, t_len, cfg.text_dim, generator=g).to(device=device, dtype=dtype),
        "timestep": torch.tensor([0.4], device=device, dtype=torch.float32),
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


@pytest.mark.parametrize("mode", LINEAR_CACHE_MODES)
def test_linear_cache_cpu_parity_all_modes(mode: str) -> None:
    cfg = _tiny_config(num_layers=4)
    torch.manual_seed(11)
    base = MiniMaxH3Transformer(cfg, attention_mode="torch").to(dtype=torch.float32)
    base.enable_gradient_checkpointing(False)

    cand = copy.deepcopy(base)
    cand.set_linear_cache(blocks=4, mode=mode)

    inputs = _tiny_inputs(cfg, torch.device("cpu"), torch.float32, seed=19)
    base_loss, base_grads = _run_step(base, inputs)
    cand_loss, cand_grads = _run_step(cand, inputs)

    assert abs(base_loss - cand_loss) < 1e-6
    assert set(base_grads) == set(cand_grads)
    for name in base_grads:
        diff = (base_grads[name] - cand_grads[name]).abs().max().item()
        assert diff < 1e-5, f"{mode} grad mismatch on {name}: {diff}"

    assert cand.linear_cache_offloader is not None
    assert cand.linear_cache_offloader.recompute_hits == 4 * len(LINEAR_CACHE_TAGS[mode])


def test_linear_cache_partial_blocks_and_budget_fallback() -> None:
    cfg = _tiny_config(num_layers=4)
    torch.manual_seed(23)
    base = MiniMaxH3Transformer(cfg, attention_mode="torch").to(dtype=torch.float32)
    base.enable_gradient_checkpointing(False)

    partial = copy.deepcopy(base)
    partial.set_linear_cache(blocks=2, mode="ffn_out")

    budget_zero = copy.deepcopy(base)
    # 1 byte cap forces every linear to skip offload cleanly and fall back to recompute.
    budget_zero.set_linear_cache(blocks=4, mode="all", max_ram_gib=1e-9)

    inputs = _tiny_inputs(cfg, torch.device("cpu"), torch.float32, seed=29)
    base_loss, base_grads = _run_step(base, inputs)
    part_loss, part_grads = _run_step(partial, inputs)
    bzero_loss, bzero_grads = _run_step(budget_zero, inputs)

    assert abs(base_loss - part_loss) < 1e-6
    assert abs(base_loss - bzero_loss) < 1e-6
    for name in base_grads:
        assert (base_grads[name] - part_grads[name]).abs().max().item() < 1e-5
        assert (base_grads[name] - bzero_grads[name]).abs().max().item() < 1e-5

    assert partial.linear_cache_offloader is not None
    assert partial.linear_cache_offloader.recompute_hits == 2 * len(LINEAR_CACHE_TAGS["ffn_out"])
    assert budget_zero.linear_cache_offloader is not None
    assert budget_zero.linear_cache_offloader.recompute_hits == 0


def test_linear_cache_forward_fused_and_no_grad_lifecycle() -> None:
    cfg = _tiny_config(num_layers=4)
    torch.manual_seed(31)
    base = MiniMaxH3Transformer(cfg, attention_mode="torch").to(dtype=torch.float32)
    base.enable_gradient_checkpointing(False)
    cand = copy.deepcopy(base)
    cand.set_linear_cache(blocks=4, mode="all")

    in0 = _tiny_inputs(cfg, torch.device("cpu"), torch.float32, seed=101)
    in1 = _tiny_inputs(cfg, torch.device("cpu"), torch.float32, seed=102)

    base.zero_grad(set_to_none=True)
    bo0, bo1 = base.forward_fused([(in0, None), (in1, None)])
    bloss = bo0.video.square().mean() + bo1.audio.square().mean()
    bloss.backward()
    bgrads = {k: p.grad.detach().clone() for k, p in base.named_parameters() if p.grad is not None}

    cand.zero_grad(set_to_none=True)
    co0, co1 = cand.forward_fused([(in0, None), (in1, None)])
    closs = co0.video.square().mean() + co1.audio.square().mean()
    closs.backward()
    cgrads = {k: p.grad.detach().clone() for k, p in cand.named_parameters() if p.grad is not None}

    assert abs(float(bloss.item()) - float(closs.item())) < 1e-6
    for name in bgrads:
        assert (bgrads[name] - cgrads[name]).abs().max().item() < 1e-5
    assert cand.linear_cache_offloader is not None
    hits_after_train = cand.linear_cache_offloader.recompute_hits
    assert hits_after_train == 2 * 4 * len(LINEAR_CACHE_TAGS["all"])

    # Inference / validation pass must not touch cache hits and must match exactly.
    cand.linear_cache_offloader.release_gpu_staging()
    with torch.no_grad():
        vo_base = base(**in0)
        vo_cand = cand(**in0)
    assert torch.allclose(vo_base.video, vo_cand.video, atol=1e-6)
    assert torch.allclose(vo_base.audio, vo_cand.audio, atol=1e-6)
    assert cand.linear_cache_offloader.recompute_hits == hits_after_train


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


def test_linear_cache_cli_validation() -> None:
    fft_trainer = MiniMaxH3Trainer()

    def _validate_fft(args) -> None:
        fft_trainer.handle_model_specific_args(args)
        fft_trainer._validate_full_finetune_args(args)

    assert _base_fft_args().h3_linear_cache_dtype == "bf16"
    fp8 = _base_fft_args(h3_linear_cache_blocks=2, h3_linear_cache_dtype="fp8")
    _validate_fft(fp8)
    assert fft_trainer.extra_metadata(fp8)["ss_h3_linear_cache_dtype"] == "fp8"
    with pytest.raises(ValueError, match="requires --h3_linear_cache_blocks"):
        _validate_fft(_base_fft_args(h3_linear_cache_dtype="fp8"))
    with pytest.raises(ValueError, match="h3_linear_cache_dtype"):
        _validate_fft(_base_fft_args(h3_linear_cache_dtype="bad"))
    # Valid FFT combinations
    _validate_fft(_base_fft_args(h3_linear_cache_blocks=40, h3_linear_cache_mode="ffn_out"))
    _validate_fft(_base_fft_args(h3_linear_cache_blocks=40, h3_linear_cache_mode="fc1", h3_attention_mxfp8="forward_dx"))
    _validate_fft(
        _base_fft_args(
            h3_linear_cache_blocks=40,
            h3_linear_cache_mode="all",
            h3_linear_cache_max_ram_gib=28.0,
            h3_attention_cache_blocks=40,
        )
    )

    with pytest.raises(ValueError, match="nonnegative"):
        _validate_fft(_base_fft_args(h3_linear_cache_blocks=-1))
    with pytest.raises(ValueError, match="requires --h3_linear_cache_blocks > 0"):
        _validate_fft(_base_fft_args(h3_linear_cache_blocks=0, h3_linear_cache_max_ram_gib=10.0))
    with pytest.raises(ValueError, match="gradient checkpointing"):
        _validate_fft(_base_fft_args(gradient_checkpointing=False, h3_linear_cache_blocks=4))
    with pytest.raises(ValueError, match="compile_fullgraph"):
        _validate_fft(_base_fft_args(compile=True, compile_fullgraph=True, h3_linear_cache_blocks=4))
    with pytest.raises(ValueError, match="h3_quartet2_ffn"):
        _validate_fft(_base_fft_args(compile=True, h3_quartet2_ffn=True, h3_linear_cache_blocks=4, h3_linear_cache_mode="ffn_out"))
    with pytest.raises(ValueError, match="fc1 only"):
        _validate_fft(_base_fft_args(h3_attention_mxfp8="forward_dx", h3_linear_cache_blocks=4, h3_linear_cache_mode="ffn_out"))

    # LoRA trainer accepts linear cache for BF16 and --h3_frozen_nvfp4 bases, and rejects FP8/fused-BF16 LoRA
    lora_parser = minimax_h3_setup_parser(setup_parser_common())
    base_lora_argv = [
        "--dit",
        "dummy.safetensors",
        "--dataset_config",
        "dummy.toml",
        "--output_dir",
        "out",
        "--mixed_precision",
        "bf16",
        "--sdpa",
        "--gradient_checkpointing",
        "--network_module",
        "networks.lora_minimax_h3",
        "--h3_linear_cache_blocks",
        "4",
    ]
    lora_trainer = MiniMaxH3NetworkTrainer()
    lora_trainer.handle_model_specific_args(lora_parser.parse_args(base_lora_argv))
    fp8_lora = lora_parser.parse_args(base_lora_argv + ["--h3_linear_cache_dtype", "fp8"])
    lora_trainer.handle_model_specific_args(fp8_lora)
    assert lora_trainer.extra_metadata(fp8_lora)["ss_h3_linear_cache_dtype"] == "fp8"
    help_text = " ".join(lora_parser.format_help().split())
    assert "sm120_fp8_hadamard" in help_text
    assert "sm120_fp8 without rotation degrades convergence" in help_text
    lora_trainer.handle_model_specific_args(lora_parser.parse_args(base_lora_argv + ["--h3_frozen_nvfp4"]))
    with pytest.raises(ValueError, match="BF16 or --h3_frozen_nvfp4"):
        lora_trainer.handle_model_specific_args(lora_parser.parse_args(base_lora_argv + ["--fp8_base"]))
    with pytest.raises(ValueError, match="--h3_lora_fused_bf16"):
        lora_trainer.handle_model_specific_args(lora_parser.parse_args(base_lora_argv + ["--h3_lora_fused_bf16"]))

    # Direct offloader guard
    with pytest.raises(ValueError, match="non-negative"):
        LinearOutputOffloader(max_ram_gib=-1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for DisplacedRing + compile lifecycle test")
def test_linear_cache_cuda_ring3_compile_lifecycle() -> None:
    cfg = MiniMaxH3TransformerConfig(
        num_attention_heads=8,
        attention_head_dim=64,
        hidden_size=512,
        num_layers=8,
        num_refiner_layers=1,
        ffn_dim=1024,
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
    swap_cfg = BlockSwapConfig(
        device=device,
        supports_backward=True,
        use_pinned_memory=True,
        trainable_ring=True,
        ring_size=3,
        pin_pool_blocks=3,
        split_trainable_ring=True,
    )

    def _build(use_linear_cache: bool) -> MiniMaxH3Transformer:
        torch.manual_seed(77)
        m = MiniMaxH3Transformer(cfg, attention_mode="torch").to(dtype=torch.bfloat16)
        m.enable_gradient_checkpointing(False)
        m.set_attention_cache_blocks(7)
        if use_linear_cache:
            m.set_linear_cache(blocks=7, mode="all")
        m.enable_block_swap(4, swap_cfg)
        m.move_to_device_except_swap_blocks(device)
        m.prepare_block_swap_before_forward()
        for i in range(len(m.blocks)):
            disable_linear_from_compile(m.blocks[i])
            m.blocks[i] = torch.compile(m.blocks[i])
        return m

    base = _build(False)
    cand = _build(True)

    grads_base: dict[str, torch.Tensor] = {}
    grads_cand: dict[str, torch.Tensor] = {}
    step_box = [0]

    def _attach_fused(model: MiniMaxH3Transformer, out_dict: dict[str, torch.Tensor]) -> None:
        for name, p in model.named_parameters():
            capture = (
                name.endswith("blocks.0._orig_mod.mlp.fc1.weight")
                or name.endswith("blocks.7._orig_mod.mlp.fc1.weight")
                or name.endswith("blocks.1._orig_mod.attn.qkv_proj.weight")
            )

            def _hook(param: torch.Tensor, _n=name, _c=capture):
                if param.grad is not None:
                    if _c and step_box[0] == 1:
                        out_dict[_n] = param.grad.detach().float().cpu().clone()
                    with torch.no_grad():
                        param.add_(param.grad, alpha=-1e-3)
                    param.grad = None

            p.register_post_accumulate_grad_hook(_hook)

    _attach_fused(base, grads_base)
    _attach_fused(cand, grads_cand)

    inputs = _tiny_inputs(cfg, device, torch.bfloat16, seed=91)
    torch._dynamo.utils.counters.clear()
    base_losses, cand_losses = [], []
    frames_after_s1 = 0
    for s in range(3):
        step_box[0] = s
        ob = base(**inputs)
        lb = ob.video.float().square().mean() + ob.audio.float().square().mean()
        lb.backward()
        base.offloader.finish_truncated_backward(base.blocks)
        base_losses.append(float(lb.item()))

        oc = cand(**inputs)
        lc = oc.video.float().square().mean() + oc.audio.float().square().mean()
        lc.backward()
        cand.offloader.finish_truncated_backward(cand.blocks)
        cand_losses.append(float(lc.item()))
        if s == 1:
            frames_after_s1 = int(torch._dynamo.utils.counters["frames"].get("ok", 0))

    post_recompiles = int(torch._dynamo.utils.counters["frames"].get("ok", 0)) - frames_after_s1
    assert post_recompiles == 0, f"unexpected post-warmup recompiles: {post_recompiles}"
    for bl, cl in zip(base_losses, cand_losses):
        assert abs(bl - cl) < 1e-4, f"loss drift: {bl} vs {cl}"
    assert set(grads_base) == set(grads_cand) and len(grads_base) >= 3
    for k in grads_base:
        diff = (grads_base[k] - grads_cand[k]).abs().max().item()
        assert diff < 1e-2, f"grad mismatch on {k}: {diff}"

    off = cand.linear_cache_offloader
    assert off is not None
    assert off.recompute_hits == 3 * 7 * 4
    assert off.gpu_staging_fallbacks == 0
    assert off.gpu_staging_bytes > 0
    assert off.pooled_bytes > 0

    # Lifecycle: train -> switch_for_inference (releases GPU staging) -> validate -> switch_for_training -> train
    cand.switch_block_swap_for_inference()
    assert off.gpu_staging_bytes == 0
    with torch.no_grad():
        val_out = cand(**inputs)
        assert torch.isfinite(val_out.video).all()
    cand.switch_block_swap_for_training()
    oc_post = cand(**inputs)
    lc_post = oc_post.video.float().square().mean() + oc_post.audio.float().square().mean()
    lc_post.backward()
    cand.offloader.finish_truncated_backward(cand.blocks)
    assert off.recompute_hits == 4 * 7 * 4

    base.offload_block_swap_to_cpu()
    cand.offload_block_swap_to_cpu()
    assert off.gpu_staging_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for partial-block staging sync test")
def test_linear_cache_cuda_partial_blocks_alloc_sync() -> None:
    """Regression: freshly allocated GPU staging buffers must wait for compute_stream before H2D."""
    cfg = _tiny_config(num_layers=8)
    device = torch.device("cuda")
    torch.manual_seed(109)
    base = MiniMaxH3Transformer(cfg, attention_mode="torch").to(device=device, dtype=torch.bfloat16)
    base.enable_gradient_checkpointing(False)

    cand = copy.deepcopy(base)
    # Cache only the first 4 of 8 blocks so trailing uncached blocks recycle GPU memory
    # immediately before prefetch_last_block() allocates the first staging slot.
    cand.set_linear_cache(blocks=4, mode="all")

    inputs = _tiny_inputs(cfg, device, torch.bfloat16, seed=113)
    for _ in range(3):
        base_loss, base_grads = _run_step(base, inputs)
        cand_loss, cand_grads = _run_step(cand, inputs)
        assert abs(base_loss - cand_loss) < 1e-4
        for name in base_grads:
            assert (base_grads[name] - cand_grads[name]).abs().max().item() < 1e-2
        with torch.no_grad():
            for p_b, p_c in zip(base.parameters(), cand.parameters()):
                if p_b.grad is not None and p_c.grad is not None:
                    p_b.add_(p_b.grad, alpha=-1e-3)
                    p_c.add_(p_c.grad, alpha=-1e-3)
    assert cand.linear_cache_offloader is not None
    assert cand.linear_cache_offloader.recompute_hits == 3 * 4 * 4
    assert cand.linear_cache_offloader.gpu_staging_fallbacks == 0


def test_linear_cache_repeated_same_tag_in_single_forward() -> None:
    """Two calls to the same wrapped Linear with different inputs inside one forward stay distinct."""
    torch.manual_seed(131)
    ref = nn.Linear(16, 24)
    cand = copy.deepcopy(ref)
    wrap_cached_linear(cand, "fc1")

    x1 = torch.randn(2, 5, 16, requires_grad=True)
    x2 = torch.randn(2, 5, 16, requires_grad=True)
    x1_c = x1.detach().clone().requires_grad_(True)
    x2_c = x2.detach().clone().requires_grad_(True)

    # 1. Direct single-forward invocation without checkpointing must not mistake call 2 for recompute.
    offloader = LinearOutputOffloader()
    offloader.begin_forward()
    direct_cache = offloader.make_block_cache(0, frozenset({"fc1"}))
    with linear_cache_context(direct_cache):
        y1_direct = cand(x1_c)
        y2_direct = cand(x2_c)
    assert torch.allclose(y1_direct, ref(x1), atol=1e-6)
    assert torch.allclose(y2_direct, ref(x2), atol=1e-6)
    assert not torch.allclose(y1_direct, y2_direct)
    assert offloader.recompute_hits == 0

    # 2. Checkpointed block calling the same Linear twice replays both outputs in FIFO order.
    offloader.begin_forward()
    ckpt_cache = offloader.make_block_cache(0, frozenset({"fc1"}))

    def _ckpt_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        with linear_cache_context(ckpt_cache):
            return cand(a) + 0.5 * cand(b)

    ref_out = ref(x1) + 0.5 * ref(x2)
    ref_out.square().mean().backward()

    cand_out = checkpoint(_ckpt_fn, x1_c, x2_c, use_reentrant=False)
    cand_out.square().mean().backward()

    assert torch.allclose(ref_out, cand_out, atol=1e-6)
    assert torch.allclose(x1.grad, x1_c.grad, atol=1e-5)
    assert torch.allclose(x2.grad, x2_c.grad, atol=1e-5)
    assert torch.allclose(ref.weight.grad, cand.weight.grad, atol=1e-5)
    assert torch.allclose(ref.bias.grad, cand.bias.grad, atol=1e-5)
    assert offloader.recompute_hits == 2


def test_linear_cache_two_forwards_then_combined_backward() -> None:
    """Two sequential forwards followed by a combined backward remain exact."""
    cfg = _tiny_config(num_layers=4)
    torch.manual_seed(137)
    base = MiniMaxH3Transformer(cfg, attention_mode="torch").to(dtype=torch.float32)
    base.enable_gradient_checkpointing(False)
    cand = copy.deepcopy(base)
    cand.set_linear_cache(blocks=4, mode="all")

    in0 = _tiny_inputs(cfg, torch.device("cpu"), torch.float32, seed=139)
    in1 = _tiny_inputs(cfg, torch.device("cpu"), torch.float32, seed=149)

    base.zero_grad(set_to_none=True)
    bo0 = base(**in0)
    bo1 = base(**in1)
    bloss = bo0.video.square().mean() + bo1.audio.square().mean()
    bloss.backward()
    bgrads = {k: p.grad.detach().clone() for k, p in base.named_parameters() if p.grad is not None}

    cand.zero_grad(set_to_none=True)
    co0 = cand(**in0)
    co1 = cand(**in1)
    closs = co0.video.square().mean() + co1.audio.square().mean()
    closs.backward()
    cgrads = {k: p.grad.detach().clone() for k, p in cand.named_parameters() if p.grad is not None}

    assert abs(float(bloss.item()) - float(closs.item())) < 1e-6
    for name in bgrads:
        assert (bgrads[name] - cgrads[name]).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for abandoned-forward staging recycle test")
def test_linear_cache_cuda_abandoned_forwards_recycle_staging() -> None:
    """Consecutive CUDA forwards without backward must release staging slots and pinned slabs."""
    cfg = _tiny_config(num_layers=4)
    device = torch.device("cuda")
    torch.manual_seed(151)
    base = MiniMaxH3Transformer(cfg, attention_mode="torch").to(device=device, dtype=torch.bfloat16)
    base.enable_gradient_checkpointing(False)
    cand = copy.deepcopy(base)
    cand.set_linear_cache(blocks=4, mode="all")

    inputs = _tiny_inputs(cfg, device, torch.bfloat16, seed=157)
    off = cand.linear_cache_offloader
    assert off is not None

    # Three consecutive forwards with prefetch_last_block() and no backward.
    pooled_after_first = 0
    for idx in range(3):
        out = cand(**inputs)
        del out
        gc.collect()
        if idx == 0:
            pooled_after_first = off.pooled_bytes

    assert off.gpu_staging_fallbacks == 0
    assert off.pooled_bytes == pooled_after_first

    # Subsequent real train step must reuse staging slots with zero fallbacks and exact parity.
    base_loss, base_grads = _run_step(base, inputs)
    cand_loss, cand_grads = _run_step(cand, inputs)
    assert abs(base_loss - cand_loss) < 1e-4
    for name in base_grads:
        assert (base_grads[name] - cand_grads[name]).abs().max().item() < 1e-2
    assert off.gpu_staging_fallbacks == 0
    assert off.recompute_hits == 4 * 4


@pytest.mark.parametrize("kernel", ["default", "sm120_fp8", "sm120_fp8_hadamard"])
def test_plain_fp8_loss_warning(kernel, caplog):
    MiniMaxH3Trainer().handle_model_specific_args(_base_fft_args(h3_attention_kernel=kernel))
    warnings = [r.message for r in caplog.records if "plain sm120_fp8" in r.message and r.levelname == "WARNING"]
    assert len(warnings) == int(kernel == "sm120_fp8")
    if warnings:
        assert "sm120_fp8_hadamard" in warnings[0] and "noticeable loss drift" in warnings[0]


def test_triton_fp8_device_gate(monkeypatch):
    capability = Mock(return_value=(8, 6))
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(linear_cache, "triton", object())
    assert not linear_cache._can_use_triton_fp8(torch.device("cpu"))
    x = torch.tensor([1.0, -1.0])
    torch.testing.assert_close(linear_cache._unpack_fp8(_pack_fp8(x), x.shape, x.dtype), x)
    capability.assert_not_called()

    device = torch.device("cuda:1")
    assert not linear_cache._can_use_triton_fp8(device)
    capability.assert_called_once_with(device)
    for version in ((8, 9), (12, 0)):
        capability.return_value = version
        assert linear_cache._can_use_triton_fp8(device)
    monkeypatch.setattr(linear_cache, "triton", None)
    capability.reset_mock()
    assert not linear_cache._can_use_triton_fp8(device)
    capability.assert_not_called()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]
)
@pytest.mark.parametrize("shape", [(3, 5, 259), (992, 4096), (7, 1)])
def test_fp8_cache_roundtrip(device, shape):
    x = torch.randn(shape, device=device, dtype=torch.bfloat16)
    x[0] = 0
    x[1].flatten()[0] = 8192
    size = x.numel() + 4 * (x.numel() // shape[-1]) * ((shape[-1] + 127) // 128)
    pool = LinearOutputOffloader(max_ram_gib=size / (1 << 30), dtype_mode="fp8")
    key = (1, 0, 0)
    h = pool.offload(key, "fc1", x)
    assert h.nbytes == h.cpu.nbytes == size
    assert pool.offload(key, "fc2", x) is None
    pool.prefetch_last_block()
    y = pool.materialize(h)
    assert y.dtype == x.dtype and y.shape == x.shape
    assert torch.equal(y[0], x[0])
    assert y[1].flatten()[0] == 8192
    assert (y[2:].float() - x[2:].float()).norm() < 0.045 * x[2:].float().norm()
    if shape[-1] == 4096:
        assert size / x.nbytes == 0.515625
        if device == "cuda":
            assert pool.gpu_staging_bytes == size
            assert pool.pooled_bytes <= 0.55 * x.nbytes
    default = LinearOutputOffloader()
    raw = default.offload(key, "fc1", x)
    assert raw.nbytes == x.nbytes and torch.equal(default.materialize(raw), x)


def test_fp8_cache_special_values_and_checkpoint():
    pool = LinearOutputOffloader(dtype_mode="fp8")
    x = torch.tensor([[float("nan"), float("inf"), -float("inf"), 17.0, 0.0]])
    torch.testing.assert_close(pool.materialize(pool.offload((1, 0, 0), "out", x)), x, equal_nan=True)
    cfg = _tiny_config(num_layers=2)
    model = MiniMaxH3Transformer(cfg, attention_mode="torch")
    model.enable_gradient_checkpointing(False)
    model.set_linear_cache(1, "all", dtype="fp8")
    _, grads = _run_step(model, _tiny_inputs(cfg, torch.device("cpu"), torch.float32))
    assert all(g.isfinite().all() for g in grads.values())
    assert model.linear_cache_offloader.recompute_hits == 4


def test_partial_fp8_cache_active_boundaries_varlen():
    cfg = _tiny_config(num_layers=2)
    model = MiniMaxH3Transformer(cfg, attention_mode="torch")
    model.enable_gradient_checkpointing(False)
    model.set_linear_cache(1, "ffn_out", dtype="fp8")
    for block in model.blocks:
        assert not getattr(block.attn.qkv_proj, "_h3_linear_cache_wrapped", False)
        assert not getattr(block.attn.qkv_proj.forward, "_torchdynamo_disable", False)
        for layer in (block.attn.out_proj, block.mlp.fc1, block.mlp.fc2):
            assert layer._h3_linear_cache_wrapped
            assert getattr(layer.forward, "_torchdynamo_disable", False)
    for step, length in enumerate((6, 9), 1):
        _, grads = _run_step(model, _tiny_inputs(cfg, torch.device("cpu"), torch.float32, v_len=length))
        assert grads and all(g.isfinite().all() for g in grads.values())
        assert model.linear_cache_offloader.recompute_hits == 3 * step


def _compile_cache_block(block, backend, blocks=1, limit=None):
    args = Namespace(
        compile_backend=backend,
        compile_mode=None,
        compile_dynamic=False,
        compile_fullgraph=False,
        h3_linear_cache_blocks=blocks,
        compile_cache_size_limit=limit,
    )
    model = nn.Sequential(block)
    return model_utils.compile_transformer(args, model, [model], disable_linear=False)


@pytest.mark.parametrize("blocks,limit,expected", [(1, None, 64), (0, 37, 37), (1, 23, 23), (0, None, None)])
def test_compile_cache_limit(monkeypatch, blocks, limit, expected):
    calls = []

    @wraps(torch.compile)
    def capture(block, **kwargs):
        calls.append(kwargs)
        return block

    monkeypatch.setattr(torch, "compile", capture)
    with torch._dynamo.config.patch(cache_size_limit=8):
        _compile_cache_block(nn.Identity(), "eager", blocks, limit)
        assert torch._dynamo.config.cache_size_limit == (expected or 8)
    (kwargs,) = calls
    if expected is not None and "recompile_limit" in inspect.signature(torch.compile).parameters:
        assert kwargs["recompile_limit"] == expected
    else:
        assert "recompile_limit" not in kwargs


@pytest.mark.parametrize("opaque", [False, True])
def test_compile_cache_legacy_signature(monkeypatch, opaque):
    def legacy_compile(block, *, backend, mode, dynamic, fullgraph):
        return block

    if opaque:
        legacy_compile.__signature__ = "unavailable"  # inspect.signature raises TypeError
    monkeypatch.setattr(torch, "compile", legacy_compile)
    with torch._dynamo.config.patch(cache_size_limit=8):
        _compile_cache_block(nn.Identity(), "eager")
        assert torch._dynamo.config.cache_size_limit == 64


@pytest.mark.skipif("recompile_limit" not in inspect.signature(torch.compile).parameters, reason="requires per-compile limit")
def test_linear_cache_resume_recompiles_on_worker(caplog):
    widths = []

    def backend(graph, inputs):
        widths.append(inputs[0].shape[0])
        return graph.forward

    class Block(nn.Module):
        @torch.compiler.disable
        def boundary(self, x):
            return x.clone()

        def forward(self, x):
            return self.boundary(x) + 1

    result = Future()

    def run():
        try:
            with torch._dynamo.config.patch(recompile_limit=8):
                for width in range(2, 16):
                    torch.testing.assert_close(model(torch.zeros(width)), torch.ones(width))
        except Exception as exc:
            result.set_exception(exc)
        else:
            result.set_result(None)

    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(cache_size_limit=8):
            model = _compile_cache_block(Block(), backend)
            worker = threading.Thread(target=run)
            worker.start()
            worker.join()
            result.result()
        assert widths == list(range(2, 16))
        assert "recompile_limit (8)" not in caplog.text
    finally:
        torch._dynamo.reset()


def test_fp8_pack_ring_reuse_growth_and_retirement():
    pool = LinearOutputOffloader(dtype_mode="fp8")
    stream = Mock(device=torch.device("cpu"))
    events = [object() for _ in range(5)]
    buffers = []
    for rows, event in zip((4, 3, 2, 7, 4), events, strict=True):
        x = torch.randn(rows, 259)
        expected = _pack_fp8(x)
        slot = pool._acquire_d2h_slot(expected.numel(), stream)
        view = slot.buf[: expected.numel()]
        assert _pack_fp8(x, out=view) is view
        assert torch.equal(view, expected)
        buffers.append(slot.buf)
        slot.d2h_event = event
    assert buffers[0] is buffers[2] is buffers[4]
    assert buffers[1] is not buffers[3] and buffers[3].numel() > buffers[1].numel()
    assert len(pool._d2h_slots) == 2
    assert pool.gpu_staging_bytes == buffers[3].nbytes + buffers[4].nbytes
    assert stream.wait_event.call_args_list == [call(e) for e in events[:3]]
    pool.prefetch_last_block()
    assert not pool._d2h_slots and pool.gpu_staging_bytes == 0
    assert stream.wait_event.call_args_list == [call(e) for e in events]
    slot = pool._acquire_d2h_slot(256, stream)
    slot.d2h_event = events[0]
    pool.begin_forward()
    pool.release_gpu_staging()
    assert not pool._d2h_slots and pool.gpu_staging_bytes == 0
    stream.wait_event.assert_called_with(events[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp8_d2h_varlen_then_prefetch():
    pool = LinearOutputOffloader(dtype_mode="fp8")
    handles = []
    for i, rows in enumerate((512, 256, 128, 513, 512)):
        x = torch.full((rows, 259), i + 1.0, device="cuda", dtype=torch.bfloat16)
        handles.append((pool.offload((1, 0, 0), "fc1", x), x))
        if i == 0:
            first = pool._d2h_slots[-1].buf.data_ptr()
        elif i % 2 == 0:
            assert pool._d2h_slots[-1].buf.data_ptr() == first
    assert len(pool._d2h_slots) == 2
    with torch.cuda.stream(torch.cuda.Stream()):
        pool.prefetch_last_block()
    assert not pool._d2h_slots
    for handle, expected in handles:
        torch.testing.assert_close(pool.materialize(handle), expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp8_cache_cross_stream_reuse_and_fallback():
    pool = LinearOutputOffloader(dtype_mode="fp8")
    readers = [torch.cuda.Stream(), torch.cuda.Stream()]
    pool.begin_forward()
    results = []
    for i in range(6):
        key = (1, 0, i)
        x = torch.full((256, 513), float(i + 1), device="cuda", dtype=torch.bfloat16)
        x[0, :3] = torch.tensor([float("inf"), -float("inf"), float("nan")], device="cuda")
        handles = [pool.offload(key, tag, x) for tag in ("out", "fc2")]
        pool.prefetch_block(key)
        for reader, h in zip(readers, handles, strict=True):
            with torch.cuda.stream(reader):
                results.append((pool.materialize(h), x))
        if i >= 2:
            pool.retire_active_block((1, 0, i - 2))
    assert pool.gpu_staging_fallbacks > 0
    for reader in readers:
        torch.cuda.current_stream().wait_stream(reader)
    for actual, expected in results:
        torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=0)
