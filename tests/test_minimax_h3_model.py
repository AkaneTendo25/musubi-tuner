import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from accelerate import init_empty_weights
from safetensors.torch import save_file

import musubi_tuner.minimax_h3.model as h3_model
import musubi_tuner.minimax_h3.model_loader as h3_model_loader
from musubi_tuner.minimax_h3.int8_convrot import (
    enable_int8_convrot,
    load_comfy_int8_convrot_state_dict,
    prepare_int8_convrot_modules,
    rotate_activation,
)
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3.model_loader import (
    H3_FP8_OPTIMIZATION_EXCLUDE_KEYS,
    H3_FP8_OPTIMIZATION_TARGET_KEYS,
    _merge_base_loras_into_int8_state_dict,
    _validate_base_lora_matches,
    build_block_swap_placement,
    resolve_transformer_checkpoint,
    validate_transformer_checkpoint,
)
from musubi_tuner.modules.convrot_int8_kernels import (
    dequantize_int8_convrot_weight,
    quantize_int8_convrot_weight,
)
from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
from musubi_tuner.modules.fp8_optimization_utils import apply_fp8_monkey_patch, optimize_state_dict_with_fp8


def _tiny_config(*, num_layers: int = 2) -> MiniMaxH3TransformerConfig:
    return MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=num_layers,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        text_dim=12,
        freq_dim=8,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    )


def test_h3_base_lora_merge_requantizes_each_int8_layer_once(monkeypatch):
    torch.manual_seed(7)
    group_size = 4
    model_key = "blocks.0.attn.qkv_proj.weight"
    lora_name = "lora_unet_blocks_0_attn_qkv_proj"
    base = torch.randn(8, 8)
    quantized, scale = quantize_int8_convrot_weight(base, group_size)
    state_dict = {
        model_key: quantized,
        "blocks.0.attn.qkv_proj.scale_weight": scale,
        "blocks.0.attn.qkv_proj.int8_convrot_groupsize": torch.tensor(group_size),
    }
    first = {
        f"{lora_name}.lora_down.weight": torch.randn(2, 8),
        f"{lora_name}.lora_up.weight": torch.randn(8, 2),
        f"{lora_name}.alpha": torch.tensor(1.0),
    }
    second = {
        f"{lora_name}.lora_down.weight": torch.randn(3, 8),
        f"{lora_name}.lora_up.weight": torch.randn(8, 3),
    }
    dequantized_base = dequantize_int8_convrot_weight(quantized, scale, group_size).float()
    expected = dequantized_base.clone()
    expected.addmm_(first[f"{lora_name}.lora_up.weight"], first[f"{lora_name}.lora_down.weight"], alpha=0.25)
    expected.addmm_(second[f"{lora_name}.lora_up.weight"], second[f"{lora_name}.lora_down.weight"], alpha=1.5)

    calls = 0
    original_quantize = h3_model_loader.quantize_int8_convrot_weight

    def counted_quantize(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_quantize(*args, **kwargs)

    monkeypatch.setattr(h3_model_loader, "quantize_int8_convrot_weight", counted_quantize)
    matched, requantized = _merge_base_loras_into_int8_state_dict(
        state_dict,
        [first, second],
        [0.5, 1.5],
        calc_device=torch.device("cpu"),
    )
    actual = dequantize_int8_convrot_weight(
        state_dict[model_key],
        state_dict["blocks.0.attn.qkv_proj.scale_weight"],
        group_size,
    ).float()

    assert matched == [1, 1]
    assert requantized == calls == 1
    assert state_dict[model_key].dtype is torch.int8
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.04)


def test_h3_base_lora_merge_warns_about_surplus_multipliers(caplog):
    # Stock musubi truncates silently; the merge stays compatible but says so.
    model_key = "final_layer.video_out.weight"
    lora_name = "lora_unet_final_layer_video_out"
    state_dict = {model_key: torch.randn(6, 8, dtype=torch.bfloat16)}
    lora = {
        f"{lora_name}.lora_down.weight": torch.randn(2, 8),
        f"{lora_name}.lora_up.weight": torch.randn(6, 2),
        f"{lora_name}.alpha": torch.tensor(1.0),
    }

    with caplog.at_level("WARNING"):
        matched, _ = _merge_base_loras_into_int8_state_dict(
            state_dict,
            [lora],
            [0.5, 1.5, 2.0],
            calc_device=torch.device("cpu"),
        )

    assert matched == [1]
    assert any("3 values for 1" in record.message for record in caplog.records)


def test_h3_base_lora_merge_preserves_floating_targets_in_mixed_checkpoint():
    torch.manual_seed(11)
    model_key = "final_layer.video_out.weight"
    lora_name = "lora_unet_final_layer_video_out"
    base = torch.randn(6, 8, dtype=torch.bfloat16)
    down = torch.randn(2, 8)
    up = torch.randn(6, 2)
    state_dict = {model_key: base.clone()}
    lora = {
        f"{lora_name}.lora_down.weight": down,
        f"{lora_name}.lora_up.weight": up,
        f"{lora_name}.alpha": torch.tensor(1.0),
    }
    expected = base.float().addmm(up, down, alpha=0.25).to(torch.bfloat16)

    matched, requantized = _merge_base_loras_into_int8_state_dict(
        state_dict,
        [lora],
        [0.5],
        calc_device=torch.device("cpu"),
    )

    assert matched == [1]
    assert requantized == 0
    assert state_dict[model_key].dtype is torch.bfloat16
    torch.testing.assert_close(state_dict[model_key], expected)


def test_h3_base_lora_validation_rejects_unpaired_and_unmatched_weights():
    model_keys = {"blocks.0.mlp.fc1.weight"}
    name = "lora_unet_blocks_0_mlp_fc1"
    with pytest.raises(ValueError, match="missing paired"):
        _validate_base_lora_matches(model_keys, [{f"{name}.lora_down.weight": torch.ones(2, 2)}])
    with pytest.raises(ValueError, match="did not match"):
        _validate_base_lora_matches(
            model_keys,
            [{"lora_unet_blocks_9_mlp_fc1.lora_down.weight": torch.ones(2, 2), "unused": torch.ones(1)}],
        )


def test_h3_low_ram_block_swap_placement_matches_offloader_policy():
    target = torch.device("cuda", 0)
    placement, offloaded = build_block_swap_placement(
        target_device=target,
        num_blocks=10,
        blocks_to_swap=4,
        h2d_only=True,
    )

    assert offloaded == (1, 3, 6, 8)
    assert placement("blocks.1.attn.qkv_proj.weight", target).type == "cpu"
    assert placement("blocks.2.attn.qkv_proj.weight", torch.device("cpu")) == target
    assert placement("token_refiner.blocks.0.attn.qkv_proj.weight", torch.device("cpu")) == target
    assert placement("final_layer.video_out.weight", torch.device("cpu")) == target

    classic, classic_offloaded = build_block_swap_placement(
        target_device=target,
        num_blocks=10,
        blocks_to_swap=4,
        h2d_only=False,
    )
    assert classic_offloaded == (6, 7, 8, 9)
    assert classic("blocks.6.mlp.fc1.weight", target).type == "cpu"


def test_h3_attention_auto_dispatch_threshold_is_shape_aware():
    assert not h3_model._cudnn_auto_workload_is_large(1023, 4096, 128)
    assert not h3_model._cudnn_auto_workload_is_large(1024, 1024, 128)
    assert h3_model._cudnn_auto_workload_is_large(1449, 1449, 128)


def test_h3_attention_auto_dispatch_is_opt_in_and_sdpa_only():
    model = MiniMaxH3Transformer(_tiny_config())
    attentions = [module for module in model.modules() if isinstance(module, h3_model.MiniMaxH3Attention)]

    assert attentions
    assert not any(module.auto_dispatch for module in attentions)

    model.enable_attention_auto_dispatch()

    assert all(module.auto_dispatch for module in attentions)

    flash_model = MiniMaxH3Transformer(_tiny_config(), attention_mode="flash")
    with pytest.raises(ValueError, match="requires SDPA"):
        flash_model.enable_attention_auto_dispatch()


def test_h3_attention_autotune_is_opt_in_and_sdpa_only():
    model = MiniMaxH3Transformer(_tiny_config())
    attentions = [module for module in model.modules() if isinstance(module, h3_model.MiniMaxH3Attention)]

    assert attentions
    assert not any(module.attn_autotune for module in attentions)

    model.enable_attention_autotune()

    assert all(module.attn_autotune for module in attentions)

    flash_model = MiniMaxH3Transformer(_tiny_config(), attention_mode="flash")
    with pytest.raises(ValueError, match="requires SDPA"):
        flash_model.enable_attention_autotune()


def test_h3_attention_autotune_cpu_falls_back_to_sdpa():
    torch.manual_seed(11)
    module = h3_model.MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5)
    reference = h3_model.MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5)
    reference.load_state_dict(module.state_dict())
    module.attn_autotune = True

    inputs = torch.randn(1, 16, 16)
    expected = reference(inputs)
    actual = module(inputs)

    torch.testing.assert_close(actual, expected)


def test_h3_attention_autotune_masked_calls_keep_plain_sdpa(monkeypatch):
    called = []

    def probe(query, key, value):
        called.append(True)
        return "torch"

    monkeypatch.setattr(h3_model, "_autotune_attention_choice", probe)
    module = h3_model.MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5)
    module.attn_autotune = True

    unmasked = torch.randn(1, 16, 16)
    module(unmasked)
    assert called  # unmasked call consults the probe

    called.clear()
    pairwise_mask = torch.ones(16, 16, dtype=torch.bool)
    module(unmasked, None, pairwise_mask)
    assert not called  # masked calls keep the exact SDPA path untouched

    def forbidden_priority(*_args, **_kwargs):
        raise AssertionError("CPU attention must not enter the cuDNN priority context")

    monkeypatch.setattr(h3_model, "sdpa_kernel", forbidden_priority)
    module = h3_model.MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5)
    module.auto_dispatch = True

    output = module(torch.randn(1, 16, 16))

    assert output.shape == (1, 16, 16)


def test_h3_attention_autotune_cache_key_uses_exact_batch_and_sequence_shape():
    base = torch.zeros(1, 16, 2, 8)
    same = torch.zeros(1, 16, 2, 8)
    other_batch = torch.zeros(2, 16, 2, 8)
    other_sequence = torch.zeros(1, 17, 2, 8)

    assert h3_model._attention_autotune_key(base, base) == h3_model._attention_autotune_key(same, same)
    assert h3_model._attention_autotune_key(base, base) != h3_model._attention_autotune_key(other_batch, other_batch)
    assert h3_model._attention_autotune_key(base, base) != h3_model._attention_autotune_key(other_sequence, other_sequence)


def test_h3_attention_autotune_evicts_rejected_backend_and_falls_back(monkeypatch):
    module = h3_model.MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5)
    reference = h3_model.MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5)
    reference.load_state_dict(module.state_dict())
    module.attn_autotune = True
    inputs = torch.randn(1, 16, 16)
    projected = module.qkv_proj(inputs).unflatten(-1, (3, module.heads, module.head_dim))
    query, key, _value = projected.unbind(2)
    cache_key = h3_model._attention_autotune_key(query, key)
    h3_model._ATTN_AUTOTUNE_CACHE[cache_key] = "flash"
    monkeypatch.setattr(h3_model, "_autotune_attention_choice", lambda *_args: "flash")

    def rejected(*_args, **_kwargs):
        raise RuntimeError("backend not supported for this workload")

    monkeypatch.setattr(h3_model, "musubi_attention", rejected)
    actual = module(inputs)

    torch.testing.assert_close(actual, reference(inputs))
    assert h3_model._ATTN_AUTOTUNE_CACHE[cache_key] == "torch"


def test_h3_attention_autotune_does_not_mask_unrelated_runtime_errors(monkeypatch):
    module = h3_model.MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5)
    module.attn_autotune = True
    monkeypatch.setattr(h3_model, "_autotune_attention_choice", lambda *_args: "flash")

    def failed(*_args, **_kwargs):
        raise RuntimeError("sentinel execution failure")

    monkeypatch.setattr(h3_model, "musubi_attention", failed)
    with pytest.raises(RuntimeError, match="sentinel execution failure"):
        module(torch.randn(1, 16, 16))


def _fake_varlen_attention(query, key, value, cu_q, cu_k, _max_q, _max_k):
    """Reference varlen: per-segment SDPA over the flat [total, heads, dim] layout."""
    outputs = []
    for row in range(cu_q.shape[0] - 1):
        qs, qe = int(cu_q[row]), int(cu_q[row + 1])
        ks, ke = int(cu_k[row]), int(cu_k[row + 1])
        out = F.scaled_dot_product_attention(
            query[qs:qe].transpose(0, 1).unsqueeze(0),
            key[ks:ke].transpose(0, 1).unsqueeze(0),
            value[ks:ke].transpose(0, 1).unsqueeze(0),
        )
        outputs.append(out.transpose(1, 2).squeeze(0))
    return torch.cat(outputs)


def test_h3_varlen_padding_is_opt_in():
    model = MiniMaxH3Transformer(_tiny_config())
    attentions = [module for module in model.modules() if isinstance(module, h3_model.MiniMaxH3Attention)]

    assert attentions
    assert not any(module.varlen_padding for module in attentions)

    model.enable_varlen_padding()

    assert all(module.varlen_padding for module in attentions)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_h3_varlen_padding_matches_masked_forward(monkeypatch, checkpointed):
    torch.manual_seed(2)
    calls = []
    monkeypatch.setattr(h3_model, "flash_attn_varlen_func", lambda *a: (calls.append(a), _fake_varlen_attention(*a))[1])
    monkeypatch.setattr(h3_model, "_flash_varlen_supported", lambda _query: True)

    model = MiniMaxH3Transformer(_tiny_config())
    template = _tiny_inputs()
    tags_a = template["token_tags"]
    tags_b = template["token_tags"].clone()
    tags_b[2] = -1
    batched = {
        "video_hidden_states": torch.randn(2, 2, 16, generator=torch.Generator().manual_seed(7)),
        "audio_hidden_states": torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(8)),
        "encoder_hidden_states": torch.randn(2, 3, 12, generator=torch.Generator().manual_seed(9)),
        "timestep": template["timestep"],
        "timestep_indices": template["timestep_indices"],
        "token_tags": torch.stack([tags_a, tags_b]),
        "token_tags_have_padding": True,
        "position_ids": template["position_ids"],
        "video_indices": template["video_indices"],
        "audio_indices": template["audio_indices"],
        "text_indices": template["text_indices"],
    }

    assert model._prepare_packed(**batched).attention_mask_is_padding
    caller_mask = torch.ones(2, 1, 9, dtype=torch.bool)
    assert not model._prepare_packed(**batched, attention_mask=caller_mask).attention_mask_is_padding
    masked = model(**batched)
    model.enable_varlen_padding()
    assert model._prepare_packed(**batched, attention_mask=caller_mask).varlen_metadata is None
    with h3_model.batched_text_padding((0, 1)), monkeypatch.context() as patch:
        if hasattr(torch, "nonzero_static"):
            patch.setattr(torch.Tensor, "nonzero", lambda *a, **kw: pytest.fail("dynamic compaction with known lengths"))
            patch.setattr(torch.Tensor, "__int__", lambda *a: pytest.fail("host read with known lengths"))
        metadata = model._prepare_packed(**batched).varlen_metadata
    assert metadata.flat_index.tolist() == [index for index in range(18) if index != 11]
    assert metadata.cu_seqlens.tolist() == [0, 9, 17]
    assert metadata.max_seqlen == 9
    if checkpointed:
        model.enable_gradient_checkpointing()
    operations = []
    nonzero, cumsum = torch.Tensor.nonzero, torch.Tensor.cumsum

    def counted_nonzero(tensor, *args, **kwargs):
        operations.append("nonzero")
        return nonzero(tensor, *args, **kwargs)

    def counted_cumsum(tensor, *args, **kwargs):
        operations.append("cumsum")
        return cumsum(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "nonzero", counted_nonzero)
    monkeypatch.setattr(torch.Tensor, "cumsum", counted_cumsum)
    varlen = model(**batched)
    (varlen.video.sum() + varlen.audio.sum()).backward()

    assert operations == ["nonzero", "cumsum"]
    assert len(calls) == len(model.blocks) * (2 if checkpointed else 1)
    cu_q, cu_k = calls[0][3], calls[0][4]
    assert all(call[3] is cu_q and call[4] is cu_k and call[5:] == (9, 9) for call in calls)
    assert cu_q.dtype == torch.int32
    assert cu_q.tolist() == [0, 9, 17]  # row B drops its padded tag row
    torch.testing.assert_close(varlen.video, masked.video)
    torch.testing.assert_close(varlen.audio, masked.audio)


def test_h3_varlen_padding_pairwise_mask_keeps_sdpa(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("pairwise masks must not enter the varlen path")

    monkeypatch.setattr(h3_model, "flash_attn_varlen_func", forbidden)
    model = MiniMaxH3Transformer(_tiny_config())
    model.enable_varlen_padding()

    output = model(**_tiny_inputs(), attention_mask=torch.tril(torch.ones(9, 9, dtype=torch.bool)))

    assert output.video.shape == (1, 2, 16)


def test_h3_varlen_padding_without_flash_attn_falls_back(monkeypatch):
    monkeypatch.setattr(h3_model, "flash_attn_varlen_func", None)
    model = MiniMaxH3Transformer(_tiny_config())
    model.enable_varlen_padding()

    inputs = _tiny_inputs()
    inputs["token_tags"] = inputs["token_tags"].unsqueeze(0).expand(2, -1).clone()
    inputs["token_tags"][1, 2] = -1
    inputs["token_tags_have_padding"] = True
    for key in ("video_hidden_states", "audio_hidden_states", "encoder_hidden_states"):
        inputs[key] = inputs[key].expand(2, -1, -1).clone()

    output = model(**inputs)

    assert output.video.shape == (2, 2, 16)


def test_h3_varlen_padding_with_flash_attn_falls_back_for_cpu(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("CPU tensors must not enter the FlashAttention varlen path")

    monkeypatch.setattr(h3_model, "flash_attn_varlen_func", forbidden)
    model = MiniMaxH3Transformer(_tiny_config())
    model.enable_varlen_padding()
    inputs = _tiny_inputs()
    inputs["token_tags"] = inputs["token_tags"].unsqueeze(0).expand(2, -1).clone()
    inputs["token_tags"][1, 2] = -1
    inputs["token_tags_have_padding"] = True
    for key in ("video_hidden_states", "audio_hidden_states", "encoder_hidden_states"):
        inputs[key] = inputs[key].expand(2, -1, -1).clone()

    output = model(**inputs)

    assert output.video.shape == (2, 2, 16)


def test_h3_fused_qk_norm_rope_cpu_falls_back_exactly():
    torch.manual_seed(12)
    reference = MiniMaxH3Transformer(_tiny_config(num_layers=1))
    fused = MiniMaxH3Transformer(_tiny_config(num_layers=1))
    fused.load_state_dict(reference.state_dict())
    fused.requires_grad_(False)
    fused.enable_fused_qk_norm_rope()
    inputs = _tiny_inputs()

    expected = reference(**inputs)
    actual = fused(**inputs)

    torch.testing.assert_close(actual.video, expected.video)
    torch.testing.assert_close(actual.audio, expected.audio)
    assert all(module.fused_qk_norm_rope for module in fused.modules() if isinstance(module, h3_model.MiniMaxH3Attention))


def test_h3_fused_indexed_adaln_cpu_falls_back_exactly():
    torch.manual_seed(13)
    reference = MiniMaxH3Transformer(_tiny_config(num_layers=1)).requires_grad_(False)
    fused = MiniMaxH3Transformer(_tiny_config(num_layers=1)).requires_grad_(False)
    fused.load_state_dict(reference.state_dict())
    fused.enable_fused_indexed_adaln()
    inputs = _tiny_inputs()

    expected = reference(**inputs)
    actual = fused(**inputs)

    torch.testing.assert_close(actual.video, expected.video)
    torch.testing.assert_close(actual.audio, expected.audio)
    assert all(block.fused_indexed_adaln for block in fused.blocks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
def test_h3_fused_indexed_adaln_forward_and_input_gradient_match_eager():
    from musubi_tuner.minimax_h3.triton_kernels import try_fused_indexed_adaln_rmsnorm

    torch.manual_seed(14)
    dtype = torch.bfloat16
    x = torch.randn(1, 37, 128, device="cuda", dtype=dtype)
    weight = torch.randn(128, device="cuda", dtype=dtype)
    modulation = torch.randn(5, 256, device="cuda", dtype=dtype)
    modulation[:, 128:].mul_(0.1)
    shift, scale = modulation.chunk(2, dim=-1)
    indices = torch.randint(0, 5, (37,), device="cuda")
    upstream = torch.randn_like(x)
    eager_x = x.detach().clone().requires_grad_(True)
    fused_x = x.detach().clone().requires_grad_(True)

    eager = torch.nn.functional.rms_norm(eager_x, (128,), weight, 1e-5)
    eager = eager * (1 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    fused = try_fused_indexed_adaln_rmsnorm(fused_x, weight, shift, scale, indices, 1e-5)

    assert fused is not None
    assert not shift.is_contiguous() and not scale.is_contiguous()
    torch.autograd.backward(eager, upstream)
    torch.autograd.backward(fused, upstream)
    torch.testing.assert_close(fused, eager, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(fused_x.grad, eager_x.grad, rtol=3e-2, atol=3e-2)


def test_h3_fused_swiglu_cpu_falls_back_exactly():
    torch.manual_seed(15)
    reference = MiniMaxH3Transformer(_tiny_config(num_layers=1)).requires_grad_(False)
    fused = MiniMaxH3Transformer(_tiny_config(num_layers=1)).requires_grad_(False)
    fused.load_state_dict(reference.state_dict())
    fused.enable_fused_swiglu()
    inputs = _tiny_inputs()

    expected = reference(**inputs)
    actual = fused(**inputs)

    torch.testing.assert_close(actual.video, expected.video)
    torch.testing.assert_close(actual.audio, expected.audio)
    feed_forwards = [module for module in fused.modules() if isinstance(module, h3_model.MiniMaxH3FeedForward)]
    assert feed_forwards and all(module.fused_swiglu for module in feed_forwards)


def test_h3_chunked_swiglu_matches_unchunked_forward_and_gradient():
    torch.manual_seed(16)
    reference = h3_model.MiniMaxH3FeedForward(hidden_size=16, ffn_dim=24)
    chunked = h3_model.MiniMaxH3FeedForward(hidden_size=16, ffn_dim=24)
    chunked.load_state_dict(reference.state_dict())
    chunked.chunk_rows = 5
    expected_input = torch.randn(2, 13, 16, requires_grad=True)
    actual_input = expected_input.detach().clone().requires_grad_(True)

    expected = reference(expected_input)
    actual = chunked(actual_input)
    torch.autograd.backward(expected, torch.ones_like(expected))
    torch.autograd.backward(actual, torch.ones_like(actual))

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    torch.testing.assert_close(chunked.fc1.weight.grad, reference.fc1.weight.grad)
    torch.testing.assert_close(chunked.fc2.weight.grad, reference.fc2.weight.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
def test_h3_fused_swiglu_forward_and_gradient_match_eager():
    from musubi_tuner.minimax_h3.triton_kernels import try_fused_swiglu

    torch.manual_seed(16)
    projected = torch.randn(2, 37, 512, device="cuda", dtype=torch.bfloat16)
    upstream = torch.randn(2, 37, 256, device="cuda", dtype=torch.bfloat16)
    eager_x = projected.detach().clone().requires_grad_(True)
    fused_x = projected.detach().clone().requires_grad_(True)
    gate, value = eager_x.chunk(2, dim=-1)
    eager = torch.nn.functional.silu(gate) * value
    fused = try_fused_swiglu(fused_x)

    assert fused is not None
    torch.autograd.backward(eager, upstream)
    torch.autograd.backward(fused, upstream)
    torch.testing.assert_close(fused, eager, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(fused_x.grad, eager_x.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SDPA")
def test_h3_attention_auto_dispatch_runs_cudnn_priority_forward_backward(monkeypatch):
    original_sdpa_kernel = h3_model.sdpa_kernel
    calls = []

    def recorded_priority(backends, *, set_priority=False):
        calls.append((backends, set_priority))
        return original_sdpa_kernel(backends, set_priority=set_priority)

    monkeypatch.setattr(h3_model, "sdpa_kernel", recorded_priority)
    monkeypatch.setattr(h3_model, "_CUDNN_AUTO_WORK_THRESHOLD", 1)
    monkeypatch.setattr(h3_model, "_CUDNN_AUTO_MIN_SEQUENCE", 1)
    module = h3_model.MiniMaxH3Attention(hidden_size=128, heads=1, head_dim=128, qk_norm_eps=1e-5).cuda().bfloat16()
    module.auto_dispatch = True
    hidden_states = torch.randn(1, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    output = module(hidden_states)
    output.float().square().mean().backward()

    assert calls and calls[0][1] is True
    assert torch.isfinite(output).all()
    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()


def _tiny_inputs(*, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    return {
        "video_hidden_states": torch.randn(1, 2, 16, dtype=dtype),
        "audio_hidden_states": torch.randn(1, 4, 8, dtype=dtype),
        "encoder_hidden_states": torch.randn(1, 3, 12, dtype=dtype),
        "timestep": torch.tensor([0.25, 0.75]),
        "timestep_indices": torch.tensor([0, 0, 0, 1, 1, 1, 1, 0, 0]),
        "token_tags": torch.tensor([1, 1, 1, 2, 2, 2, 2, 0, 0]),
        "position_ids": torch.arange(27, dtype=torch.float32).reshape(9, 3) / 10,
        "video_indices": torch.tensor([7, 8]),
        "audio_indices": torch.tensor([3, 4, 5, 6]),
        "text_indices": torch.tensor([0, 1, 2]),
    }


def test_native_h3_model_matches_released_full_checkpoint_key_count():
    with init_empty_weights(include_buffers=True):
        model = MiniMaxH3Transformer()
    state_dict = model.state_dict()

    assert len(state_dict) == 535
    assert state_dict["blocks.0.attn.qkv_proj.weight"].shape == (21504, 5376)
    assert state_dict["blocks.49.adaln_proj.linear.weight"].shape == (96768, 2688)
    assert state_dict["token_refiner.blocks.1.mlp.fc1.weight"].shape == (28672, 5376)
    assert state_dict["rope.inv_freq"].shape == (16,)


def test_native_h3_tiny_forward_and_backward():
    torch.manual_seed(1)
    config = _tiny_config()
    model = MiniMaxH3Transformer(config)
    output = model(**_tiny_inputs())

    assert output.video.shape == (1, 2, 16)
    assert output.audio.shape == (1, 4, 8)
    loss = output.video.square().mean() + output.audio.square().mean()
    loss.backward()
    gradient = model.blocks[0].attn.qkv_proj.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA activation offload")
def test_h3_checkpoint_input_cpu_offload_preserves_forward_and_gradients():
    torch.manual_seed(17)
    reference = MiniMaxH3Transformer(_tiny_config()).cuda()
    offloaded = MiniMaxH3Transformer(_tiny_config()).cuda()
    offloaded.load_state_dict(reference.state_dict())
    reference.enable_gradient_checkpointing(False)
    offloaded.enable_gradient_checkpointing(True)
    offloaded.set_activation_cpu_offload_pin_memory(True)

    reference_inputs = {key: value.cuda() for key, value in _tiny_inputs().items()}
    offloaded_inputs = {key: value.clone() for key, value in reference_inputs.items()}
    reference_inputs["video_hidden_states"].requires_grad_(True)
    offloaded_inputs["video_hidden_states"].requires_grad_(True)

    expected = reference(**reference_inputs)
    actual = offloaded(**offloaded_inputs)
    (expected.video.square().mean() + expected.audio.square().mean()).backward()
    (actual.video.square().mean() + actual.audio.square().mean()).backward()

    torch.testing.assert_close(actual.video, expected.video)
    torch.testing.assert_close(actual.audio, expected.audio)
    torch.testing.assert_close(
        offloaded_inputs["video_hidden_states"].grad,
        reference_inputs["video_hidden_states"].grad,
    )
    torch.testing.assert_close(
        offloaded.blocks[0].attn.qkv_proj.weight.grad,
        reference.blocks[0].attn.qkv_proj.weight.grad,
    )
    assert offloaded.activation_cpu_offload_pin_memory


def test_h3_partial_gradient_checkpointing_targets_last_blocks(monkeypatch):
    model = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    model.enable_gradient_checkpointing()
    model.set_gradient_checkpointing_blocks(2)
    original = model._checkpointed_block
    seen = []

    def recorded(block, *args):
        seen.append(next(index for index, candidate in enumerate(model.blocks) if candidate is block))
        return original(block, *args)

    monkeypatch.setattr(model, "_checkpointed_block", recorded)

    model(**_tiny_inputs())

    assert seen == [2, 3]


def test_h3_partial_gradient_checkpointing_matches_dense_gradients():
    torch.manual_seed(0)
    reference = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    partial = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    partial.load_state_dict(reference.state_dict())
    reference.enable_gradient_checkpointing()
    partial.enable_gradient_checkpointing()
    partial.set_gradient_checkpointing_blocks(2)

    inputs = _tiny_inputs()
    reference(**inputs).video.sum().backward()
    partial(**inputs).video.sum().backward()

    for (name, expected), (_, actual) in zip(reference.named_parameters(), partial.named_parameters()):
        if expected.grad is None:
            assert actual.grad is None, name
            continue
        torch.testing.assert_close(actual.grad, expected.grad, msg=name)


def test_h3_swapped_gradient_checkpointing_targets_streamed_blocks(monkeypatch):
    model = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    model.enable_gradient_checkpointing()
    model.set_gradient_checkpointing_swapped(True)
    model.blocks_to_swap = 2

    class StubOffloader:
        is_stream = [False, True, False, True]

        def wait_for_block(self, _index):
            pass

        def submit_move_blocks_forward(self, _blocks, _index):
            pass

    model.offloader = StubOffloader()
    original = model._checkpointed_block
    seen = []

    def recorded(block, *args):
        seen.append(next(index for index, candidate in enumerate(model.blocks) if candidate is block))
        return original(block, *args)

    monkeypatch.setattr(model, "_checkpointed_block", recorded)

    model(**_tiny_inputs())

    assert seen == [1, 3]


def test_h3_swapped_gradient_checkpointing_matches_dense_gradients():
    torch.manual_seed(0)
    reference = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    swapped = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    swapped.load_state_dict(reference.state_dict())
    reference.enable_gradient_checkpointing()
    swapped.enable_gradient_checkpointing()
    swapped.set_gradient_checkpointing_swapped(True)
    swapped.blocks_to_swap = 2

    class StubOffloader:
        is_stream = [False, True, False, True]

        def wait_for_block(self, _index):
            pass

        def submit_move_blocks_forward(self, _blocks, _index):
            pass

    swapped.offloader = StubOffloader()

    inputs = _tiny_inputs()
    reference(**inputs).video.sum().backward()
    swapped(**inputs).video.sum().backward()

    for (name, expected), (_, actual) in zip(reference.named_parameters(), swapped.named_parameters()):
        if expected.grad is None:
            assert actual.grad is None, name
            continue
        torch.testing.assert_close(actual.grad, expected.grad, msg=name)


def test_h3_swapped_gradient_checkpointing_requires_block_swap():
    model = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    model.enable_gradient_checkpointing()
    model.set_gradient_checkpointing_swapped(True)

    with pytest.raises(RuntimeError, match="requires block swap"):
        model(**_tiny_inputs())


def test_h3_partial_gradient_checkpointing_validates_depth():
    model = MiniMaxH3Transformer(_tiny_config(num_layers=4))

    with pytest.raises(ValueError, match=r"\[0, 4\]"):
        model.set_gradient_checkpointing_blocks(5)


def test_h3_final_layer_projects_only_requested_media_rows():
    model = MiniMaxH3Transformer(_tiny_config(num_layers=0))
    seen = {}

    def capture(name):
        def hook(_module, inputs, _output):
            seen[name] = inputs[0].shape[1]

        return hook

    model.final_layer.video_out.register_forward_hook(capture("video"))
    model.final_layer.audio_out.register_forward_hook(capture("audio"))

    output = model(**_tiny_inputs())

    assert seen == {"video": 2, "audio": 4}
    assert output.video.shape[1] == 2
    assert output.audio.shape[1] == 4


def test_h3_regional_compile_forward_backward_parity():
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer

    torch.manual_seed(11)
    config = _tiny_config(num_layers=1)
    reference = MiniMaxH3Transformer(config)
    compiled = MiniMaxH3Transformer(config)
    compiled.load_state_dict(reference.state_dict())
    args = SimpleNamespace(
        compile_backend="eager",
        compile_mode="default",
        compile_dynamic="false",
        compile_fullgraph=True,
        compile_cache_size_limit=None,
        compile_auto_cache_size_limit=True,
        compile_fallback_to_eager=False,
        inductor_config=None,
    )
    trainer = MiniMaxH3NetworkTrainer()
    trainer.blocks_to_swap = 0
    compiled = trainer.compile_transformer(args, compiled)

    reference_inputs = _tiny_inputs()
    compiled_inputs = {name: value.detach().clone() for name, value in reference_inputs.items()}
    reference_inputs["encoder_hidden_states"].requires_grad_(True)
    compiled_inputs["encoder_hidden_states"].requires_grad_(True)
    expected = reference(**reference_inputs)
    actual = compiled(**compiled_inputs)
    (expected.video.square().mean() + expected.audio.square().mean()).backward()
    (actual.video.square().mean() + actual.audio.square().mean()).backward()

    torch.testing.assert_close(actual.video, expected.video)
    torch.testing.assert_close(actual.audio, expected.audio)
    torch.testing.assert_close(compiled_inputs["encoder_hidden_states"].grad, reference_inputs["encoder_hidden_states"].grad)


def test_h3_scaled_fp8_scope_and_forward_backward():
    torch.manual_seed(2)
    config = _tiny_config()
    model = MiniMaxH3Transformer(config)
    fp32_prefixes = (
        "video_patch_proj.",
        "audio_patch_proj.",
        "time_embedder.",
        "final_layer.video_out.",
        "final_layer.audio_out.",
        "rope.",
    )
    state_dict = {
        name: tensor.detach().to(torch.float32 if name.startswith(fp32_prefixes) else torch.bfloat16).contiguous()
        for name, tensor in model.state_dict().items()
    }
    optimize_state_dict_with_fp8(
        state_dict,
        calc_device=torch.device("cpu"),
        target_layer_keys=H3_FP8_OPTIMIZATION_TARGET_KEYS,
        exclude_layer_keys=H3_FP8_OPTIMIZATION_EXCLUDE_KEYS,
    )
    apply_fp8_monkey_patch(model, state_dict, use_scaled_mm=False)
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.requires_grad_(False)

    scale_keys = sorted(key for key in state_dict if key.endswith(".scale_weight"))
    assert len(scale_keys) == config.num_layers * 5
    assert model.blocks[0].adaln_proj.linear.weight.dtype == torch.float8_e4m3fn
    assert model.blocks[0].adaln_proj.linear.scale_weight.dtype == torch.bfloat16
    assert model.blocks[0].norm1.weight.dtype == torch.bfloat16
    assert model.token_refiner.blocks[0].attn.qkv_proj.weight.dtype == torch.bfloat16
    assert model.condition_proj.weight.dtype == torch.bfloat16
    assert model.time_embedder.proj_in.weight.dtype == torch.float32

    inputs = _tiny_inputs(dtype=torch.bfloat16)
    inputs["encoder_hidden_states"].requires_grad_(True)
    output = model(**inputs)
    loss = output.video.float().square().mean() + output.audio.float().square().mean()
    loss.backward()

    assert torch.isfinite(output.video).all()
    assert torch.isfinite(output.audio).all()
    assert inputs["encoder_hidden_states"].grad is not None
    assert torch.isfinite(inputs["encoder_hidden_states"].grad).all()


def _quantize_tiny_h3_state(model: MiniMaxH3Transformer) -> dict[str, torch.Tensor]:
    fp32_prefixes = (
        "video_patch_proj.",
        "audio_patch_proj.",
        "time_embedder.",
        "final_layer.video_out.",
        "final_layer.audio_out.",
        "rope.",
    )
    state_dict = {
        name: tensor.detach().to(torch.float32 if name.startswith(fp32_prefixes) else torch.bfloat16).contiguous()
        for name, tensor in model.state_dict().items()
    }
    optimize_state_dict_with_fp8(
        state_dict,
        calc_device=torch.device("cpu"),
        target_layer_keys=H3_FP8_OPTIMIZATION_TARGET_KEYS,
        exclude_layer_keys=H3_FP8_OPTIMIZATION_EXCLUDE_KEYS,
    )
    return state_dict


def _load_tiny_h3_scaled_fp8(config: MiniMaxH3TransformerConfig, state_dict: dict[str, torch.Tensor]) -> MiniMaxH3Transformer:
    model = MiniMaxH3Transformer(config)
    cloned_state = {name: tensor.detach().clone() for name, tensor in state_dict.items()}
    apply_fp8_monkey_patch(model, cloned_state, use_scaled_mm=False)
    model.load_state_dict(cloned_state, strict=True, assign=True)
    model.requires_grad_(False)
    model.enable_gradient_checkpointing()
    return model


def test_h3_block_swap_uses_complete_offloader_lifecycle(monkeypatch):
    events = []

    class FakeOffloader:
        def prepare_block_devices_before_forward(self, blocks):
            events.append(("prepare", len(blocks)))

        def wait_for_block(self, block_index):
            events.append(("wait", block_index))

        def submit_move_blocks_forward(self, blocks, block_index):
            events.append(("submit", block_index, len(blocks)))

        def set_forward_only(self, value):
            events.append(("forward_only", value))

        def offload_to_cpu(self, blocks):
            events.append(("offload", len(blocks)))

    captured = {}

    def fake_create_offloader(block_type, blocks, num_blocks, blocks_to_swap, config):
        captured.update(
            block_type=block_type,
            blocks=blocks,
            num_blocks=num_blocks,
            blocks_to_swap=blocks_to_swap,
            config=config,
        )
        return FakeOffloader()

    monkeypatch.setattr(h3_model, "create_offloader", fake_create_offloader)
    config = _tiny_config(num_layers=4)
    model = MiniMaxH3Transformer(config)
    swap_config = BlockSwapConfig(device=torch.device("cpu"), supports_backward=True)

    model.enable_block_swap(2, swap_config)
    model.move_to_device_except_swap_blocks(torch.device("cpu"))
    model.prepare_block_swap_before_forward()
    model.switch_block_swap_for_inference()
    model.offload_block_swap_to_cpu()
    model.switch_block_swap_for_training()

    assert captured == {
        "block_type": "minimax-h3-block",
        "blocks": model.blocks,
        "num_blocks": 4,
        "blocks_to_swap": 2,
        "config": swap_config,
    }
    assert events[:6] == [
        ("prepare", 4),
        ("forward_only", True),
        ("prepare", 4),
        ("offload", 4),
        ("forward_only", False),
        ("prepare", 4),
    ]

    events.clear()
    model(**_tiny_inputs())
    assert events == [
        ("wait", 0),
        ("submit", 0, 4),
        ("wait", 1),
        ("submit", 1, 4),
        ("wait", 2),
        ("submit", 2, 4),
        ("wait", 3),
        ("submit", 3, 4),
    ]


def test_h3_block_swap_requires_two_resident_blocks(monkeypatch):
    monkeypatch.setattr(h3_model, "create_offloader", lambda *args, **kwargs: SimpleNamespace())
    model = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    config = BlockSwapConfig(device=torch.device("cpu"), supports_backward=True)

    with pytest.raises(ValueError, match="cannot swap more than 2"):
        model.enable_block_swap(3, config)


def test_h3_layer_streaming_allows_every_block_to_be_offloaded(monkeypatch):
    captured = {}

    def fake_create_offloader(block_type, blocks, num_blocks, blocks_to_swap, config):
        captured.update(num_blocks=num_blocks, blocks_to_swap=blocks_to_swap, config=config)
        return SimpleNamespace()

    monkeypatch.setattr(h3_model, "create_offloader", fake_create_offloader)
    model = MiniMaxH3Transformer(_tiny_config(num_layers=4))
    config = BlockSwapConfig(
        device=torch.device("cuda"),
        supports_backward=True,
        h2d_only=True,
        granularity="layer",
    )

    model.enable_block_swap(4, config)

    assert captured == {"num_blocks": 4, "blocks_to_swap": 4, "config": config}


def test_h3_h2d_only_block_swap_requires_gradient_checkpointing():
    args = SimpleNamespace(
        block_swap_h2d_only=True,
        block_swap_ring_size=2,
        use_pinned_memory_for_block_swap=False,
        gradient_checkpointing=False,
    )

    with pytest.raises(ValueError, match="requires --gradient_checkpointing"):
        BlockSwapConfig.from_args(args, torch.device("cpu"), supports_backward=True)


def test_layer_granularity_requires_h2d_only():
    args = SimpleNamespace(
        block_swap_h2d_only=False,
        block_swap_ring_size=2,
        block_swap_granularity="layer",
        use_pinned_memory_for_block_swap=False,
        gradient_checkpointing=True,
    )

    with pytest.raises(ValueError, match="requires --block_swap_h2d_only"):
        BlockSwapConfig.from_args(args, torch.device("cuda"), supports_backward=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the real block offloaders")
@pytest.mark.parametrize(
    ("h2d_only", "ring_size", "use_pinned_memory", "granularity", "blocks_to_swap"),
    [
        (False, 2, False, "block", 2),
        (True, 1, False, "block", 2),
        (True, 2, False, "block", 2),
        (True, 2, True, "block", 2),
        (True, 1, False, "layer", 4),
        (True, 2, True, "layer", 4),
    ],
)
def test_h3_real_block_swap_forward_backward_parity(h2d_only, ring_size, use_pinned_memory, granularity, blocks_to_swap):
    torch.manual_seed(3)
    device = torch.device("cuda")
    config = _tiny_config(num_layers=4)
    source = MiniMaxH3Transformer(config)
    source_state = {name: tensor.detach().clone() for name, tensor in source.state_dict().items()}
    source_inputs = _tiny_inputs()
    del source

    reference = MiniMaxH3Transformer(config).to(device)
    reference.load_state_dict(source_state, strict=True)
    reference.requires_grad_(False)
    reference.enable_gradient_checkpointing()
    reference_inputs = {
        key: value.to(device).requires_grad_(key == "encoder_hidden_states") if value.is_floating_point() else value.to(device)
        for key, value in source_inputs.items()
    }
    reference_output = reference(**reference_inputs)
    reference_loss = reference_output.video.square().mean() + reference_output.audio.square().mean()
    reference_loss.backward()
    reference_video = reference_output.video.detach().clone()
    reference_audio = reference_output.audio.detach().clone()
    reference_gradient = reference_inputs["encoder_hidden_states"].grad.detach().clone()
    del reference, reference_inputs, reference_output, reference_loss
    torch.cuda.empty_cache()

    swapped = MiniMaxH3Transformer(config)
    swapped.load_state_dict(source_state, strict=True)
    swapped.requires_grad_(False)
    swapped.enable_gradient_checkpointing()
    args = SimpleNamespace(
        block_swap_h2d_only=h2d_only,
        block_swap_ring_size=ring_size,
        block_swap_granularity=granularity,
        use_pinned_memory_for_block_swap=use_pinned_memory,
        gradient_checkpointing=True,
    )
    swap_config = BlockSwapConfig.from_args(args, device, supports_backward=True)
    swapped.enable_block_swap(blocks_to_swap, swap_config)
    swapped.move_to_device_except_swap_blocks(device)
    swapped.prepare_block_swap_before_forward()
    swapped.switch_block_swap_for_inference()
    with torch.no_grad():
        sample_inputs = {key: value.to(device) for key, value in source_inputs.items()}
        sample_output = swapped(**sample_inputs)
    torch.testing.assert_close(sample_output.video, reference_video)
    torch.testing.assert_close(sample_output.audio, reference_audio)
    del sample_inputs, sample_output

    swapped.offload_block_swap_to_cpu()
    assert all(parameter.device.type == "cpu" for parameter in swapped.parameters())
    if hasattr(swapped.offloader, "ring_flat"):
        assert swapped.offloader.ring_flat is None
    swapped.move_to_device_except_swap_blocks(device)
    swapped.switch_block_swap_for_training()
    swapped_inputs = {
        key: value.to(device).requires_grad_(key == "encoder_hidden_states") if value.is_floating_point() else value.to(device)
        for key, value in source_inputs.items()
    }
    swapped_output = swapped(**swapped_inputs)
    swapped_loss = swapped_output.video.square().mean() + swapped_output.audio.square().mean()
    swapped_loss.backward()
    torch.cuda.synchronize()

    torch.testing.assert_close(swapped_output.video, reference_video)
    torch.testing.assert_close(swapped_output.audio, reference_audio)
    torch.testing.assert_close(swapped_inputs["encoder_hidden_states"].grad, reference_gradient)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the real block offloaders")
@pytest.mark.parametrize(
    ("h2d_only", "use_pinned_memory", "granularity", "blocks_to_swap"),
    [(False, False, "block", 2), (True, False, "block", 2), (True, True, "block", 2), (True, True, "layer", 4)],
)
def test_h3_scaled_fp8_block_swap_forward_backward_parity(h2d_only, use_pinned_memory, granularity, blocks_to_swap):
    torch.manual_seed(4)
    device = torch.device("cuda")
    config = _tiny_config(num_layers=4)
    source = MiniMaxH3Transformer(config)
    quantized_state = _quantize_tiny_h3_state(source)
    source_inputs = _tiny_inputs(dtype=torch.bfloat16)
    del source

    reference = _load_tiny_h3_scaled_fp8(config, quantized_state).to(device)
    reference_inputs = {
        key: value.to(device).requires_grad_(key == "encoder_hidden_states") if value.is_floating_point() else value.to(device)
        for key, value in source_inputs.items()
    }
    reference_output = reference(**reference_inputs)
    reference_loss = reference_output.video.square().mean() + reference_output.audio.square().mean()
    reference_loss.backward()
    reference_video = reference_output.video.detach().clone()
    reference_audio = reference_output.audio.detach().clone()
    reference_gradient = reference_inputs["encoder_hidden_states"].grad.detach().clone()
    del reference, reference_inputs, reference_output, reference_loss
    torch.cuda.empty_cache()

    swapped = _load_tiny_h3_scaled_fp8(config, quantized_state)
    args = SimpleNamespace(
        block_swap_h2d_only=h2d_only,
        block_swap_ring_size=2,
        block_swap_granularity=granularity,
        use_pinned_memory_for_block_swap=use_pinned_memory,
        gradient_checkpointing=True,
    )
    swap_config = BlockSwapConfig.from_args(args, device, supports_backward=True)
    swapped.enable_block_swap(blocks_to_swap, swap_config)
    swapped.move_to_device_except_swap_blocks(device)
    swapped.prepare_block_swap_before_forward()
    swapped.switch_block_swap_for_inference()
    with torch.no_grad():
        sample_inputs = {key: value.to(device) for key, value in source_inputs.items()}
        sample_output = swapped(**sample_inputs)
    torch.testing.assert_close(sample_output.video, reference_video)
    torch.testing.assert_close(sample_output.audio, reference_audio)
    del sample_inputs, sample_output

    swapped.offload_block_swap_to_cpu()
    assert all(parameter.device.type == "cpu" for parameter in swapped.parameters())
    if hasattr(swapped.offloader, "ring_flat"):
        assert swapped.offloader.ring_flat is None
    swapped.move_to_device_except_swap_blocks(device)
    swapped.switch_block_swap_for_training()
    swapped_inputs = {
        key: value.to(device).requires_grad_(key == "encoder_hidden_states") if value.is_floating_point() else value.to(device)
        for key, value in source_inputs.items()
    }
    swapped_output = swapped(**swapped_inputs)
    swapped_loss = swapped_output.video.square().mean() + swapped_output.audio.square().mean()
    swapped_loss.backward()
    torch.cuda.synchronize()

    torch.testing.assert_close(swapped_output.video, reference_video)
    torch.testing.assert_close(swapped_output.audio, reference_audio)
    torch.testing.assert_close(swapped_inputs["encoder_hidden_states"].grad, reference_gradient)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the cross-device FP8 scale regression")
def test_h3_scaled_fp8_forward_tolerates_cpu_scale_buffer():
    layer = torch.nn.Linear(4, 3, bias=True, device="cpu", dtype=torch.bfloat16)
    layer.weight = torch.nn.Parameter(layer.weight.to(torch.float8_e4m3fn), requires_grad=False)
    model = torch.nn.Sequential(layer)
    state_dict = {"0.scale_weight": torch.ones(3, 1, dtype=torch.bfloat16)}
    apply_fp8_monkey_patch(model, state_dict, use_scaled_mm=False)
    layer.scale_weight = state_dict["0.scale_weight"]

    output = layer(torch.ones(2, 4, device="cuda", dtype=torch.bfloat16))

    assert output.device.type == "cuda"


def test_h3_checkpoint_validator_accepts_exact_native_mixed_precision_layout(tmp_path: Path):
    config = _tiny_config()
    model = MiniMaxH3Transformer(config)
    fp32_prefixes = (
        "video_patch_proj.",
        "audio_patch_proj.",
        "time_embedder.",
        "final_layer.video_out.",
        "final_layer.audio_out.",
        "rope.",
    )
    state_dict = {
        name: tensor.detach().to(torch.float32 if name.startswith(fp32_prefixes) else torch.bfloat16).contiguous()
        for name, tensor in model.state_dict().items()
    }
    checkpoint_path = tmp_path / "minimax_h3_fl2va_bf16.safetensors"
    save_file(state_dict, checkpoint_path)

    tensor_count, parameter_count = validate_transformer_checkpoint(checkpoint_path, config)

    assert tensor_count == len(state_dict)
    assert parameter_count == sum(tensor.numel() for tensor in state_dict.values())
    assert resolve_transformer_checkpoint(checkpoint_path, "fl2va") == checkpoint_path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="low-RAM split placement requires CUDA")
def test_h3_loader_streams_resident_and_offloaded_blocks_to_final_devices(monkeypatch, tmp_path: Path):
    config = _tiny_config(num_layers=2)
    model = MiniMaxH3Transformer(config)
    fp32_prefixes = (
        "video_patch_proj.",
        "audio_patch_proj.",
        "time_embedder.",
        "final_layer.video_out.",
        "final_layer.audio_out.",
        "rope.",
    )
    state_dict = {
        name: tensor.detach().to(torch.float32 if name.startswith(fp32_prefixes) else torch.bfloat16).contiguous()
        for name, tensor in model.state_dict().items()
    }
    checkpoint = tmp_path / "minimax_h3_fl2va_bf16.safetensors"
    save_file(state_dict, checkpoint)
    monkeypatch.setattr(h3_model_loader, "infer_transformer_config", lambda *_args, **_kwargs: config)

    loaded = h3_model_loader.load_transformer(
        checkpoint,
        mode="fl2va",
        loading_device="cpu",
        quantization_device="cuda:0",
        target_device="cuda:0",
        blocks_to_swap=1,
        block_swap_h2d_only=True,
    )

    assert loaded.blocks[0].attn.qkv_proj.weight.device.type == "cuda"
    assert loaded.blocks[1].attn.qkv_proj.weight.device.type == "cpu"
    assert loaded.token_refiner.blocks[0].attn.qkv_proj.weight.device.type == "cuda"
    assert loaded.final_layer.video_out.weight.device.type == "cuda"


def test_h3_pruned_int8_convrot_checkpoint_contract_and_adapter_gradient(tmp_path: Path):
    torch.manual_seed(11)
    config = _tiny_config(num_layers=1)
    config = MiniMaxH3TransformerConfig(**{**config.__dict__, "time_embed_dim": 4, "adaln_t_table_size": 5})
    model = MiniMaxH3Transformer(config)
    fp32_prefixes = (
        "video_patch_proj.",
        "audio_patch_proj.",
        "final_layer.video_out.",
        "final_layer.audio_out.",
        "rope.",
        "adaln_t_table",
    )
    state_dict = {}
    for name, tensor in model.state_dict().items():
        dtype = (
            torch.float32 if name.startswith(fp32_prefixes) else torch.float16 if ".adaln_proj.linear." in name else torch.bfloat16
        )
        state_dict[name] = tensor.detach().to(dtype).contiguous()

    quantized_name = "blocks.0.attn.qkv_proj"
    weight = state_dict[f"{quantized_name}.weight"].float()
    rotated = rotate_activation(weight, 4)
    scale = (rotated.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
    state_dict[f"{quantized_name}.weight"] = (rotated / scale).round().clamp(-127, 127).to(torch.int8)
    state_dict[f"{quantized_name}.weight_scale"] = scale.float()
    marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
    state_dict[f"{quantized_name}.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
    checkpoint = tmp_path / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    save_file(state_dict, checkpoint)

    tensor_count, _ = validate_transformer_checkpoint(checkpoint, config)
    assert tensor_count == len(state_dict)

    loaded_state, quantized_layers = load_comfy_int8_convrot_state_dict(checkpoint, device=torch.device("cpu"))
    loaded = MiniMaxH3Transformer(config).requires_grad_(False)
    assert prepare_int8_convrot_modules(loaded, loaded_state) == quantized_layers == 1
    info = loaded.load_state_dict(loaded_state, strict=True, assign=True)
    assert not info.missing_keys and not info.unexpected_keys
    assert enable_int8_convrot(loaded) == 1

    inputs = _tiny_inputs()
    inputs["encoder_hidden_states"].requires_grad_(True)
    output = loaded(**inputs)
    (output.video.square().mean() + output.audio.square().mean()).backward()
    assert inputs["encoder_hidden_states"].grad is not None
    assert torch.isfinite(inputs["encoder_hidden_states"].grad).all()
    assert loaded.blocks[0].attn.qkv_proj.weight.grad is None


def test_h3_checkpoint_directory_resolution_keeps_existing_bf16_default(tmp_path: Path):
    model_dir = tmp_path / "diffusion_models"
    model_dir.mkdir()
    full = model_dir / "minimax_h3_fl2va_bf16.safetensors"
    pruned = model_dir / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    full.touch()
    pruned.touch()

    assert resolve_transformer_checkpoint(tmp_path, "fl2va") == full
    assert resolve_transformer_checkpoint(tmp_path, "fl2va", int8_convrot=True) == pruned


def test_h3_attention_mask_defaults_to_none_and_changes_nothing():
    torch.manual_seed(1)
    model = MiniMaxH3Transformer(_tiny_config())
    inputs = _tiny_inputs()

    without = model(**inputs)
    allow_all = torch.ones(9, 9, dtype=torch.bool)
    with_open_mask = model(**inputs, attention_mask=allow_all)

    torch.testing.assert_close(without.video, with_open_mask.video)
    torch.testing.assert_close(without.audio, with_open_mask.audio)


def test_h3_attention_mask_actually_restricts_attention():
    torch.manual_seed(1)
    model = MiniMaxH3Transformer(_tiny_config())
    inputs = _tiny_inputs()
    causal = torch.tril(torch.ones(9, 9, dtype=torch.bool))

    open_output = model(**inputs)
    causal_output = model(**inputs, attention_mask=causal)

    assert not torch.allclose(open_output.video, causal_output.video)


def test_h3_attention_mask_cannot_re_expose_padding():
    # The padding mask is applied on top of any caller topology, so a mask that
    # permits everything still cannot let real tokens attend to padding.
    torch.manual_seed(1)
    model = MiniMaxH3Transformer(_tiny_config())
    inputs = _tiny_inputs()
    inputs["token_tags"] = torch.tensor([1, 1, 1, 2, 2, 2, 2, 0, -1])

    padded = model(**inputs)
    with_open_mask = model(**inputs, attention_mask=torch.ones(9, 9, dtype=torch.bool))

    torch.testing.assert_close(padded.video, with_open_mask.video)


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        (torch.ones(9, 9, dtype=torch.float32), "boolean"),
        (torch.ones(4, 4, dtype=torch.bool), r"one of \(\(9, 9\),\)"),
    ],
)
def test_h3_attention_mask_is_validated(mask, message):
    model = MiniMaxH3Transformer(_tiny_config())

    with pytest.raises(ValueError, match=message):
        model(**_tiny_inputs(), attention_mask=mask)


def test_native_h3_batched_forward_matches_per_item_with_padded_tags():
    torch.manual_seed(2)
    model = MiniMaxH3Transformer(_tiny_config())
    template = _tiny_inputs()

    def item_inputs(seed: int, tags: torch.Tensor) -> dict:
        generator = torch.Generator().manual_seed(seed)
        return {
            "video_hidden_states": torch.randn(1, 2, 16, generator=generator),
            "audio_hidden_states": torch.randn(1, 4, 8, generator=generator),
            "encoder_hidden_states": torch.randn(1, 3, 12, generator=generator),
            "timestep": template["timestep"],
            "timestep_indices": template["timestep_indices"],
            "token_tags": tags,
            "token_tags_have_padding": bool((tags < 0).any()),
            "position_ids": template["position_ids"],
            "video_indices": template["video_indices"],
            "audio_indices": template["audio_indices"],
            "text_indices": template["text_indices"],
        }

    tags_a = template["token_tags"]
    tags_b = template["token_tags"].clone()
    tags_b[2] = -1
    solo_a = model(**item_inputs(11, tags_a))
    solo_b = model(**item_inputs(22, tags_b))

    a, b = item_inputs(11, tags_a), item_inputs(22, tags_b)
    batched = {
        "video_hidden_states": torch.cat([a["video_hidden_states"], b["video_hidden_states"]]),
        "audio_hidden_states": torch.cat([a["audio_hidden_states"], b["audio_hidden_states"]]),
        "encoder_hidden_states": torch.cat([a["encoder_hidden_states"], b["encoder_hidden_states"]]),
        "timestep": template["timestep"],
        "timestep_indices": template["timestep_indices"],
        "token_tags": torch.stack([tags_a, tags_b]),
        "token_tags_have_padding": True,
        "position_ids": template["position_ids"],
        "video_indices": template["video_indices"],
        "audio_indices": template["audio_indices"],
        "text_indices": template["text_indices"],
    }
    batched_out = model(**batched)

    assert batched_out.video.shape == (2, 2, 16)
    assert batched_out.audio.shape == (2, 4, 8)
    # The unpadded item sees exactly its solo attention (all its own rows); the
    # padded item's real rows see only real rows, matching its solo padding mask.
    torch.testing.assert_close(batched_out.video[0], solo_a.video[0])
    torch.testing.assert_close(batched_out.audio[0], solo_a.audio[0])
    torch.testing.assert_close(batched_out.video[1], solo_b.video[0])
    torch.testing.assert_close(batched_out.audio[1], solo_b.audio[0])

    # The batched path backpropagates into every item's media tokens.
    model.zero_grad(set_to_none=True)
    loss = batched_out.video.square().mean() + batched_out.audio.square().mean()
    loss.backward()
    gradient = model.blocks[0].attn.qkv_proj.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()


def _count_refiner_calls(model: MiniMaxH3Transformer, monkeypatch) -> list:
    calls = []
    # Count at the class level so this spy does not look like a LoRA patch.
    refiner_type = type(model.token_refiner)
    original = refiner_type.forward

    def counted(self, *args, **kwargs):
        if self is model.token_refiner:
            calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(refiner_type, "forward", counted)
    return calls


def test_h3_refiner_cache_reuses_identical_text_object(monkeypatch):
    torch.manual_seed(3)
    model = MiniMaxH3Transformer(_tiny_config())
    for param in model.parameters():
        param.requires_grad_(False)
    inputs = _tiny_inputs()
    calls = _count_refiner_calls(model, monkeypatch)

    first = model(**inputs)
    second = model(**inputs)

    assert len(calls) == 1
    torch.testing.assert_close(second.video, first.video)
    torch.testing.assert_close(second.audio, first.audio)


def test_h3_refiner_cache_misses_on_new_text_object(monkeypatch):
    torch.manual_seed(3)
    model = MiniMaxH3Transformer(_tiny_config())
    for param in model.parameters():
        param.requires_grad_(False)
    inputs = _tiny_inputs()
    cloned = {**inputs, "encoder_hidden_states": inputs["encoder_hidden_states"].clone()}
    calls = _count_refiner_calls(model, monkeypatch)

    first = model(**inputs)
    second = model(**cloned)

    assert len(calls) == 2
    torch.testing.assert_close(second.video, first.video)


def test_h3_refiner_cache_invalidates_on_input_change_and_trainability(monkeypatch):
    model = MiniMaxH3Transformer(_tiny_config())
    for param in model.parameters():
        param.requires_grad_(False)
    inputs = _tiny_inputs()
    calls = _count_refiner_calls(model, monkeypatch)

    model(**inputs)
    inputs["encoder_hidden_states"].add_(1)
    model(**inputs)
    assert len(calls) == 2

    model.condition_proj.weight.requires_grad_(True)
    model(**inputs)
    model(**inputs)
    assert len(calls) == 4

    model.condition_proj.weight.requires_grad_(False)
    model(**inputs)
    model(**inputs)
    assert len(calls) == 5


def test_h3_refiner_cache_disabled_when_refiner_trainable(monkeypatch):
    torch.manual_seed(3)
    model = MiniMaxH3Transformer(_tiny_config())
    inputs = _tiny_inputs()
    calls = _count_refiner_calls(model, monkeypatch)

    model(**inputs)
    model(**inputs)

    assert len(calls) == 2


def test_h3_refiner_cache_preserves_backward_graph():
    torch.manual_seed(3)
    model = MiniMaxH3Transformer(_tiny_config())
    inputs = _tiny_inputs()
    inputs["video_hidden_states"].requires_grad_(True)

    model(**inputs)
    second = model(**inputs)
    (second.video.square().mean() + second.audio.square().mean()).backward()

    assert inputs["video_hidden_states"].grad is not None
    assert torch.isfinite(inputs["video_hidden_states"].grad).all()


def test_h3_refiner_cache_bypasses_mutable_inference_text(monkeypatch):
    model = MiniMaxH3Transformer(_tiny_config()).requires_grad_(False).eval()
    text = _tiny_inputs()["encoder_hidden_states"]
    calls = _count_refiner_calls(model, monkeypatch)
    model._refined_text(text)
    assert model._refiner_cache is not None

    with torch.inference_mode():
        inference_text = text.clone()
        assert torch.is_inference(inference_text)
        first = model._refined_text(inference_text)
        assert model._refiner_cache is None
        inference_text.add_(1)
        second = model._refined_text(inference_text)
        assert not torch.equal(first, second)
        assert model._refiner_cache is None

    assert len(calls) == 3
    model._refined_text(text)
    model._refined_text(text)
    assert len(calls) == 4


def test_h3_varlen_keeps_queries_for_key_only_mask(monkeypatch):
    monkeypatch.setattr(h3_model, "_flash_varlen_supported", lambda _: True)
    monkeypatch.setattr(h3_model, "flash_attn_varlen_func", _fake_varlen_attention)
    attention = h3_model.MiniMaxH3Attention(1, 1, 1, 1e-5)
    attention.varlen_padding = True
    value = torch.tensor([1.0, 3.0]).view(1, 2, 1, 1)
    q = torch.zeros_like(value)
    mask = torch.tensor([[[True, False]]])
    actual = attention._attention_core(q, q, value, mask)
    torch.testing.assert_close(actual, torch.ones(1, 2, 1))
    padded = attention._attention_core(q, q, value, mask, attention_mask_is_padding=True)
    torch.testing.assert_close(padded, torch.tensor([[[1.0], [0.0]]]))


@pytest.mark.parametrize("offload", [False, True])
def test_h3_move_restores_blocks_after_oom(monkeypatch, offload):
    model = MiniMaxH3Transformer(_tiny_config())
    blocks = model.blocks
    original = list(blocks)
    model.blocks_to_swap = 1
    model.offloader = SimpleNamespace(offload_to_cpu=lambda blocks: None)
    model.layer_streaming = True

    def fail_move(device):
        assert len(model.blocks) == 0
        raise torch.OutOfMemoryError("test move")

    monkeypatch.setattr(model, "to", fail_move)
    monkeypatch.setattr(model, "_move_layer_streaming_non_linears", lambda _: pytest.fail("move failed"))
    with pytest.raises(torch.OutOfMemoryError, match="test move"):
        if offload:
            model.offload_block_swap_to_cpu()
        else:
            model.move_to_device_except_swap_blocks(torch.device("cpu"))
    assert model.blocks is blocks and list(model.blocks) == original


def test_h3_refiner_cache_tracks_frozen_state():
    model = MiniMaxH3Transformer(_tiny_config()).requires_grad_(False)
    model.condition_proj = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)

    class Refiner(torch.nn.Module):
        def forward(self, x, checkpoint):
            return x + self.offset

    model.token_refiner = Refiner()
    model.token_refiner.register_buffer("offset", torch.zeros(1))
    text = torch.ones(1, 1)
    with torch.no_grad():
        model.condition_proj.weight.fill_(1)
        first = model._refined_text(text)
        assert first.item() == 1 and model._refined_text(text) is first
        model.condition_proj.weight.fill_(2)
        assert model._refined_text(text).item() == 2
        model.token_refiner.offset.add_(1)
        updated = model._refined_text(text)
        assert updated.item() == 3
        model.token_refiner.eval()
        assert model._refined_text(text) is not updated
        model.condition_proj.load_state_dict({"weight": torch.ones(1, 1)})
        loaded = model._refined_text(text)
        assert loaded.item() == 2
    assert model._refined_text(text) is not loaded


@pytest.mark.parametrize("hook", [False, True])
def test_h3_refiner_cache_bypasses_external_adapter(monkeypatch, hook):
    model = MiniMaxH3Transformer(_tiny_config()).requires_grad_(False)
    text = _tiny_inputs()["encoder_hidden_states"]
    adapter = torch.nn.Parameter(torch.tensor(1.0))
    with torch.no_grad():
        base = model._refined_text(text)
    refiner = model.token_refiner
    original = refiner.forward
    if hook:
        refiner.register_forward_hook(lambda module, args, output: output + adapter)
    else:
        monkeypatch.setattr(refiner, "forward", lambda *args: original(*args) + adapter)
    with torch.no_grad():
        torch.testing.assert_close(model._refined_text(text), base + 1)
        adapter.fill_(2)
        torch.testing.assert_close(model._refined_text(text), base + 2)
    for _ in range(2):
        result = model._refined_text(text)
        assert model._refiner_cache is None
        assert torch.autograd.grad(result.sum(), adapter)[0].item() == result.numel()
