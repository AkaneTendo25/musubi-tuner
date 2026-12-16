"""CPU, random tiny-model tests only; never download checkpoint weights."""

import copy
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from musubi_tuner.kandinsky_s2v import (
    CACHE_VERSION,
    CachedS2VDataset,
    add_source_repo,
    cache_signature,
    conditioned_forward,
    flow_training_pair,
    require_local_weights,
    validate_cached_example,
)
from musubi_tuner.kandinsky_s2v_cache import read_manifest
from musubi_tuner.kandinsky_s2v_train_network import TrainingProgress, register_adapter_state_hooks, resume_signature, setup_parser
from musubi_tuner.kandinsky_s2v_training import S2VTrainingModel, block_swap_groups
from musubi_tuner.networks.lora_kandinsky_s2v import create_arch_network, create_arch_network_from_weights


@pytest.fixture
def config():
    source = os.environ.get("KANDINSKY_S2V_SOURCE")
    if source:
        add_source_repo(source)
    pytest.importorskip("kandinsky_s2v")
    from kandinsky_s2v.pipeline.config import S2VPipelineConfig

    return S2VPipelineConfig.model_validate(
        {
            "paths": {"dit": "unused", "vae": "unused", "qwen_omni": "unused", "clip": "unused"},
            "dit": {
                "in_visual_dim": 4,
                "out_visual_dim": 4,
                "in_text_dim": 12,
                "in_text_dim2": 6,
                "in_audio_dim": 8,
                "model_dim": 32,
                "ff_dim": 64,
                "time_dim": 16,
                "axes_dims": [4, 6, 6],
                "num_text_blocks": 1,
                "num_audio_blocks": 1,
                "num_visual_blocks": 2,
                "audio_inject_layers": [0],
                "frame_buckets": [1, 2, 4],
            },
            "generation": {"latent_frames": 8, "allowed_resolutions": [[64, 64]], "prompt": "talking", "negative_prompt": ""},
        }
    )


def example():
    return {
        "latents": torch.randn(8, 8, 8, 4),
        "reference": torch.randn(1, 8, 8, 4),
        "text": torch.randn(3, 12),
        "pooled": torch.randn(1, 6),
        "audio": torch.randn(29, 8),
    }


def make_model(cfg, checkpointing=False, activation_offload=False, state=None):
    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V

    dit = DiffusionTransformer3DS2V(**cfg.dit.model_dump(), attention_engine="sdpa")
    if state is not None:
        dit.load_state_dict(state)
    dit.requires_grad_(False)
    network = create_arch_network(1.0, 2, 2.0, None, [], dit)
    network.apply_to([], dit, apply_text_encoder=False)
    args = SimpleNamespace(
        blocks_to_swap=0, gradient_checkpointing=checkpointing, gradient_checkpointing_cpu_offload=activation_offload
    )
    return S2VTrainingModel(dit, network, cfg, args, "cpu")


def test_flow_sign_time_and_endpoints():
    clean = torch.tensor([1.0, -2.0])
    noise = torch.tensor([3.0, 4.0])
    noisy, target, sigma = flow_training_pair(clean, noise, torch.tensor(0.25), 3)
    assert sigma.item() == pytest.approx(0.5)
    torch.testing.assert_close(noisy, torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(target, torch.tensor([2.0, 6.0]))
    for u, expected in ((0.0, clean), (1.0, noise)):
        torch.testing.assert_close(flow_training_pair(clean, noise, torch.tensor(u), 10)[0], expected)
    with pytest.raises(ValueError, match="positive"):
        flow_training_pair(clean, noise, torch.tensor(0.5), 0)


def test_flow_time_matches_pinned_upstream(config):
    from kandinsky_s2v.core.algo.denoise_loop import shift_timesteps

    clean = torch.tensor([1.0, -2.0])
    noise = torch.tensor([3.0, 4.0])
    for uniform in (0.0, 0.125, 0.5, 1.0):
        noisy, target, sigma = flow_training_pair(clean, noise, torch.tensor(uniform), config.generation.scheduler_scale)
        expected = shift_timesteps(torch.tensor(uniform), config.generation.scheduler_scale)
        torch.testing.assert_close(sigma, expected)
        torch.testing.assert_close(noisy, clean.lerp(noise, expected))
        torch.testing.assert_close(target, torch.tensor([2.0, 6.0]))


def test_conditioning_matches_independent_native_dit_call(config):
    """Oracle: raw upstream DiT ABI, without our wrapper or its preparation helpers.

    Mirrors the first-chunk contract in pinned upstream pipeline.py/dit_forward:
    zero FramePack buffers, negative memory positions, reference index, aligned
    audio positions, and time in [0, 1000]. All tensors are tiny CPU FP32.
    """
    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V

    torch.manual_seed(101)
    dit = DiffusionTransformer3DS2V(**config.dit.model_dump(), attention_engine="sdpa").eval()
    sample = example()
    d = config.dit
    frames, height, width, channels = sample["latents"].shape
    memory, memory_positions = [], []
    bound = 0
    for bucket, coef in zip(d.frame_buckets, (d.patch_proj1x_coef, d.patch_proj2x_coef, d.patch_proj4x_coef), strict=True):
        h = height // (d.patch_size[1] * coef[1]) * (d.patch_size[1] * coef[1])
        w = width // (d.patch_size[2] * coef[2]) * (d.patch_size[2] * coef[2])
        memory.append(torch.zeros(bucket, h, w, channels))
        memory_positions.append(
            [
                torch.arange(-bound - bucket, -bound, coef[0]),
                torch.arange(0, h // d.patch_size[1], coef[1]),
                torch.arange(0, w // d.patch_size[2], coef[2]),
            ]
        )
        bound += bucket
    # 29 pixel frames map to 8 latent frames: one token, then seven groups of four.
    audio_positions = torch.tensor([0] + [frame for frame in range(1, 8) for _ in range(4)], dtype=torch.int32)
    sigma = torch.tensor(0.375)
    expected_args = (
        sample["latents"],
        sample["reference"],
        *reversed(memory),
        sample["text"],
        sample["audio"],
        sample["pooled"],
        torch.tensor([375.0]),
        [torch.arange(frames), torch.arange(height // d.patch_size[1]), torch.arange(width // d.patch_size[2])],
        [torch.tensor([d.index_rope_ref_image]), torch.arange(height // d.patch_size[1]), torch.arange(width // d.patch_size[2])],
        *reversed(memory_positions),
        torch.arange(sample["text"].shape[0]),
        audio_positions,
        config.generation.scale_factor,
        frames,
    )
    with torch.no_grad():
        expected = dit(*expected_args)
        captured = []
        handle = dit.register_forward_pre_hook(lambda module, args: captured.append(args))
        try:
            actual = conditioned_forward(dit, sample["latents"], sigma, sample, config)
        finally:
            handle.remove()
    assert len(captured) == 1
    torch.testing.assert_close(captured[0], expected_args, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected)


def test_zero_lora_optimizer_and_frozen_base_invariance(config):
    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V

    torch.manual_seed(102)
    base = DiffusionTransformer3DS2V(**config.dit.model_dump(), attention_engine="sdpa")
    initial_base = copy.deepcopy(base.state_dict())
    sample = example()
    sigma = torch.tensor(0.4)
    with torch.no_grad():
        expected = conditioned_forward(base, sample["latents"], sigma, sample, config)
    model = make_model(config, state=initial_base)
    torch.testing.assert_close(model(sample["latents"], sigma, sample), expected, rtol=0, atol=0)
    groups, _ = model.network.prepare_optimizer_params(0.001)
    optimizer = torch.optim.AdamW(groups)
    optimizer_ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    adapter_ids = {id(parameter) for parameter in model.network.parameters() if parameter.requires_grad}
    assert len(optimizer_ids) == len(set(optimizer_ids))
    assert set(optimizer_ids) == adapter_ids
    assert set(optimizer_ids).isdisjoint(id(parameter) for parameter in model.dit.parameters())
    assert not any(parameter.requires_grad for parameter in model.dit.parameters())
    initial_adapter = copy.deepcopy(model.network.state_dict())
    model(sample["latents"], sigma, sample).square().mean().backward()
    assert all(parameter.grad is None for parameter in model.dit.parameters())
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) for parameter in model.network.parameters())
    optimizer.step()
    assert any(not torch.equal(value, initial_adapter[key]) for key, value in model.network.state_dict().items())
    for key, value in model.dit.state_dict().items():
        torch.testing.assert_close(value, initial_base[key], rtol=0, atol=0)
    adapted = model(sample["latents"], sigma, sample)
    assert not torch.allclose(adapted, expected)
    model.network.set_multiplier(0.0)
    torch.testing.assert_close(model(sample["latents"], sigma, sample), expected, rtol=0, atol=0)


def test_block_swap_groups_keep_sparse_audio_layouts_separate():
    blocks = [SimpleNamespace(enable_audio=index % 3 == 0) for index in range(12)]
    groups = block_swap_groups(blocks, 8)
    assert sum(count for _, count in groups) == 8
    indices = []
    for group, count in groups:
        assert len({block.enable_audio for _, block in group}) == 1
        assert count <= len(group) - 2
        assert [index for index, _ in group] == sorted(index for index, _ in group)
        indices.extend(index for index, _ in group)
    assert len(indices) == len(set(indices))
    with pytest.raises(ValueError, match="two resident"):
        block_swap_groups(blocks, 9)


def test_manifest_requires_explicit_synchronized_sources(tmp_path):
    for name in ("video.mp4", "speech.wav", "reference.png"):
        (tmp_path / name).touch()
    path = tmp_path / "dataset.jsonl"
    path.write_text('{"video":"video.mp4","audio":"speech.wav","image":"reference.png","prompt":"talking"}\n')
    rows = read_manifest(path)
    assert rows[0]["video"] == str((tmp_path / "video.mp4").resolve())
    path.write_text('{"video":"video.mp4","audio":"speech.wav","prompt":"talking"}\n')
    with pytest.raises(ValueError, match="image"):
        read_manifest(path)


def test_cache_round_trip_and_wrong_timeline_rejected(config, tmp_path):
    sample = example()
    validate_cached_example(sample, config)
    path = tmp_path / "000000.safetensors"
    save_file(sample, str(path), metadata={"format": CACHE_VERSION, "signature": cache_signature(config)})
    dataset = CachedS2VDataset(tmp_path, config)
    torch.testing.assert_close(dataset[0]["latents"], sample["latents"])
    original_fingerprint = dataset.fingerprint
    sample["latents"][0] += 1
    save_file(sample, str(path), metadata={"format": CACHE_VERSION, "signature": cache_signature(config)})
    assert CachedS2VDataset(tmp_path, config).fingerprint != original_fingerprint
    sample["audio"] = sample["audio"][:-1]
    with pytest.raises(ValueError, match="one audio token"):
        validate_cached_example(sample, config)
    save_file(sample, str(path), metadata={"format": CACHE_VERSION, "signature": "wrong"})
    with pytest.raises(ValueError, match="Incompatible"):
        CachedS2VDataset(tmp_path, config)


def test_cache_signature_includes_encoder_and_text_settings(config):
    signature = cache_signature(config)
    for key in ("vae", "qwen_omni", "clip"):
        changed = config.model_copy(update={"paths": config.paths.model_copy(update={key: "different-encoder"})})
        assert cache_signature(changed) != signature
    changed = config.model_copy(update={"text": config.text.model_copy(update={"clip_max_length": 32})})
    assert cache_signature(changed) != signature


@pytest.mark.parametrize("model_path", ["organization/remote-model", "missing-model.safetensors"])
def test_training_rejects_nonlocal_weights_before_model_creation(config, monkeypatch, tmp_path, model_path):
    import musubi_tuner.kandinsky_s2v_train_network as trainer

    monkeypatch.chdir(tmp_path)
    cfg = config.model_copy(update={"paths": config.paths.model_copy(update={"dit": model_path})})
    with pytest.raises(FileNotFoundError, match="existing local model path"):
        require_local_weights(cfg, ("dit",))
    monkeypatch.setattr(trainer, "add_source_repo", lambda source: None)
    monkeypatch.setattr(trainer, "load_training_config", lambda path: cfg)
    # The gate must run even before dataset construction or Accelerator setup,
    # hence no model factory/Hub resolver can be reached on these paths.
    monkeypatch.setattr(trainer, "CachedS2VDataset", lambda *args: pytest.fail("Reached dataset before local-weight gate"))
    with pytest.raises(FileNotFoundError, match="existing local model path"):
        trainer.main(["--s2v_repo", "unused", "--model_config", "unused", "--cache_dir", "unused", "--output_dir", "unused"])
    local = tmp_path / "local.safetensors"
    local.touch()
    cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"dit": str(local)})})
    require_local_weights(cfg, ("dit",))


@pytest.mark.parametrize("activation_offload", [False, True])
@pytest.mark.parametrize("export_dtype", [torch.float32, torch.bfloat16])
def test_real_tiny_dit_checkpoint_gradient_parity_and_adapter_reload(config, tmp_path, activation_offload, export_dtype):
    torch.manual_seed(123)
    plain = make_model(config)
    initial_base = copy.deepcopy(plain.dit.state_dict())
    checked = make_model(config, True, activation_offload, initial_base)
    # Nonzero up weights exercise gradients through all adapter projections.
    for parameter in plain.network.parameters():
        if parameter.ndim >= 2:
            torch.nn.init.normal_(parameter, std=0.02)
    checked.network.load_state_dict(plain.network.state_dict())
    sample = example()
    sigma = torch.tensor(0.4)
    plain_out = plain(sample["latents"], sigma, sample)
    checked_out = checked(sample["latents"], sigma, sample)
    torch.testing.assert_close(plain_out, checked_out)
    plain_out.square().mean().backward()
    checked_out.square().mean().backward()
    assert any("cross_attention_v2a" in name for name, _ in plain.network.named_parameters())
    for (name, parameter), (other_name, other_parameter) in zip(
        plain.network.named_parameters(),
        checked.network.named_parameters(),
        strict=True,
    ):
        assert name == other_name
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, other_parameter.grad, atol=1e-6, rtol=1e-5)
    assert all(parameter.grad is None for parameter in plain.dit.parameters())
    optimizer = torch.optim.AdamW(plain.network.parameters(), lr=0.001)
    optimizer.step()
    path = tmp_path / "adapter.safetensors"
    plain.network.save_weights(str(path), export_dtype, {"ss_base_model_version": "kandinsky_s2v"})
    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V

    restored = DiffusionTransformer3DS2V(**config.dit.model_dump(), attention_engine="sdpa")
    restored.load_state_dict(initial_base)
    state = load_file(str(path))
    network = create_arch_network_from_weights(1.0, state, unet=restored, for_inference=True)
    network.apply_to([], restored, apply_text_encoder=False)
    network.load_state_dict(state, strict=True)
    # Calibrate the serialization oracle independently: round the in-memory
    # adapter to the export dtype and back to its CPU execution dtype. This
    # separates BF16 quantization from an incorrect export/load implementation.
    before_rounding = plain(sample["latents"], sigma, sample).detach()
    repeat = plain(sample["latents"], sigma, sample).detach()
    repeat_error = (before_rounding - repeat).abs().max().item()
    rounded = {key: value.to(export_dtype).to(value.dtype) for key, value in plain.network.state_dict().items()}
    plain.network.load_state_dict(rounded, strict=True)
    rounded_control = plain(sample["latents"], sigma, sample).detach()
    restored_output = conditioned_forward(restored, sample["latents"], sigma, sample, config)
    # Require normal FP32 execution tolerance against the correctly rounded
    # control, rather than bitwise parity with the unrounded trained adapter.
    torch.testing.assert_close(rounded_control, restored_output)
    quantization_error = (before_rounding - rounded_control).abs().max().item()
    eps = torch.finfo(before_rounding.dtype).eps
    torch.testing.assert_close(
        before_rounding,
        restored_output,
        rtol=0,
        atol=quantization_error + repeat_error + 8 * eps * max(1.0, before_rounding.abs().max().item()),
    )


def test_resume_contract_rejects_execution_changes(config):
    args = setup_parser().parse_args(
        ["--s2v_repo", "unused", "--model_config", "unused", "--cache_dir", "cache", "--output_dir", "out"]
    )
    signature = resume_signature(args, config, "dataset-a", 1)
    args.output_dir = "elsewhere"
    assert resume_signature(args, config, "dataset-a", 1) == signature
    args.gradient_accumulation_steps += 1
    assert resume_signature(args, config, "dataset-a", 1) != signature
    assert resume_signature(args, config, "dataset-b", 1) != signature
    assert resume_signature(args, config, "dataset-a", 2) != signature
    progress = TrainingProgress(signature)
    with pytest.raises(ValueError, match="incompatible"):
        progress.load_state_dict({"signature": "wrong"})


def test_resume_contract_rejects_scheduler_scale_change(config):
    args = setup_parser().parse_args(
        ["--s2v_repo", "unused", "--model_config", "unused", "--cache_dir", "cache", "--output_dir", "out"]
    )
    signature = resume_signature(args, config, "dataset-a", 1)
    changed = config.model_copy(update={"generation": config.generation.model_copy(update={"scheduler_scale": 5.0})})
    assert config.generation.scheduler_scale == 10.0
    assert cache_signature(changed) == cache_signature(config)  # Cached encodings remain valid.
    changed_signature = resume_signature(args, changed, "dataset-a", 1)
    assert changed_signature != signature
    state = TrainingProgress(signature).state_dict()
    TrainingProgress(signature).load_state_dict(state)
    with pytest.raises(ValueError, match="incompatible"):
        TrainingProgress(changed_signature).load_state_dict(state)


def test_accelerate_adapter_only_state_resumes_next_optimizer_step(config, tmp_path):
    from accelerate import Accelerator

    torch.manual_seed(456)
    accelerator = Accelerator(cpu=True)
    raw = make_model(config)
    optimizer = torch.optim.AdamW(raw.network.parameters(), lr=0.001)
    loader = torch.utils.data.DataLoader([example()], batch_size=None)
    model, optimizer, loader = accelerator.prepare(raw, optimizer, loader, device_placement=[False, True, True])
    progress = TrainingProgress("same-run")
    accelerator.register_for_checkpointing(progress)
    register_adapter_state_hooks(accelerator, model)
    sample = next(iter(loader))

    def step():
        loss = model(sample["latents"], torch.tensor(0.4), sample).square().mean()
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        progress.step += 1

    step()
    state = tmp_path / "state"
    accelerator.save_state(str(state))
    assert (state / "adapter.safetensors").is_file()
    assert not (state / "model.safetensors").exists()
    step()
    expected = copy.deepcopy(raw.network.state_dict())
    accelerator.load_state(str(state))
    assert progress.step == 1
    step()
    for key, value in raw.network.state_dict().items():
        torch.testing.assert_close(value, expected[key], atol=1e-7, rtol=1e-6)
    accelerator.end_training()


@pytest.mark.skipif(os.environ.get("KANDINSKY_S2V_CUDA_TESTS") != "1", reason="opt-in CUDA synthetic test")
@pytest.mark.parametrize("swap,ring", [(0, False), (8, False), (8, True)])
def test_cuda_tiny_checkpoint_activation_offload_and_swap_parity(config, swap, ring):
    """No pretrained model: mixed native dtypes and two sparse-audio swap groups."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V

    torch.manual_seed(789)
    config = config.model_copy(
        update={
            "dit": config.dit.model_copy(
                update={
                    "num_visual_blocks": 12,
                    "audio_inject_layers": (0, 2, 4, 6, 8, 10),
                }
            )
        }
    )
    template = DiffusionTransformer3DS2V(**config.dit.model_dump(), attention_engine="sdpa")
    base = {
        key: tensor.to(torch.float32 if "time_embeddings" in key or "norm" in key else torch.bfloat16)
        for key, tensor in template.state_dict().items()
    }
    del template

    def create(checkpointing, offload, count, h2d):
        dit = DiffusionTransformer3DS2V(**config.dit.model_dump(), attention_engine="sdpa")
        dit.load_state_dict({key: value.clone() for key, value in base.items()}, assign=True)
        dit.requires_grad_(False)
        network = create_arch_network(1.0, 2, 2.0, None, [], dit)
        network.apply_to([], dit, apply_text_encoder=False)
        args = SimpleNamespace(
            blocks_to_swap=count,
            gradient_checkpointing=checkpointing,
            gradient_checkpointing_cpu_offload=offload,
            block_swap_h2d_only=h2d,
            block_swap_ring_size=2,
            use_pinned_memory_for_block_swap=True,
        )
        model = S2VTrainingModel(dit, network, config, args, "cuda")
        model.place("cuda")
        return model

    plain = create(False, False, 0, False)
    candidate = create(True, True, swap, ring)
    for parameter in plain.network.parameters():
        if parameter.ndim >= 2:
            torch.nn.init.normal_(parameter, std=0.02)
    candidate.network.load_state_dict(plain.network.state_dict())
    sample = {key: value.to(device="cuda", dtype=torch.bfloat16) for key, value in example().items()}
    sigma = torch.tensor(0.4, device="cuda")
    optimizers = [torch.optim.AdamW(model.network.parameters(), lr=0.001) for model in (plain, candidate)]
    try:
        if swap:
            assert len(candidate.offloaders) == 2
        for _ in range(2):  # Check ring and staging reuse after a full backward.
            outputs = []
            for model in (plain, candidate):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(sample["latents"], sigma, sample)
                    loss = output.float().square().mean()
                loss.backward()
                outputs.append(output.detach())
            torch.testing.assert_close(outputs[0], outputs[1], atol=0.01, rtol=0.02)
            for (name, expected), (_, actual) in zip(
                plain.network.named_parameters(), candidate.network.named_parameters(), strict=True
            ):
                assert expected.grad is not None and actual.grad is not None, name
                torch.testing.assert_close(actual.grad, expected.grad, atol=1e-4, rtol=0.03, msg=name)
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        assert candidate.activation_streams  # CUDA branch actually transferred saved inputs.
    finally:
        candidate.close()
        plain.close()


def test_s2v_dataloader_preserves_shuffle_after_accelerate_prepare():
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState
    from musubi_tuner.kandinsky_s2v_train_network import _collate_single

    class _IndexDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 12

        def __getitem__(self, idx):
            return {"idx": idx}

    AcceleratorState._reset_state(True)
    try:
        accelerator = Accelerator()
        generator = torch.Generator()
        loader = torch.utils.data.DataLoader(
            _IndexDataset(),
            batch_size=1,
            shuffle=True,
            generator=generator,
            collate_fn=_collate_single,
        )
        prepared = accelerator.prepare(loader)
        batch_sampler = getattr(prepared, "batch_sampler", None)
        inner_sampler = getattr(batch_sampler, "sampler", getattr(prepared, "sampler", None))
        assert isinstance(inner_sampler, torch.utils.data.RandomSampler)

        generator.manual_seed(42)
        epoch0 = [item["idx"] for item in prepared]
        generator.manual_seed(43)
        epoch1 = [item["idx"] for item in prepared]
        generator.manual_seed(42)
        epoch0_repeat = [item["idx"] for item in prepared]

        assert epoch0 != list(range(12))
        assert epoch0 != epoch1
        assert epoch0 == epoch0_repeat
    finally:
        AcceleratorState._reset_state(True)


def test_s2v_gradient_accumulation_spans_epoch_boundary_without_rescaling():
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState
    from accelerate.utils import GradientAccumulationPlugin

    AcceleratorState._reset_state(True)
    try:
        accelerator = Accelerator(
            gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=4, sync_with_dataloader=False),
        )
        param = torch.nn.Parameter(torch.zeros(1))
        model = torch.nn.Module()
        model.p = param
        loader = torch.utils.data.DataLoader([torch.ones(1) for _ in range(3)], batch_size=None)
        model, loader = accelerator.prepare(model, loader)

        synced_grads = []
        for _epoch in range(2):
            for x in loader:
                with accelerator.accumulate(model):
                    loss = (model.p * x).sum()
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        synced_grads.append(float(model.p.grad.item()))
                        model.p.grad = None
        assert len(synced_grads) == 1
        torch.testing.assert_close(torch.tensor(synced_grads[0]), torch.tensor(1.0), rtol=0, atol=1e-6)
    finally:
        AcceleratorState._reset_state(True)


def test_s2v_network_weights_preserves_saved_alpha_scale(tmp_path):
    from safetensors.torch import load_file
    from musubi_tuner.kandinsky_s2v import apply_lora
    from musubi_tuner.networks.lora_kandinsky_s2v import create_arch_network, create_arch_network_from_weights

    class TransformerDecoderBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.proj(x)

    class _TinyDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = TransformerDecoderBlock()

        def forward(self, x):
            return self.block(x)

    torch.manual_seed(0)
    dit_src = _TinyDiT()
    src_net = create_arch_network(1.0, 4, 1.0, None, [], dit_src)
    src_net.apply_to([], dit_src, apply_text_encoder=False)
    for mod in src_net.unet_loras:
        torch.nn.init.normal_(mod.lora_up.weight, std=0.5)
    weights_path = tmp_path / "lora.safetensors"
    src_net.save_weights(str(weights_path), torch.float32, {})

    dit_train = _TinyDiT()
    dit_train.load_state_dict(dit_src.state_dict())
    state = load_file(str(weights_path))
    train_net = create_arch_network_from_weights(1.0, state, text_encoders=[], unet=dit_train, for_inference=False)
    train_net.apply_to([], dit_train, apply_text_encoder=False)
    train_net.load_state_dict(state, strict=True)

    dit_inf = _TinyDiT()
    dit_inf.load_state_dict(dit_src.state_dict())
    inf_net = apply_lora(dit_inf, weights_path, multiplier=1.0, device="cpu")

    assert all(mod.scale == pytest.approx(0.25) for mod in train_net.unet_loras)
    x = torch.randn(2, 8)
    # apply_lora casts inference adapter to bfloat16; verify matching scale within BF16 tolerance
    # (wrong scale=1.0 would diverge by >0.5 on this projection).
    torch.testing.assert_close(dit_train(x), dit_inf(x), rtol=2e-2, atol=5e-3)
    del inf_net


def test_s2v_training_model_close_restores_original_forwards():
    from types import SimpleNamespace
    from musubi_tuner.kandinsky_s2v_training import S2VTrainingModel

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enable_audio = False
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.linear(x)

    class _DiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_transformer_blocks = torch.nn.ModuleList([_Block()])
            self.audio_transformer_blocks = torch.nn.ModuleList([_Block()])
            self.visual_transformer_blocks = torch.nn.ModuleList([_Block()])

    dit = _DiT()
    originals = [b.forward for b in (*dit.text_transformer_blocks, *dit.audio_transformer_blocks, *dit.visual_transformer_blocks)]
    args = SimpleNamespace(blocks_to_swap=0, gradient_checkpointing=False, gradient_checkpointing_cpu_offload=False)
    model = S2VTrainingModel(dit, torch.nn.Module(), SimpleNamespace(), args, "cpu")
    wrapped = [b.forward for b in (*dit.text_transformer_blocks, *dit.audio_transformer_blocks, *dit.visual_transformer_blocks)]
    assert all(w is not o for w, o in zip(wrapped, originals))

    model.close()
    restored = [b.forward for b in (*dit.text_transformer_blocks, *dit.audio_transformer_blocks, *dit.visual_transformer_blocks)]
    assert all(r == o for r, o in zip(restored, originals))
    assert not model.swap_plan and not model.offloaders and not model.activation_streams


def test_s2v_configure_pinned_allocator_rounding(monkeypatch):
    from musubi_tuner.kandinsky_s2v_training import configure_pinned_allocator_rounding

    env = {}
    applied = configure_pinned_allocator_rounding(environ=env, apply_runtime=False)
    assert applied == "pinned_max_round_threshold_mb:128"
    assert env == {"PYTORCH_CUDA_ALLOC_CONF": "pinned_max_round_threshold_mb:128"}
    assert configure_pinned_allocator_rounding(environ=env, apply_runtime=False) is None

    env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    applied = configure_pinned_allocator_rounding(environ=env, apply_runtime=False)
    assert applied == "expandable_segments:True,pinned_max_round_threshold_mb:128"
    assert env == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,pinned_max_round_threshold_mb:128"}
    assert "PYTORCH_ALLOC_CONF" not in env

    env = {"PYTORCH_ALLOC_CONF": "expandable_segments:True,"}
    applied = configure_pinned_allocator_rounding(environ=env, apply_runtime=False)
    assert applied == "expandable_segments:True,pinned_max_round_threshold_mb:128"
    assert env == {"PYTORCH_ALLOC_CONF": "expandable_segments:True,pinned_max_round_threshold_mb:128"}

    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        env = {key: "expandable_segments:True,pinned_max_round_threshold_mb:64"}
        assert configure_pinned_allocator_rounding(environ=env, apply_runtime=False) is None
        assert env[key] == "expandable_segments:True,pinned_max_round_threshold_mb:64"

    # Unsupported runtime (e.g. older PyTorch rejecting the option) must not poison env.
    def _reject(_conf):
        raise RuntimeError("Unrecognized CachingAllocator option: pinned_max_round_threshold_mb")

    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", _reject, raising=False)
    env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert configure_pinned_allocator_rounding(environ=env, apply_runtime=True) is None
    assert env == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

    # Missing setter (older PyTorch without AcceleratorAllocatorConfig) is a safe no-op.
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", None, raising=False)
    env = {}
    assert configure_pinned_allocator_rounding(environ=env, apply_runtime=True) is None
    assert env == {}


def test_s2v_configure_pinned_allocator_rounding_runtime_roundtrip(monkeypatch):
    from musubi_tuner.kandinsky_s2v_training import configure_pinned_allocator_rounding

    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if not (callable(getter) and callable(setter)):
        pytest.skip("PyTorch runtime lacks _accelerator_setAllocatorSettings")

    previous_runtime = getter()
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    try:
        setter("")
        applied = configure_pinned_allocator_rounding()
        assert applied == "pinned_max_round_threshold_mb:128"
        assert "pinned_max_round_threshold_mb:128" in getter()
        assert configure_pinned_allocator_rounding() is None
    finally:
        setter(previous_runtime)


def test_s2v_offloader_lifecycle_train_eval_train_without_per_forward_prepare(monkeypatch):
    from types import SimpleNamespace
    import musubi_tuner.kandinsky_s2v as s2v_mod
    import musubi_tuner.kandinsky_s2v_training as training_mod
    from musubi_tuner.kandinsky_s2v_training import S2VTrainingModel

    class _CpuOnlyModule(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    class _Block(_CpuOnlyModule):
        def __init__(self, enable_audio):
            super().__init__()
            self.enable_audio = enable_audio
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.linear(x)

    class _DiT(_CpuOnlyModule):
        def __init__(self):
            super().__init__()
            self.text_transformer_blocks = torch.nn.ModuleList([])
            self.audio_transformer_blocks = torch.nn.ModuleList([])
            self.visual_transformer_blocks = torch.nn.ModuleList(
                [_Block(False), _Block(False), _Block(False), _Block(True), _Block(True), _Block(True)]
            )

    events = []

    class _SpyOffloader:
        def __init__(self, blocks, supports_backward):
            self.blocks = blocks
            self.forward_only = not supports_backward

        def set_forward_only(self, forward_only):
            events.append(("mode", bool(forward_only)))
            self.forward_only = bool(forward_only)

        def prepare_block_devices_before_forward(self, blocks):
            assert blocks is self.blocks
            events.append(("prepare", self.forward_only))

        def wait_for_block(self, rank):
            events.append(("wait", rank, self.forward_only))

        def submit_move_blocks_forward(self, blocks, rank):
            events.append(("submit", rank, self.forward_only))

    monkeypatch.setattr(
        training_mod,
        "create_offloader",
        lambda _name, blocks, _num, _swap, config: _SpyOffloader(blocks, config.supports_backward),
    )

    fail_once = {"raise": False}

    def _fake_conditioned_forward(dit, noisy, _sigma, _example, _cfg):
        if fail_once["raise"]:
            fail_once["raise"] = False
            raise RuntimeError("boom")
        x = noisy
        for block in dit.visual_transformer_blocks:
            x = block(x)
        return x

    monkeypatch.setattr(s2v_mod, "conditioned_forward", _fake_conditioned_forward)

    dit = _DiT()
    args = SimpleNamespace(
        blocks_to_swap=2,
        gradient_checkpointing=True,
        gradient_checkpointing_cpu_offload=False,
        block_swap_h2d_only=True,
        block_swap_ring_size=2,
        use_pinned_memory_for_block_swap=False,
    )
    model = S2VTrainingModel(dit, _CpuOnlyModule(), SimpleNamespace(), args, "cuda", supports_backward=True)
    assert len(model.offloaders) == 2

    # 1. place() prepares once per offloader; redundant model.train() does not re-prepare.
    model.place("cuda")
    model.train()
    assert events == [("prepare", False), ("prepare", False)]

    # 2. Steady-state train -> train performs zero per-forward prepare_block_devices_before_forward calls.
    events.clear()
    for _ in range(2):
        x = torch.randn(1, 4, requires_grad=True)
        out = model(x, torch.tensor(0.5), {})
        out.sum().backward()
    assert not any(ev[0] == "prepare" for ev in events)
    assert sum(1 for ev in events if ev[0] == "wait") == 12

    # 3. Switching to eval() transitions offloaders to forward_only=True and prepares once.
    events.clear()
    model.eval()
    assert events == [("mode", True), ("mode", True), ("prepare", True), ("prepare", True)]

    # 4. Multiple eval forwards perform zero per-forward prepares.
    events.clear()
    with torch.no_grad():
        for _ in range(2):
            model(torch.randn(1, 4), torch.tensor(0.5), {})
    assert not any(ev[0] == "prepare" for ev in events)
    assert all(ev[2] is True for ev in events if ev[0] in ("wait", "submit"))

    # 5. Returning to train() switches forward_only=False and prepares once, then steady-state has zero prepares.
    events.clear()
    model.train()
    assert events == [("mode", False), ("mode", False), ("prepare", False), ("prepare", False)]

    events.clear()
    x = torch.randn(1, 4, requires_grad=True)
    model(x, torch.tensor(0.5), {}).sum().backward()
    assert not any(ev[0] == "prepare" for ev in events)

    # 6. Guard: no_grad forward while still in train() or an exception mid-forward invalidates prepared state.
    events.clear()
    with torch.no_grad():
        model(torch.randn(1, 4), torch.tensor(0.5), {})
    assert not any(ev[0] == "prepare" for ev in events)
    x = torch.randn(1, 4, requires_grad=True)
    model(x, torch.tensor(0.5), {}).sum().backward()
    assert [ev for ev in events if ev[0] == "prepare"] == [("prepare", False), ("prepare", False)]

    events.clear()
    fail_once["raise"] = True
    with pytest.raises(RuntimeError, match="boom"):
        model(torch.randn(1, 4, requires_grad=True), torch.tensor(0.5), {})
    x = torch.randn(1, 4, requires_grad=True)
    model(x, torch.tensor(0.5), {}).sum().backward()
    assert [ev for ev in events if ev[0] == "prepare"] == [("prepare", False), ("prepare", False)]
    model.close()

    # 7. Forward-only evaluation model (supports_backward=False): place() prepares once; eval() & forwards do not.
    events.clear()
    eval_dit = _DiT()
    eval_args = SimpleNamespace(
        blocks_to_swap=2,
        gradient_checkpointing=False,
        gradient_checkpointing_cpu_offload=False,
        block_swap_h2d_only=True,
        block_swap_ring_size=2,
        use_pinned_memory_for_block_swap=False,
    )
    eval_model = S2VTrainingModel(eval_dit, _CpuOnlyModule(), SimpleNamespace(), eval_args, "cuda", supports_backward=False)
    eval_model.place("cuda")
    eval_model.eval()
    assert events == [("prepare", True), ("prepare", True)]
    events.clear()
    with torch.inference_mode():
        for _ in range(3):
            eval_model(torch.randn(1, 4), torch.tensor(0.5), {})
    assert not any(ev[0] == "prepare" for ev in events)
    with pytest.raises(ValueError, match="forward-only"):
        eval_model.switch_block_swap_for_training()
    eval_model.close()
