"""Tests for the opt-in auxiliary audio base-preservation arm (--h3_audio_preservation_loss_weight)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from musubi_tuner.minimax_h3.architecture import AUDIO_FLOW_SHIFT, VIDEO_FLOW_SHIFT
from musubi_tuner.minimax_h3.cache import (
    H3_CONDITIONING_TASK_IDS,
    H3_CONDITIONING_TASK_KEY,
    H3_KEYFRAME_VIDEO_ROWS_KEY,
    H3_QWEN_CONTROL_VISUALS_KEY,
    H3_TEXT_HIDDEN_KEY,
    H3_TEXT_TOKEN_TAGS_KEY,
    H3_VIDEO_GEOMETRY_KEY,
)
from musubi_tuner.minimax_h3.cache import H3_ONE_FRAME_CONTROL_INDICES_KEY
from musubi_tuner.minimax_h3.image_training import H3_ONE_FRAME_TARGET_INDICES_KEY
from musubi_tuner.minimax_h3.integration import _NativeTrainingBackend
from musubi_tuner.minimax_h3.model import MiniMaxH3TokenTag, MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3.training import prepare_joint_noisy_inputs, shift_sigma
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser
from musubi_tuner.networks import lora_minimax_h3


class _FakeAccelerator:
    device = torch.device("cpu")

    @staticmethod
    def autocast():
        return nullcontext()

    @staticmethod
    def unwrap_model(model):
        return model

    @staticmethod
    def print(*args, **kwargs):
        pass

    @staticmethod
    def backward(loss):
        loss.backward()


def _tiny_config(**overrides):
    values = dict(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=4,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=24,
        time_embed_dim=16,
        rope_freq_dim=2,
    )
    values.update(overrides)
    return MiniMaxH3TransformerConfig(**values)


def _build_model(seed=7, network_dim=8, network_alpha=8.0):
    torch.manual_seed(seed)
    config = _tiny_config()
    transformer = MiniMaxH3Transformer(config).requires_grad_(False)
    network = lora_minimax_h3.create_arch_network(1.0, network_dim, network_alpha, None, [], transformer)
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    return transformer, network, config


def _image_batch(tags=None, tokens=6):
    if tags is None:
        tags = torch.ones(tokens, dtype=torch.long)
    return {
        H3_TEXT_HIDDEN_KEY: [torch.randn(tokens, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [tags],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
        "timesteps": [0.5],
    }


def _trainer(args, transformer):
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.backend = _NativeTrainingBackend(transformer)
    return trainer


def _run_step(trainer, args, transformer, network, batch, video, noise, global_step=0, **kwargs):
    return trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        noise,
        None,
        torch.float32,
        torch.float32,
        None,
        global_step,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. CLI defaults and validation
# ---------------------------------------------------------------------------


def test_h3_audio_preservation_cli_defaults():
    args = create_parser().parse_args([])
    assert args.h3_audio_preservation_loss_weight == 0.0
    assert args.h3_audio_preservation_probability == 1.0
    assert args.h3_audio_preservation_frames == 56


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("h3_audio_preservation_loss_weight", -0.5),
        ("h3_audio_preservation_loss_weight", float("nan")),
        ("h3_audio_preservation_probability", 0.0),
        ("h3_audio_preservation_probability", 1.2),
        ("h3_audio_preservation_probability", float("nan")),
        ("h3_audio_preservation_frames", 10),
    ],
)
def test_h3_audio_preservation_validation_errors(attribute, value):
    args = create_parser().parse_args([])
    setattr(args, attribute, value)
    with pytest.raises(ValueError, match="h3_audio_preservation"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_audio_preservation_reusable_activation_offload_rejected():
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = 0.5
    args.h3_reusable_activation_offload = True
    with pytest.raises(ValueError, match="h3_audio_preservation_loss_weight"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_audio_preservation_sparse_teacher_eval_only_rejected():
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = 0.5
    args.h3_sparse_router = "router.pt"
    args.h3_sparse_teacher_loss_weight = 1.0
    args.h3_sparse_teacher_only = True
    args.h3_sparse_teacher_eval_only = True
    with pytest.raises(ValueError, match="audio preservation"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_audio_preservation_classic_swap_with_fused_teachers_rejected():
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = 0.5
    args.h3_base_preservation_loss_weight = 0.1
    args.h3_guidance_distillation_scale = 4.0
    args.h3_guidance_null_source = "frozen"
    args.h3_fuse_frozen_teachers = True
    args.blocks_to_swap = 10
    args.block_swap_h2d_only = False
    with pytest.raises(ValueError, match="block_swap_h2d_only"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_audio_preservation_full_finetune_rejected():
    from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer

    args = create_parser().parse_args([])
    args.full_bf16 = True
    args.full_fp16 = False
    args.mixed_precision = "bf16"
    args.h3_audio_preservation_loss_weight = 0.5
    with pytest.raises(ValueError, match="h3_audio_preservation_loss_weight"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args)


def test_h3_audio_preservation_learned_context_rejected():
    from musubi_tuner.minimax_h3_train_learned_context import MiniMaxH3LearnedContextTrainer, setup_parser

    parser = setup_parser(argparse.ArgumentParser())
    args = parser.parse_args(["--h3_learned_context_init", "context.safetensors"])
    args.network_weights = None
    args.dim_from_weights = None
    args.base_weights = None
    args.network_args = None
    args.network_dropout = None
    args.scale_weight_norms = None
    args.h3_audio_preservation_loss_weight = 0.5
    with pytest.raises(ValueError, match="audio-preservation loss"):
        MiniMaxH3LearnedContextTrainer()._validate_learned_context_args(args)


def test_h3_audio_preservation_requires_network_with_set_enabled():
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = 0.5
    trainer = MiniMaxH3NetworkTrainer()
    with pytest.raises(ValueError, match="trainable network"):
        trainer.extra_trainable_params(args, _FakeAccelerator(), None, None, [])

    class NoToggle:
        pass

    with pytest.raises(TypeError, match="set_enabled"):
        trainer.extra_trainable_params(args, _FakeAccelerator(), NoToggle(), None, [])


# ---------------------------------------------------------------------------
# 2. Single fused forward and exact zero loss at step 0
# ---------------------------------------------------------------------------


def test_h3_audio_preservation_single_fused_forward_exact_zero_step0():
    transformer, network, _config = _build_model()
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = 0.5
    args.seed = 1234
    trainer = _trainer(args, transformer)

    fused_arm_counts = []
    original_fused = transformer.forward_fused

    def spy_fused(arms):
        fused_arm_counts.append(len(arms))
        return original_fused(arms)

    transformer.forward_fused = spy_fused

    torch.manual_seed(99)
    video = torch.randn(1, 4, 1, 4, 4)
    noise = torch.randn_like(video)
    batch = _image_batch()
    loss, metrics = _run_step(trainer, args, transformer, network, batch, video, noise)

    # A fresh LoRA has lora_up == 0, so student and frozen arms are the same
    # function and the preservation MSE is exactly zero.
    assert fused_arm_counts == [3]
    assert metrics["loss/audio_preservation"] == 0.0
    assert metrics["h3/audio_preservation_active"] == 1.0
    assert torch.isfinite(loss)

    # With a non-zero lora_up the arm is a real constraint; gradients stay finite.
    with torch.no_grad():
        generator = torch.Generator().manual_seed(0)
        for module in network.unet_loras:
            module.lora_up.weight.copy_(0.01 * torch.randn(module.lora_up.weight.shape, generator=generator))
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3)
    loss, metrics = _run_step(trainer, args, transformer, network, batch, video, noise)
    assert metrics["loss/audio_preservation"] > 0.0
    trainer.backward_loss(_FakeAccelerator(), loss)
    gradients = [parameter.grad for parameter in network.parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    optimizer.step()


# ---------------------------------------------------------------------------
# 3. Ambient RNG isolation
# ---------------------------------------------------------------------------


def _run_and_capture(weight):
    transformer, network, _config = _build_model()
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = weight
    args.seed = 1234
    trainer = _trainer(args, transformer)

    captured = {}
    backend = trainer.backend
    original_predict = backend.predict_training
    original_fused = backend.predict_training_fused

    def capture_predict(*args, **kwargs):
        prediction = original_predict(*args, **kwargs)
        captured["primary"] = (prediction.video.clone(), None if prediction.audio is None else prediction.audio.clone())
        return prediction

    def capture_fused(transformer_, arms):
        predictions = original_fused(transformer_, arms)
        captured["primary"] = (
            predictions[0].video.clone(),
            None if predictions[0].audio is None else predictions[0].audio.clone(),
        )
        return predictions

    backend.predict_training = capture_predict
    backend.predict_training_fused = capture_fused

    torch.manual_seed(99)
    video = torch.randn(1, 4, 1, 4, 4)
    noise = torch.randn_like(video)
    batch = _image_batch()
    torch.manual_seed(2024)
    rng_before = torch.get_rng_state()
    loss, metrics = _run_step(trainer, args, transformer, network, batch, video, noise)
    rng_after = torch.get_rng_state()
    return loss, metrics, captured["primary"], rng_before, rng_after


def test_h3_audio_preservation_ambient_rng_isolation():
    loss_off, metrics_off, primary_off, before_off, after_off = _run_and_capture(0.0)
    loss_on, metrics_on, primary_on, before_on, after_on = _run_and_capture(0.5)

    assert torch.equal(before_off, before_on)
    assert torch.equal(after_off, after_on), "global torch RNG state diverged"
    torch.testing.assert_close(primary_off[0], primary_on[0], rtol=0, atol=0)
    assert float(loss_off.detach()) == float(loss_on.detach()) or loss_on.detach() > loss_off.detach()
    # The primary image loss component is bitwise identical; only the auxiliary
    # penalty may separate the totals (exactly zero here at step 0).
    assert metrics_off["loss/video"] == metrics_on["loss/video"]


# ---------------------------------------------------------------------------
# 4. Sparse probability semantics
# ---------------------------------------------------------------------------


def _perturb_lora(network, scale=0.05, seed=0):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in network.unet_loras:
            module.lora_up.weight.copy_(scale * torch.randn(module.lora_up.weight.shape, generator=generator))


def _run_preservation_step(probability, weight=0.5, active_override=True, seed=1234):
    transformer, network, _config = _build_model()
    _perturb_lora(network)
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = weight
    args.h3_audio_preservation_probability = probability
    args.seed = seed
    trainer = _trainer(args, transformer)

    fused_arm_counts = []
    original_fused = transformer.forward_fused

    def spy_fused(arms):
        fused_arm_counts.append(len(arms))
        return original_fused(arms)

    transformer.forward_fused = spy_fused

    torch.manual_seed(99)
    video = torch.randn(1, 4, 1, 4, 4)
    noise = torch.randn_like(video)
    batch = _image_batch()
    torch.manual_seed(2024)
    loss, metrics = trainer._process_single_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        noise,
        None,
        torch.float32,
        torch.float32,
        None,
        0,
        audio_preservation_active_override=active_override,
    )
    return loss, metrics, fused_arm_counts


def test_h3_audio_preservation_inactive_step_runs_single_forward():
    loss, metrics, fused_arm_counts = _run_preservation_step(0.25, active_override=False)
    assert fused_arm_counts == []
    assert metrics["loss/audio_preservation"] == 0.0
    assert metrics["h3/audio_preservation_active"] == 0.0
    assert torch.isfinite(loss)


def test_h3_audio_preservation_active_step_scales_by_inverse_probability():
    _loss_dense, metrics_dense, counts_dense = _run_preservation_step(1.0, active_override=True)
    _loss_sparse, metrics_sparse, counts_sparse = _run_preservation_step(0.25, active_override=True)

    assert counts_dense == [3]
    assert counts_sparse == [3]
    assert metrics_dense["loss/audio_preservation"] > 0.0
    # Same seed and same private noise stream: the evaluated state is identical,
    # so the sparse metric is exactly the dense one scaled by 1 / 0.25.
    assert metrics_sparse["loss/audio_preservation"] == pytest.approx(4.0 * metrics_dense["loss/audio_preservation"], rel=1e-5)
    # The reported average loss excludes the auxiliary penalty on both steps:
    # identical data forward, identical dense loss.
    assert metrics_sparse["_loss_for_average"] == pytest.approx(metrics_dense["_loss_for_average"], rel=1e-5)
    assert metrics_sparse["h3/audio_preservation_active"] == 1.0


# ---------------------------------------------------------------------------
# 5. Multimodal cache stripping
# ---------------------------------------------------------------------------


def test_h3_audio_preservation_strips_visual_and_one_frame_cache_keys():
    transformer, network, _config = _build_model()
    args = create_parser().parse_args(["--one_frame"])
    args.h3_audio_preservation_loss_weight = 0.5
    args.seed = 1234
    trainer = _trainer(args, transformer)

    torch.manual_seed(99)
    video = torch.randn(1, 4, 1, 4, 4)
    # A multimodal-cache batch: fl2va task id, mixed VIDEO/TEXT text tags and
    # one-frame, keyframe, Qwen-control and reference metadata. The tiny config
    # cannot run such caches through the primary path (the one-frame/keyframe
    # validators compare against production channel constants), so the strip is
    # verified at the arm boundary - exactly where the feature acts.
    tags = torch.tensor([0, 1, 1, 0, 1, 0], dtype=torch.long)
    batch = _image_batch(tags=tags)
    batch[H3_CONDITIONING_TASK_KEY] = [torch.tensor(H3_CONDITIONING_TASK_IDS["fl2va"])]
    batch[H3_ONE_FRAME_TARGET_INDICES_KEY] = [torch.tensor([0], dtype=torch.long)]
    batch[H3_ONE_FRAME_CONTROL_INDICES_KEY] = [torch.tensor([0], dtype=torch.long)]
    batch["latents_cond_000"] = [torch.randn(4, 1, 4, 4)]
    batch[H3_KEYFRAME_VIDEO_ROWS_KEY] = [torch.zeros(2, 4, dtype=torch.long)]
    batch[H3_QWEN_CONTROL_VISUALS_KEY] = [torch.tensor(2, dtype=torch.long)]
    batch["mmh3_reference_kinds"] = [torch.tensor([0, 1], dtype=torch.long)]
    student, frozen = trainer._audio_preservation_arms(args, _FakeAccelerator(), transformer, network, batch, video)
    for arm in (student, frozen):
        arm_batch = arm.call["batch"]
        leaked = [
            key
            for key in arm_batch
            if "one_frame" in key or "keyframe" in key or "qwen_control" in key or "reference" in key or key.startswith("latents_")
        ]
        assert leaked == []
        assert arm.call["video_hidden_states"] is None
        assert arm.call["audio_hidden_states"] is not None
        # fl2va is replaced by a pure t2va task.
        assert int(arm_batch[H3_CONDITIONING_TASK_KEY][0]) == H3_CONDITIONING_TASK_IDS["t2va"]
        # The three TEXT rows of the mixed-tag caption survive in order.
        arm_tags = arm_batch[H3_TEXT_TOKEN_TAGS_KEY][0]
        assert bool((arm_tags == int(MiniMaxH3TokenTag.TEXT)).all())
        assert arm_tags.shape[0] == 3
        assert arm_batch[H3_TEXT_HIDDEN_KEY][0].shape[0] == 3
        # The TEXT rows are the original caption rows 1, 2 and 4.
        torch.testing.assert_close(arm_batch[H3_TEXT_HIDDEN_KEY][0], batch[H3_TEXT_HIDDEN_KEY][0][torch.tensor([1, 2, 4])])


def test_h3_audio_preservation_restores_backend_mode_and_route():
    transformer, network, _config = _build_model()
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = 0.5
    args.seed = 1234
    trainer = _trainer(args, transformer)
    trainer.backend.mode = "ref2va_omni"
    trainer.backend.reference_route = "text_only"

    torch.manual_seed(99)
    video = torch.randn(1, 4, 1, 4, 4)
    tags = torch.tensor([0, 1, 1, 0, 1], dtype=torch.long)
    batch = _image_batch(tags=tags, tokens=5)
    # Even with the backend in a reference mode and a non-default route, the two
    # arms pack and run a pure t2va [text | audio] sequence, and the override is
    # restored afterwards.
    student, frozen = trainer._audio_preservation_arms(args, _FakeAccelerator(), transformer, network, batch, video)
    predictions = trainer._predict_fused(_FakeAccelerator(), transformer, [student, frozen])

    assert trainer.backend.mode == "ref2va_omni"
    assert trainer.backend.reference_route == "text_only"
    assert len(predictions) == 2
    for prediction in predictions:
        assert prediction.video is None
        assert prediction.audio is not None and torch.isfinite(prediction.audio).all()
    # Student and frozen are bit-identical with a fresh zero lora_up.
    torch.testing.assert_close(predictions[0].audio, predictions[1].audio)
    # The mixed-tag caption was filtered to its TEXT rows.
    assert student.call["batch"][H3_TEXT_TOKEN_TAGS_KEY][0].shape[0] == 3
    assert int(student.call["batch"][H3_CONDITIONING_TASK_KEY][0]) == H3_CONDITIONING_TASK_IDS["t2va"]


def test_h3_audio_preservation_all_visual_tags_skips_cleanly():
    transformer, network, _config = _build_model()
    args = create_parser().parse_args([])
    args.h3_audio_preservation_loss_weight = 0.5
    trainer = _trainer(args, transformer)

    batch = _image_batch()
    batch[H3_TEXT_TOKEN_TAGS_KEY] = [torch.zeros_like(batch[H3_TEXT_TOKEN_TAGS_KEY][0])]
    batch[H3_QWEN_CONTROL_VISUALS_KEY] = [torch.tensor(1, dtype=torch.long)]
    video = torch.randn(1, 4, 1, 4, 4)
    noise = torch.randn_like(video)
    loss, metrics = _run_step(trainer, args, transformer, network, batch, video, noise)
    assert torch.isfinite(loss)
    assert float(metrics["h3/audio_preservation_active"]) == 0.0
    assert float(metrics["loss/audio_preservation"]) == 0.0


# ---------------------------------------------------------------------------
# 6. End-to-end controlled image-training A/B proof
# ---------------------------------------------------------------------------


def _train_image_lora(weight, *, steps=40, lr=3e-3, seed=1234):
    transformer, network, _config = _build_model()
    args = create_parser().parse_args([])
    args.seed = seed
    args.h3_audio_preservation_loss_weight = weight
    trainer = _trainer(args, transformer)
    accelerator = _FakeAccelerator()

    torch.manual_seed(99)
    video = torch.randn(1, 4, 1, 4, 4)
    noise = torch.randn_like(video)
    batch = _image_batch()
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=0.0)
    for step in range(steps):
        loss, _metrics = _run_step(trainer, args, transformer, network, batch, video, noise, global_step=step)
        trainer.backward_loss(accelerator, loss)
        optimizer.step()
        optimizer.zero_grad()
    return transformer, network, trainer.backend, batch, video, noise


def _joint_eval_batch(text_seed, tokens=6):
    generator = torch.Generator().manual_seed(text_seed)
    return {
        H3_TEXT_HIDDEN_KEY: [torch.randn(tokens, 8, generator=generator)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(tokens, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
        "timesteps": [0.5],
    }


def _joint_inputs(seed, video_frames=2, audio_latents=12, base_sigma=0.5):
    generator = torch.Generator().manual_seed(seed)
    video0 = torch.randn(1, 4, video_frames, 4, 4, generator=generator)
    audio0 = torch.randn(1, 2, 6, audio_latents, generator=generator)
    video_noise = torch.randn_like(video0)
    audio_noise = torch.randn_like(audio0)
    inputs = prepare_joint_noisy_inputs(
        video0,
        audio0,
        video_noise,
        audio_noise,
        torch.tensor([base_sigma]),
        video_shift=VIDEO_FLOW_SHIFT,
        audio_shift=AUDIO_FLOW_SHIFT,
    )
    return inputs, video_noise, audio_noise


def _predict_with_adapter(backend, transformer, network, batch, inputs, enabled):
    network.set_enabled(enabled)
    try:
        with torch.no_grad():
            return backend.predict_training(
                transformer,
                batch,
                inputs.video,
                inputs.audio,
                inputs.video_timestep,
                inputs.audio_timestep,
            )
    finally:
        network.set_enabled(True)


def _audio_velocity_mse(backend, transformer, network, batch, inputs):
    student = _predict_with_adapter(backend, transformer, network, batch, inputs, True)
    frozen = _predict_with_adapter(backend, transformer, network, batch, inputs, False)
    return float(F.mse_loss(student.audio.float(), frozen.audio.float()))


def _euler_audio_rollout(backend, transformer, network, batch, video_noise, audio_noise, steps=6, enabled=True):
    """Multi-step joint Euler rollout from pure noise on the shifted schedules.

    H3's interpolation is x = x0 + sigma * (eps - x0) with the data-pointing
    velocity v = x0 - eps, so dx/dsigma = -v and one Euler descend step from
    sigma_cur to sigma_next is x += (sigma_cur - sigma_next) * v. sigma 1 is a
    fixed point of every shift, so the initial state is the noise itself.
    """
    network.set_enabled(enabled)
    try:
        grid = torch.linspace(1.0, 0.05, steps + 1)
        video_state = video_noise.clone()
        audio_state = audio_noise.clone()
        with torch.no_grad():
            for index in range(steps):
                base_cur = grid[index : index + 1]
                base_next = grid[index + 1 : index + 2]
                video_sigma_cur = shift_sigma(base_cur, VIDEO_FLOW_SHIFT)
                video_sigma_next = shift_sigma(base_next, VIDEO_FLOW_SHIFT)
                audio_sigma_cur = shift_sigma(base_cur, AUDIO_FLOW_SHIFT)
                audio_sigma_next = shift_sigma(base_next, AUDIO_FLOW_SHIFT)
                prediction = backend.predict_training(
                    transformer,
                    batch,
                    video_state,
                    audio_state,
                    1.0 - video_sigma_cur,
                    1.0 - audio_sigma_cur,
                )
                video_state = video_state + (video_sigma_cur - video_sigma_next).reshape(1, 1, 1, 1, 1) * prediction.video
                audio_state = audio_state + (audio_sigma_cur - audio_sigma_next).reshape(1, 1, 1, 1) * prediction.audio
    finally:
        network.set_enabled(True)
    return video_state, audio_state


def _rollout_audio_mse(backend, transformer, network, batch, video_noise, audio_noise, steps=6):
    _, audio_adapted = _euler_audio_rollout(backend, transformer, network, batch, video_noise, audio_noise, steps, enabled=True)
    _, audio_frozen = _euler_audio_rollout(backend, transformer, network, batch, video_noise, audio_noise, steps, enabled=False)
    return float(F.mse_loss(audio_adapted.float(), audio_frozen.float()))


def _audio_only_velocity_mse(backend, transformer, network, batch, seed=555, audio_latents=12):
    gen = torch.Generator().manual_seed(seed)
    z0 = torch.randn((1, 2, 6, audio_latents), generator=gen)
    eps = torch.randn((1, 2, 6, audio_latents), generator=gen)
    inputs = prepare_joint_noisy_inputs(
        None,
        z0,
        None,
        eps,
        torch.tensor([0.5]),
        video_shift=VIDEO_FLOW_SHIFT,
        audio_shift=AUDIO_FLOW_SHIFT,
    )
    audio_batch = dict(batch)
    audio_batch[H3_VIDEO_GEOMETRY_KEY] = [torch.tensor([4, 4], dtype=torch.long)]
    return _audio_velocity_mse(backend, transformer, network, audio_batch, inputs)


def test_image_lora_training_preserves_joint_av_audio_output():
    arms = {}
    for label, weight in (("A", 0.0), ("B", 1.0)):
        transformer, network, _config = _build_model()
        args = create_parser().parse_args([])
        args.seed = 1234
        args.h3_audio_preservation_loss_weight = weight
        trainer = _trainer(args, transformer)
        accelerator = _FakeAccelerator()

        torch.manual_seed(99)
        video = torch.randn(1, 4, 1, 4, 4)
        noise = torch.randn_like(video)
        batch = _image_batch()
        # lr 3e-3 per spec; 100 steps because the spec-mandated tiny configuration
        # converges to its capacity floor only around step ~80 (verified: the floor
        # is robust across lr 3e-3..3e-2, steps 40-200 and network_dim 8/32).
        optimizer = torch.optim.AdamW(network.parameters(), lr=3e-3, weight_decay=0.0)
        image_losses = []
        for step in range(100):
            loss, metrics = _run_step(trainer, args, transformer, network, batch, video, noise, global_step=step)
            image_losses.append(float(metrics["loss/video"]))
            trainer.backward_loss(accelerator, loss)
            optimizer.step()
            optimizer.zero_grad()
        arms[label] = {
            "transformer": transformer,
            "network": network,
            "backend": trainer.backend,
            "image_losses": image_losses,
            "train_batch": batch,
        }

    report = {}
    for label in ("A", "B"):
        transformer = arms[label]["transformer"]
        network = arms[label]["network"]
        backend = arms[label]["backend"]
        image_losses = arms[label]["image_losses"]
        report[label] = {
            "image_initial": image_losses[0],
            "image_final": image_losses[-1],
        }
        for prompt_name, eval_batch in (("train", arms[label]["train_batch"]), ("heldout", _joint_eval_batch(777))):
            inputs, video_noise, audio_noise = _joint_inputs(seed=555)
            report[label][f"audio_only_mse_{prompt_name}"] = _audio_only_velocity_mse(backend, transformer, network, eval_batch)
            report[label][f"audio_velocity_mse_{prompt_name}"] = _audio_velocity_mse(
                backend, transformer, network, eval_batch, inputs
            )
            report[label][f"rollout_mse_{prompt_name}"] = _rollout_audio_mse(
                backend, transformer, network, eval_batch, video_noise, audio_noise
            )

    # Both arms must fit the fixed image target strongly. The tiny 2-layer x 32-dim
    # configuration reaches its capacity floor around ~0.29 of initial MSE.
    for label in ("A", "B"):
        ratio = report[label]["image_final"] / report[label]["image_initial"]
        assert ratio < 0.45, f"arm {label} image MSE ratio {ratio:.4f} >= 0.45 ({report[label]})"

    # Arm A must drift substantially on audio while Arm B holds the base behavior:
    # >= 5x reduction in both audio-only and joint single-step audio velocity MSE,
    # and >= 3.5x reduction in 6-step joint Euler rollout audio MSE (where the
    # intentionally adapted video trajectory enters Q_audio @ K_video^T cross-attn).
    audio_only_a = report["A"]["audio_only_mse_train"] + report["A"]["audio_only_mse_heldout"]
    audio_only_b = report["B"]["audio_only_mse_train"] + report["B"]["audio_only_mse_heldout"]
    velocity_a = report["A"]["audio_velocity_mse_train"] + report["A"]["audio_velocity_mse_heldout"]
    velocity_b = report["B"]["audio_velocity_mse_train"] + report["B"]["audio_velocity_mse_heldout"]
    rollout_a = report["A"]["rollout_mse_train"] + report["A"]["rollout_mse_heldout"]
    rollout_b = report["B"]["rollout_mse_train"] + report["B"]["rollout_mse_heldout"]

    print("\n=== audio preservation A/B proof ===")
    for label in ("A", "B"):
        print(label, {key: round(value, 6) for key, value in report[label].items()})
    print(f"audio-only velocity MSE reduction: {audio_only_a / max(audio_only_b, 1e-12):.2f}x")
    print(f"joint velocity MSE reduction: {velocity_a / max(velocity_b, 1e-12):.2f}x")
    print(f"joint rollout MSE reduction: {rollout_a / max(rollout_b, 1e-12):.2f}x")

    assert velocity_a > 0.0, "arm A shows no audio drift; the proof is vacuous"
    assert audio_only_b * 5.0 <= audio_only_a, (
        f"audio-only velocity MSE reduction {audio_only_a / max(audio_only_b, 1e-12):.2f}x < 5x"
    )
    assert velocity_b * 5.0 <= velocity_a, f"joint velocity MSE reduction {velocity_a / max(velocity_b, 1e-12):.2f}x < 5x"
    assert rollout_b * 3.5 <= rollout_a, f"joint rollout MSE reduction {rollout_a / max(rollout_b, 1e-12):.2f}x < 3.5x"
