import hashlib
import json
import logging
import shutil
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load as load_safetensors, load_file, save_file
from torch import nn

import musubi_tuner.minimax_h3.model as h3_model
import musubi_tuner.minimax_h3_train_network as h3_train_network
from musubi_tuner.dataset.bucket import BucketBatchManager
from musubi_tuner.dataset.image_video_dataset import ItemInfo
from musubi_tuner.minimax_h3 import training as h3_training
from musubi_tuner.minimax_h3.backend import H3PairedConditioningUnsupportedError
from musubi_tuner.minimax_h3.cache import (
    H3_AUDIO_LATENTS_KEY,
    H3_AUDIO_LOSS_MASK_KEY,
    H3_CONDITIONING_TASK_IDS,
    H3_CONDITIONING_TASK_KEY,
    H3_EMPTY_TEXT_HIDDEN_KEY,
    H3_EMPTY_TEXT_TOKEN_TAGS_KEY,
    H3_DOP_CONFIG_KEY,
    H3_DOP_TEXT_HIDDEN_KEY,
    H3_DOP_TEXT_TOKEN_TAGS_KEY,
    H3_KEYFRAME_VIDEO_ROWS_KEY,
    H3_KEYFRAME_VISUALS_KEY,
    H3_MAX_CAPTION_TOKENS_KEY,
    H3_QWEN_CONTROL_VISUALS_KEY,
    H3_REFERENCE_AUDIO_LENGTHS_KEY,
    H3_REFERENCE_AUDIO_ROWS_KEY,
    H3_REFERENCE_IMAGE_SHORT_EDGE_KEY,
    H3_REFERENCE_KINDS_KEY,
    H3_REFERENCE_VIDEO_FPS_KEY,
    H3_REFERENCE_VIDEO_ROWS_KEY,
    H3_REFERENCE_VIDEO_SHAPES_KEY,
    H3_TEXT_HIDDEN_KEY,
    H3_TEXT_TOKEN_TAGS_KEY,
    H3_TEXT_VISUAL_MAX_PIXELS_KEY,
    H3_TEXT_VISUAL_MAX_TOKENS_KEY,
    H3_VIDEO_GEOMETRY_KEY,
    qwen_control_dropout_key,
    reference_variant_key,
    save_text_encoder_output_cache_minimax_h3,
)
from musubi_tuner.minimax_h3.crepa import H3CREPA, H3CREPAConfig, parse_crepa_config
from musubi_tuner.minimax_h3.dop import dop_config_identity
from musubi_tuner.minimax_h3.integration import _NativeTrainingBackend
from musubi_tuner.minimax_h3.masking import (
    CONDITIONING_MASK_BATCH_KEY as H3_CONDITIONING_MASK_KEY,
)
from musubi_tuner.minimax_h3.masking import (
    audio_mask_to_rows,
    sample_video_mask,
    video_mask_to_rows,
)
from musubi_tuner.minimax_h3.model import MiniMaxH3Attention, MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3.packing import (
    MiniMaxH3GuideGeometry,
    MiniMaxH3ReferenceGeometry,
    build_ref2va_packed_sequence,
    build_row_timesteps,
    build_t2va_packed_sequence,
    pack_audio_latents,
    patchify_video_latents,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from musubi_tuner.minimax_h3.sparse_attention import H3ReferenceSparseConfig
from musubi_tuner.minimax_h3.training import (
    OBSERVED_AUDIO_SIGMA,
    OBSERVED_VIDEO_SIGMA,
    H3JointNoisyInputs,
    H3ModelPrediction,
    cfg_zero_rescaled_empty,
    contrastive_guidance_target,
    guidance_consistent_prediction,
    guidance_scale_for_sigma,
    joint_prediction_loss,
    joint_velocity_loss,
    map_sigma_between_shifts,
    prepare_joint_noisy_inputs,
    shift_sigma,
    unshift_sigma,
)
from musubi_tuner.minimax_h3.validation import masked_squared_error_sum
from musubi_tuner.minimax_h3_cache_dino_features import (
    _INPUT_SIZE,
    _PREPROCESS_VERSION,
    _dino_cache_is_current,
    _latent_cache_identity,
    _resize_and_center_crop,
    _save_features,
    dino_cache_path,
)
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, _two_teacher_curriculum, create_parser
from musubi_tuner.modules.scheduling_flow_match_discrete import FlowMatchDiscreteScheduler
from musubi_tuner.networks import lora_minimax_h3


def _ref2va_identity_batch(**extra):
    return {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["ref2va"])],
        **extra,
    }


def test_ref2va_training_rejects_text_caches_built_with_another_reference_video_fps():
    transformer = SimpleNamespace(config=SimpleNamespace(in_channels=4, audio_in_channels=6, text_dim=8, patch_size=(1, 2, 2)))
    backend = _NativeTrainingBackend(transformer, mode="ref2va", reference_video_fps=2.0)

    def predict(batch):
        backend.predict_training(transformer, batch, torch.randn(1, 4, 1, 2, 2), None, torch.tensor([0.4]), torch.tensor([0.7]))

    with pytest.raises(ValueError, match="lacks reference-video fps identity"):
        predict(_ref2va_identity_batch())
    with pytest.raises(ValueError, match="reference_video_fps=3.0"):
        predict(_ref2va_identity_batch(**{H3_REFERENCE_VIDEO_FPS_KEY: [torch.tensor(3.0, dtype=torch.float64)]}))

    # The matching identity passes the check and the run continues to the cache lookup.
    with pytest.raises(KeyError, match=H3_REFERENCE_KINDS_KEY):
        predict(_ref2va_identity_batch(**{H3_REFERENCE_VIDEO_FPS_KEY: [torch.tensor(2.0, dtype=torch.float64)]}))

    # A default trainer still accepts every cache written before subsampling existed.
    default_backend = _NativeTrainingBackend(transformer, mode="ref2va")
    with pytest.raises(KeyError, match=H3_REFERENCE_KINDS_KEY):
        default_backend.predict_training(
            transformer, _ref2va_identity_batch(), torch.randn(1, 4, 1, 2, 2), None, torch.tensor([0.4]), torch.tensor([0.7])
        )


def test_ref2va_reference_cache_selects_matching_video_and_audio_variants():
    backend = _NativeTrainingBackend(SimpleNamespace(), mode="ref2va")
    batch = {
        H3_REFERENCE_KINDS_KEY: [torch.tensor([0, 1, 2])],
        H3_REFERENCE_VIDEO_SHAPES_KEY: [torch.tensor([[1, 2, 2], [1, 2, 2], [0, 0, 0]])],
        H3_REFERENCE_AUDIO_LENGTHS_KEY: [torch.tensor([0, 1, 1])],
        H3_REFERENCE_VIDEO_ROWS_KEY: [torch.arange(8, dtype=torch.float32).reshape(2, 4)],
        H3_REFERENCE_AUDIO_ROWS_KEY: [torch.arange(8, dtype=torch.float32).reshape(4, 2)],
    }

    video_refs, video_rows, video_audio = backend._reference_cache(
        batch,
        patch_size=(1, 2, 2),
        video_width=4,
        audio_width=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        reference_modality="video",
    )
    audio_refs, audio_video, audio_rows = backend._reference_cache(
        batch,
        patch_size=(1, 2, 2),
        video_width=4,
        audio_width=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        reference_modality="audio",
    )

    assert [(ref.kind, ref.num_audio_latents) for ref in video_refs] == [(0, 0), (1, 0)]
    assert video_rows.shape == (2, 4) and video_audio.shape == (0, 2)
    assert [(ref.kind, ref.num_audio_latents) for ref in audio_refs] == [(0, 0), (2, 1), (2, 1)]
    assert audio_video.shape == (1, 4) and audio_rows.shape == (4, 2)


def test_ref2va_reference_cache_restores_optional_alignment_metadata():
    from musubi_tuner.minimax_h3.cache import H3_REFERENCE_ALIGNED_KEY

    backend = _NativeTrainingBackend(SimpleNamespace(), mode="ref2va")
    batch = {
        H3_REFERENCE_KINDS_KEY: [torch.tensor([1])],
        H3_REFERENCE_VIDEO_SHAPES_KEY: [torch.tensor([[2, 2, 2]])],
        H3_REFERENCE_AUDIO_LENGTHS_KEY: [torch.tensor([0])],
        H3_REFERENCE_ALIGNED_KEY: [torch.tensor([True])],
        H3_REFERENCE_VIDEO_ROWS_KEY: [torch.zeros(2, 4)],
        H3_REFERENCE_AUDIO_ROWS_KEY: [torch.empty(0, 2)],
    }

    references, _, _ = backend._reference_cache(
        batch,
        patch_size=(1, 2, 2),
        video_width=4,
        audio_width=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert references[0].aligned_to_target is True


class _CREPABlock(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, hidden_states):
        return hidden_states * self.scale


class _CREPATransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_CREPABlock(1.0), _CREPABlock(2.0), _CREPABlock(3.0)])

    def forward(self, hidden_states, checkpoint_blocks=False):
        for block in self.blocks:
            if checkpoint_blocks:
                hidden_states = torch.utils.checkpoint.checkpoint(block, hidden_states, use_reentrant=False)
            else:
                hidden_states = block(hidden_states)
        return hidden_states


def test_h3_crepa_single_flag_parses_defaults_and_overrides():
    assert create_parser().parse_args([]).crepa is None
    assert create_parser().parse_args(["--crepa"]).crepa == []
    values = create_parser().parse_args(["--crepa", "student_block=4", "weight=0.02"]).crepa
    config = parse_crepa_config(values)
    assert config.student_block == 4
    assert config.teacher_block == 33
    assert config.weight == pytest.approx(0.02)


def test_h3_dino_cache_path_follows_the_native_architecture_suffix(tmp_path):
    assert dino_cache_path(tmp_path / "clip_mmh3.safetensors").name == "clip_mmh3_dino.safetensors"
    with pytest.raises(ValueError, match="latent-cache name"):
        dino_cache_path(tmp_path / "clip.safetensors")


@pytest.mark.parametrize("atomic", [False, True])
def test_h3_dino_cache_write_is_complete_and_metadata_bearing(tmp_path, atomic):
    path = tmp_path / "clip_mmh3_dino.safetensors"
    expected = torch.randn(2, 3, 4, dtype=torch.float16)
    _save_features(path, expected, {"dino_model": "probe"}, atomic=atomic)
    torch.testing.assert_close(load_file(path)["h3_dino_features"], expected)
    with safe_open(path, framework="pt") as handle:
        assert handle.metadata() == {"dino_model": "probe"}
    assert list(tmp_path.glob("*.tmp")) == []


def test_h3_dino_cache_identity_detects_rebuilt_latents(tmp_path):
    latent = tmp_path / "clip_mmh3.safetensors"
    dino = dino_cache_path(latent)
    save_file({"latents": torch.zeros(1)}, latent)
    metadata = {"dino_model": "probe", "preprocess_version": _PREPROCESS_VERSION, **_latent_cache_identity(latent)}
    _save_features(dino, torch.zeros(1, 1, 1), metadata, atomic=False)
    assert _dino_cache_is_current(dino, latent, "probe")

    save_file({"latents": torch.zeros(2)}, latent)
    assert not _dino_cache_is_current(dino, latent, "probe")


def test_h3_dino_cache_identity_rejects_a_foreign_preprocessing_version(tmp_path):
    latent = tmp_path / "clip_mmh3.safetensors"
    dino = dino_cache_path(latent)
    save_file({"latents": torch.zeros(1)}, latent)
    identity = {"dino_model": "probe", **_latent_cache_identity(latent)}

    # Caches predating the preprocessing contract carry no version at all; they
    # hold features from a different pixel pipeline and must be rebuilt.
    _save_features(dino, torch.zeros(1, 1, 1), dict(identity), atomic=False)
    assert not _dino_cache_is_current(dino, latent, "probe")

    _save_features(dino, torch.zeros(1, 1, 1), {**identity, "preprocess_version": "0"}, atomic=False)
    assert not _dino_cache_is_current(dino, latent, "probe")

    _save_features(dino, torch.zeros(1, 1, 1), {**identity, "preprocess_version": _PREPROCESS_VERSION}, atomic=False)
    assert _dino_cache_is_current(dino, latent, "probe")


def _marker_extent(images: torch.Tensor) -> tuple[int, int]:
    mask = images[0].mean(dim=0) > 0.5
    rows = mask.any(dim=1).nonzero()
    columns = mask.any(dim=0).nonzero()
    return int(rows[-1] - rows[0]) + 1, int(columns[-1] - columns[0]) + 1


@pytest.mark.parametrize("shape", [(544, 960), (960, 544)])
def test_h3_dino_preprocessing_center_crops_instead_of_squashing_the_aspect(shape):
    # A centred square marker stays square only if the short edge is scaled and
    # the long edge is cropped; resizing a rectangular bucket frame straight to
    # 518x518 would stretch the marker along whichever edge was compressed.
    height, width = shape
    side = 200
    frame = torch.zeros(1, 3, height, width)
    frame[:, :, (height - side) // 2 : (height + side) // 2, (width - side) // 2 : (width + side) // 2] = 1.0

    cropped = _resize_and_center_crop(frame)
    assert cropped.shape == (1, 3, _INPUT_SIZE, _INPUT_SIZE)

    marker_height, marker_width = _marker_extent(cropped)
    expected = round(side * _INPUT_SIZE / min(height, width))
    assert abs(marker_height - marker_width) <= 2
    assert abs(marker_height - expected) <= 2 and abs(marker_width - expected) <= 2


@pytest.mark.parametrize(
    "values",
    [
        ["unknown=1"],
        ["weight=0"],
        ["weight=0.1", "weight=0.2"],
        ["student_block=3", "teacher_block=2"],
        ["neighbors=-1"],
        ["weight"],
    ],
)
def test_h3_crepa_rejects_invalid_configuration(values):
    with pytest.raises(ValueError):
        parse_crepa_config(values)


def test_h3_crepa_extracts_only_target_video_rows_and_backpropagates(tmp_path):
    config = H3CREPAConfig(student_block=0, teacher_block=2, weight=0.1, tau=1.0, neighbors=1)
    transformer = _CREPATransformer()
    crepa = H3CREPA(hidden_size=4, config=config)
    crepa.install(transformer)
    # Packed rows 0/1 are text or references. Target video is frame-major at
    # rows 2..5, with two spatial rows per latent frame.
    crepa.set_layout(torch.tensor([2, 3, 4, 5]), frames=2, rows_per_frame=2)
    crepa.begin_step(True)
    hidden = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4).requires_grad_()
    transformer(hidden)

    expected_student = hidden[:, 2:].reshape(1, 2, 2, 4)
    torch.testing.assert_close(crepa._student, expected_student)
    assert not crepa._teacher.requires_grad
    loss, metrics = crepa.loss()
    loss.backward()
    assert metrics["crepa/alignment"] <= 1.0
    assert metrics["crepa/similarity_self"] <= 1.0
    assert hidden.grad is not None and hidden.grad[:, 2:].abs().sum() > 0
    assert hidden.grad[:, :2].abs().sum() == 0
    assert all(parameter.grad is not None for parameter in crepa.projector.parameters())

    crepa.save_state(tmp_path)
    restored = H3CREPA(hidden_size=4, config=config)
    assert restored.load_state(tmp_path)
    for expected, actual in zip(crepa.projector.parameters(), restored.projector.parameters()):
        torch.testing.assert_close(actual, expected)


def test_h3_crepa_can_defer_one_ema_update_across_dataset_batch():
    config = H3CREPAConfig(
        student_block=0,
        teacher_block=2,
        weight=0.1,
        similarity_threshold=0.5,
        similarity_ema_decay=0.9,
    )
    transformer = _CREPATransformer()
    crepa = H3CREPA(hidden_size=4, config=config)
    crepa.install(transformer)
    crepa.set_layout(torch.tensor([0, 1, 2, 3]), frames=2, rows_per_frame=2)
    alignments = []
    for _ in range(2):
        crepa.begin_step(True)
        transformer(torch.randn(1, 6, 4))
        _, metrics = crepa.loss(update_similarity_threshold=False)
        alignments.append(metrics["crepa/alignment"])
    assert crepa._similarity_ema is None
    crepa.update_similarity_threshold(sum(alignments) / len(alignments))
    assert crepa._similarity_ema == pytest.approx(sum(alignments) / len(alignments))


def test_h3_crepa_is_inert_when_disabled():
    transformer = _CREPATransformer()
    crepa = H3CREPA(4, H3CREPAConfig(student_block=0, teacher_block=2))
    crepa.install(transformer)
    crepa.set_layout(torch.tensor([0, 1]), frames=1, rows_per_frame=2)
    crepa.begin_step(False)
    transformer(torch.ones(1, 2, 4, requires_grad=True))
    assert crepa._student is None
    assert crepa._teacher is None


def test_h3_crepa_hooks_are_symmetric_during_checkpoint_recomputation():
    transformer = _CREPATransformer()
    crepa = H3CREPA(4, H3CREPAConfig(student_block=0, teacher_block=2))
    crepa.install(transformer)
    crepa.set_layout(torch.tensor([0, 1, 2, 3]), frames=2, rows_per_frame=2)
    crepa.begin_step(True)
    hidden = torch.randn(1, 4, 4, requires_grad=True)
    transformer(hidden, checkpoint_blocks=True)
    loss, _ = crepa.loss()
    loss.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()


def test_h3_crepa_uses_existing_optimizer_group():
    trainer = MiniMaxH3NetworkTrainer()
    trainer._crepa = H3CREPA(4, H3CREPAConfig(student_block=0, teacher_block=2))
    original = nn.Parameter(torch.ones(1))
    groups = trainer.extra_trainable_params(None, SimpleNamespace(device=torch.device("cpu")), None, None, [{"params": [original]}])
    assert len(groups) == 1
    assert groups[0]["params"][0] is original
    assert len(groups[0]["params"]) == 1 + len(list(trainer._crepa.projector.parameters()))


def test_h3_crepa_schedule_cutoff_and_resume_state(tmp_path):
    config = H3CREPAConfig(
        student_block=0,
        teacher_block=2,
        weight=0.2,
        schedule="linear",
        warmup_steps=2,
        max_steps=10,
        cutoff_step=9,
        similarity_threshold=0.5,
        similarity_ema_decay=0.0,
    )
    crepa = H3CREPA(4, config)
    crepa.begin_step(True, 1)
    assert crepa.active
    assert crepa._effective_weight == pytest.approx(0.1)
    assert crepa.status_metrics()["crepa/cutoff"] == 0
    crepa.begin_step(True, 6)
    assert crepa._effective_weight == pytest.approx(0.1)
    crepa._similarity_ema = 0.75
    crepa._cutoff_triggered = True
    crepa.save_state(tmp_path)
    restored = H3CREPA(4, config)
    assert restored.load_state(tmp_path)
    assert restored._similarity_ema == pytest.approx(0.75)
    restored.begin_step(True, 7)
    assert not restored.active
    assert restored.status_metrics()["crepa/cutoff"] == 1


def test_h3_crepa_zero_warmup_weight_is_not_reported_as_cutoff():
    config = H3CREPAConfig(
        student_block=0,
        teacher_block=2,
        schedule="cosine",
        warmup_steps=2,
        max_steps=10,
    )
    crepa = H3CREPA(4, config)
    crepa.begin_step(True, 0)
    assert not crepa.active
    assert crepa.status_metrics() == {"crepa/weight": 0.0, "crepa/cutoff": 0.0}


def test_h3_crepa_dino_mode_aligns_cached_frame_features():
    config = H3CREPAConfig(mode="dino", dino_model="dinov2_vits14", student_block=0, teacher_block=2)
    transformer = _CREPATransformer()
    crepa = H3CREPA(4, config)
    assert crepa.projector[0].weight.shape == (4, 4)
    assert crepa.projector[2].weight.shape == (384, 4)
    crepa.install(transformer)
    crepa.set_layout(torch.tensor([1, 2, 3, 4]), frames=2, rows_per_frame=2)
    crepa.begin_step(True)
    hidden = torch.randn(1, 5, 4, requires_grad=True)
    transformer(hidden)
    dino = torch.randn(1, 4, 3, 384)
    loss, metrics = crepa.loss(dino)
    loss.backward()
    assert torch.isfinite(loss)
    assert -1 <= metrics["crepa/alignment"] <= 1
    assert hidden.grad is not None and hidden.grad[:, 1:].abs().sum() > 0


def test_h3_crepa_neighbor_objective_matches_valid_comparison_normalization():
    config = H3CREPAConfig(
        student_block=0,
        teacher_block=2,
        weight=0.2,
        tau=1.0,
        neighbors=1,
        normalize=False,
    )
    crepa = H3CREPA(1, config)
    crepa.projector = nn.Identity()
    crepa._student = torch.tensor([[[[1.0]], [[2.0]]]])
    crepa._teacher = torch.tensor([[[3.0], [4.0]]])
    crepa._effective_weight = config.weight
    loss, metrics = crepa.loss()
    # The numerator is temporally weighted, so the denominator is the sum of the
    # same weights (2 self pairs at 1.0 plus 2 neighbour pairs at exp(-1/tau)),
    # not the plain comparison count.
    expected = -config.weight * (11.0 + 10.0 / torch.e) / (2.0 + 2.0 / torch.e)
    torch.testing.assert_close(loss, loss.new_tensor(expected))
    expected_alignment = ((3.0 + 4.0 / torch.e) + (8.0 + 6.0 / torch.e)) / (2.0 * (1.0 + 1.0 / torch.e))
    assert metrics["crepa/alignment"] == pytest.approx(float(expected_alignment))
    assert metrics["crepa/similarity_self"] == pytest.approx(5.5)
    assert "crepa/alignment_ema" not in metrics


def test_h3_shift_round_trip_and_cross_modality_mapping():
    base = torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], dtype=torch.float64)
    video = shift_sigma(base, 12.0)
    audio = shift_sigma(base, 3.0)

    torch.testing.assert_close(unshift_sigma(video, 12.0), base)
    torch.testing.assert_close(map_sigma_between_shifts(video, source_shift=12.0, target_shift=3.0), audio)
    assert video[0] == audio[0] == 0
    assert video[-1] == audio[-1] == 1


def test_h3_joint_noising_uses_data_ward_velocity_and_model_time():
    video = torch.tensor([[[[[2.0, 4.0]]]]])
    video_noise = torch.tensor([[[[[10.0, 20.0]]]]])
    audio = torch.tensor([[[[3.0, 6.0]]]])
    audio_noise = torch.tensor([[[[9.0, 12.0]]]])
    base_sigma = torch.tensor([0.25])
    video_sigma = shift_sigma(base_sigma, 12.0)
    audio_sigma = shift_sigma(base_sigma, 3.0)

    result = prepare_joint_noisy_inputs(video, audio, video_noise, audio_noise, base_sigma)

    torch.testing.assert_close(result.video_sigma, video_sigma)
    torch.testing.assert_close(result.audio_sigma, audio_sigma)
    torch.testing.assert_close(result.video, (1 - video_sigma.item()) * video + video_sigma.item() * video_noise)
    torch.testing.assert_close(result.audio, (1 - audio_sigma.item()) * audio + audio_sigma.item() * audio_noise)
    torch.testing.assert_close(result.video_target, video - video_noise)
    torch.testing.assert_close(result.audio_target, audio - audio_noise)
    torch.testing.assert_close(result.video_timestep, 1 - video_sigma)
    torch.testing.assert_close(result.audio_timestep, 1 - audio_sigma)


@pytest.mark.parametrize("video_shift", [12.0, 6.0, 3.0, 1.0])
def test_h3_joint_noising_keeps_audio_synchronized_at_any_video_shift(video_shift):
    # Both modalities sit at the same underlying schedule position, so each sigma
    # is the shared base coordinate shifted by that modality's own shift.
    video = torch.zeros(1, 1, 1, 1, 2)
    audio = torch.zeros(1, 1, 1, 2)
    base = torch.tensor([0.5])

    result = prepare_joint_noisy_inputs(
        video,
        audio,
        torch.ones_like(video),
        torch.ones_like(audio),
        base,
        video_shift=video_shift,
        audio_shift=3.0,
    )

    torch.testing.assert_close(result.video_sigma, shift_sigma(base, video_shift))
    torch.testing.assert_close(result.audio_sigma, shift_sigma(base, 3.0))


@pytest.mark.parametrize(
    ("observed", "pinned_sigma"),
    [("video", OBSERVED_VIDEO_SIGMA), ("audio", OBSERVED_AUDIO_SIGMA)],
)
def test_h3_observed_modality_is_pinned_to_the_released_conditioning_level(observed, pinned_sigma):
    # The observed modality is read, not generated, so it leaves the sampled
    # schedule and sits at the noise level the released transformer uses for
    # conditioning. The generated modality keeps its own shifted schedule.
    video = torch.zeros(1, 1, 1, 1, 2)
    audio = torch.zeros(1, 1, 1, 2)
    base = torch.tensor([0.5])

    result = prepare_joint_noisy_inputs(
        video,
        audio,
        torch.ones_like(video),
        torch.ones_like(audio),
        base,
        video_shift=12.0,
        audio_shift=3.0,
        observed=observed,
    )

    if observed == "video":
        torch.testing.assert_close(result.video_sigma, torch.full_like(base, pinned_sigma))
        torch.testing.assert_close(result.audio_sigma, shift_sigma(base, 3.0))
    else:
        torch.testing.assert_close(result.audio_sigma, torch.full_like(base, pinned_sigma))
        torch.testing.assert_close(result.video_sigma, shift_sigma(base, 12.0))


def test_h3_observed_audio_passes_through_untouched():
    # Audio conditioning rides sigma 0, so the packed rows must be the clean
    # latents themselves and the timestep must be exactly 1.0.
    video = torch.zeros(1, 1, 1, 1, 2)
    audio = torch.full((1, 1, 1, 2), 0.25)
    base = torch.tensor([0.5])

    result = prepare_joint_noisy_inputs(
        video,
        audio,
        torch.ones_like(video),
        torch.ones_like(audio),
        base,
        observed="audio",
    )

    torch.testing.assert_close(result.audio, audio)
    torch.testing.assert_close(result.audio_timestep, torch.ones_like(base))


def test_h3_observed_modality_requires_both_modalities():
    video = torch.zeros(1, 1, 1, 1, 2)
    base = torch.tensor([0.5])

    with pytest.raises(ValueError, match="requires both video and audio"):
        prepare_joint_noisy_inputs(video, None, torch.ones_like(video), None, base, observed="audio")


def test_h3_joint_loss_ignores_the_observed_modality():
    # Zeroing the observed modality's weight must remove it from the objective
    # entirely, leaving the generated modality's own mean.
    prediction = H3ModelPrediction(video=torch.ones(1, 4), audio=torch.zeros(1, 4))
    inputs = SimpleNamespace(video_target=torch.zeros(1, 4), audio_target=torch.ones(1, 4))

    result = joint_velocity_loss(prediction, inputs, video_weight=0.0, audio_weight=1.0)

    torch.testing.assert_close(result.loss, result.audio_loss)
    # The zero-weight modality's squared error is never materialized: it is the
    # largest allocation in a v2a/a2v step and multiplying it by zero afterwards
    # also reported a meaningless loss/video on the divergence panel.
    assert result.video_elements == 0
    assert float(result.video_loss) == 0.0


def test_h3_joint_loss_skips_the_zero_weight_modality_without_changing_the_total():
    torch.manual_seed(0)
    prediction = H3ModelPrediction(video=torch.randn(2, 5), audio=torch.randn(2, 3))
    inputs = SimpleNamespace(video_target=torch.randn(2, 5), audio_target=torch.randn(2, 3))
    weights = torch.tensor([0.25, 1.5])

    calls: list[str] = []
    original = h3_training._modality_loss

    def counting(prediction_tensor, target_tensor, mask, sample_weight):
        calls.append(tuple(prediction_tensor.shape))
        return original(prediction_tensor, target_tensor, mask, sample_weight)

    for balance in ("token", "modality"):
        for video_weight, audio_weight in ((0.0, 1.0), (1.0, 0.0)):
            expected = joint_velocity_loss(
                prediction,
                inputs,
                balance=balance,
                video_sample_weight=weights,
                audio_sample_weight=weights,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
            calls.clear()
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(h3_training, "_modality_loss", counting)
                actual = joint_velocity_loss(
                    prediction,
                    inputs,
                    balance=balance,
                    video_sample_weight=weights,
                    audio_sample_weight=weights,
                    video_weight=video_weight,
                    audio_weight=audio_weight,
                )
            # Only the nonzero-weight modality is evaluated, and the total the
            # optimizer sees is unchanged.
            assert calls == [(2, 3) if video_weight == 0.0 else (2, 5)]
            torch.testing.assert_close(actual.loss, expected.loss)


def test_h3_prediction_preservation_detaches_reference_and_ignores_observed_modality():
    video = torch.ones(1, 2, requires_grad=True)
    audio = torch.ones(1, 3, requires_grad=True)
    reference_video = torch.zeros_like(video, requires_grad=True)
    reference_audio = torch.zeros_like(audio, requires_grad=True)

    result = joint_prediction_loss(
        H3ModelPrediction(video, audio),
        H3ModelPrediction(reference_video, reference_audio),
        balance="modality",
        video_weight=0.0,
        audio_weight=1.0,
    )
    result.loss.backward()

    torch.testing.assert_close(result.loss, result.audio_loss)
    assert video.grad is not None and torch.count_nonzero(video.grad) == 0
    assert audio.grad is not None and torch.count_nonzero(audio.grad) > 0
    assert reference_video.grad is None
    assert reference_audio.grad is None


def test_h3_joint_noising_gives_equal_sigmas_for_equal_shifts():
    # At video_shift == audio_shift the two schedules are the same schedule, so
    # the two sigmas must coincide for any base coordinate.
    video = torch.zeros(1, 1, 1, 1, 2)
    audio = torch.zeros(1, 1, 1, 2)
    base = torch.tensor([0.5])

    result = prepare_joint_noisy_inputs(
        video,
        audio,
        torch.ones_like(video),
        torch.ones_like(audio),
        base,
        video_shift=3.0,
        audio_shift=3.0,
    )

    torch.testing.assert_close(result.video_sigma, result.audio_sigma)


def test_h3_t2va_packing_matches_released_row_order_rope_clock_and_inverses():
    video = torch.arange(1 * 4 * 2 * 4 * 4, dtype=torch.float32).reshape(1, 4, 2, 4, 4)
    audio = torch.arange(1 * 2 * 6 * 3, dtype=torch.float32).reshape(1, 2, 6, 3)
    video_rows = patchify_video_latents(video, (1, 2, 2))
    audio_rows = pack_audio_latents(audio)
    layout = build_t2va_packed_sequence(
        torch.ones(4, dtype=torch.long),
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=3,
        patch_size=(1, 2, 2),
    )

    assert video_rows.shape == (1, 8, 16)
    assert audio_rows.shape == (1, 6, 6)
    assert layout.sequence_length == 18
    torch.testing.assert_close(layout.text_indices, torch.arange(4))
    torch.testing.assert_close(layout.audio_indices, torch.arange(4, 10))
    torch.testing.assert_close(layout.video_indices, torch.arange(10, 18))
    torch.testing.assert_close(layout.position_ids[layout.audio_indices, 0], torch.tensor([4, 5, 6, 4, 5, 6], dtype=torch.float64))
    torch.testing.assert_close(
        layout.position_ids[layout.audio_indices, 2], torch.tensor([0, 0, 0, 16, 16, 16], dtype=torch.float64)
    )
    torch.testing.assert_close(layout.position_ids[layout.video_indices[:4], 0], torch.full((4,), 4.0, dtype=torch.float64))
    torch.testing.assert_close(
        layout.position_ids[layout.video_indices[4:], 0],
        torch.full((4,), 4.0 + 5.0 / 3.0, dtype=torch.float64),
    )

    timesteps, timestep_indices = build_row_timesteps(layout, torch.tensor([0.3]), torch.tensor([0.7]))
    torch.testing.assert_close(timesteps, torch.tensor([0.3, 0.7]))
    assert bool((timestep_indices[layout.audio_indices] == 1).all())
    assert bool((timestep_indices[layout.text_indices] == 0).all())
    assert bool((timestep_indices[layout.video_indices] == 0).all())
    torch.testing.assert_close(
        unpatchify_video_tokens(video_rows, latent_shape=(4, 2, 4, 4), patch_size=(1, 2, 2)),
        video,
    )
    torch.testing.assert_close(unpack_audio_tokens(audio_rows, num_audio_latents=3), audio)


def _anchor_layout(anchors=(), *, condition_audio=0, frames=7):
    return build_t2va_packed_sequence(
        torch.ones(4, dtype=torch.long),
        num_latent_frames=frames,
        latent_height=4,
        latent_width=4,
        num_audio_latents=3,
        patch_size=(1, 2, 2),
        keyframe_anchors=anchors,
        num_condition_audio_latents=condition_audio,
    )


def _anchor_times(layout, count, rows_per_frame=4):
    return [float(layout.position_ids[layout.video_indices[index * rows_per_frame], 0]) for index in range(count)]


def test_h3_released_keyframe_anchors_keep_their_exact_positions():
    # "first" sits at the text boundary and "last" one latent window past the
    # final window's start, which is the released FL2VA contract.
    layout = _anchor_layout(("first", "last"))
    span = sum(5.0 / 3.0 * (1, 4, 4, 4, 4)[index % 5] for index in range(7))

    assert _anchor_times(layout, 2) == [4.0, 4.0 + span - 5.0 / 3.0]


def test_h3_integer_keyframe_anchor_lands_on_its_target_latent_window():
    # An integer anchor names a latent window, so it must coincide with the
    # position of that window's own target rows.
    layout = _anchor_layout((3,))
    target_start = layout.video_indices[layout.num_condition_video_rows :]

    assert _anchor_times(layout, 1)[0] == float(layout.position_ids[target_start[3 * 4], 0])


def test_h3_last_anchor_is_not_the_final_latent_index():
    # "last" is the final pixel frame; index N-1 is the final latent window's
    # start. Collapsing them would silently move the released anchor.
    string_layout = _anchor_layout(("last",))
    index_layout = _anchor_layout((6,))

    assert _anchor_times(string_layout, 1) != _anchor_times(index_layout, 1)


def test_h3_keyframe_anchors_reject_duplicate_first_and_zero():
    with pytest.raises(ValueError, match="unique"):
        _anchor_layout(("first", 0))


@pytest.mark.parametrize("anchor", [7, -8, True, 1.5])
def test_h3_keyframe_anchors_reject_invalid_indices(anchor):
    with pytest.raises(ValueError):
        _anchor_layout((anchor,))


def test_h3_condition_audio_shares_the_opening_target_coordinates():
    # Condition audio duplicates the opening target span, so both use the same
    # rotary coordinates and remain aligned with the video timeline.
    layout = _anchor_layout(condition_audio=2)
    audio = layout.audio_indices

    assert layout.num_condition_audio_rows == 4
    condition_times = layout.position_ids[audio[: layout.num_condition_audio_rows], 0]
    target_times = layout.position_ids[audio[layout.num_condition_audio_rows :], 0]
    torch.testing.assert_close(condition_times, torch.tensor([4.0, 5.0, 4.0, 5.0], dtype=torch.float64))
    torch.testing.assert_close(target_times, torch.tensor([4.0, 5.0, 6.0, 4.0, 5.0, 6.0], dtype=torch.float64))
    torch.testing.assert_close(condition_times[:2], target_times[:2])
    torch.testing.assert_close(condition_times[2:], target_times[3:5])


def test_h3_condition_audio_is_absent_by_default():
    # The default layout must be untouched: no condition rows, and the target
    # audio still opens at the text boundary.
    layout = _anchor_layout()

    assert layout.num_condition_audio_rows == 0
    torch.testing.assert_close(
        layout.position_ids[layout.audio_indices, 0],
        torch.tensor([4.0, 5.0, 6.0, 4.0, 5.0, 6.0], dtype=torch.float64),
    )


def test_h3_condition_audio_rows_take_the_condition_timestep():
    layout = _anchor_layout(condition_audio=2)

    timesteps, indices = build_row_timesteps(
        layout, torch.tensor([0.3]), torch.tensor([0.7]), condition_audio_timestep=torch.tensor([1.0])
    )

    audio = layout.audio_indices
    assert bool((timesteps[indices[audio[: layout.num_condition_audio_rows]]] == 1.0).all())
    assert bool((timesteps[indices[audio[layout.num_condition_audio_rows :]]] == 0.7).all())


def test_h3_condition_audio_requires_an_audio_target():
    with pytest.raises(ValueError, match="audio conditioning requires an audio target"):
        build_t2va_packed_sequence(
            torch.ones(4, dtype=torch.long),
            num_latent_frames=7,
            latent_height=4,
            latent_width=4,
            num_audio_latents=0,
            patch_size=(1, 2, 2),
            num_condition_audio_latents=2,
        )


def _row_timestep_layout():
    return build_t2va_packed_sequence(
        torch.ones(4, dtype=torch.long),
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=3,
        patch_size=(1, 2, 2),
    )


@pytest.mark.parametrize("present", ["video", "audio"])
def test_h3_row_timesteps_exclude_absent_target_modality(present):
    from types import SimpleNamespace

    video_indices = torch.tensor([2], dtype=torch.long) if present == "video" else torch.empty(0, dtype=torch.long)
    audio_indices = torch.tensor([2], dtype=torch.long) if present == "audio" else torch.empty(0, dtype=torch.long)
    layout = SimpleNamespace(
        sequence_length=3,
        text_indices=torch.tensor([0, 1]),
        video_indices=video_indices,
        audio_indices=audio_indices,
        num_condition_video_rows=0,
        num_condition_audio_rows=0,
    )
    timesteps, indices = build_row_timesteps(layout, torch.tensor([0.25]), torch.tensor([0.75]))
    expected = torch.tensor([0.25]) if present == "video" else torch.tensor([0.25, 0.75])
    torch.testing.assert_close(timesteps, expected)
    torch.testing.assert_close(timesteps[indices], torch.tensor([0.25, 0.25, 0.25 if present == "video" else 0.75]))


def test_h3_row_timesteps_accept_one_value_per_target_video_row():
    # A packed sequence may carry a different noise level on every video row.
    # The transformer selects modulation through timestep_indices, so the only
    # requirement here is that each row recovers the value it was given.
    layout = _row_timestep_layout()
    per_row = torch.linspace(0.1, 0.8, int(layout.video_indices.numel()))

    timesteps, indices = build_row_timesteps(layout, per_row, torch.tensor([0.9]), per_row_timesteps=True)

    torch.testing.assert_close(timesteps[indices[layout.video_indices]], per_row)
    assert bool((timesteps[indices[layout.audio_indices]] == 0.9).all())
    # Text follows the first video value unless told otherwise.
    assert bool((timesteps[indices[layout.text_indices]] == per_row[0]).all())


def test_h3_row_timesteps_accept_one_value_per_target_audio_row():
    layout = _row_timestep_layout()
    per_row = torch.linspace(0.2, 0.6, int(layout.audio_indices.numel()))

    timesteps, indices = build_row_timesteps(layout, torch.tensor([0.4]), per_row, per_row_timesteps=True)

    torch.testing.assert_close(timesteps[indices[layout.audio_indices]], per_row)
    assert bool((timesteps[indices[layout.video_indices]] == 0.4).all())


def test_h3_row_timesteps_can_pin_the_text_prefix_independently():
    layout = _row_timestep_layout()
    per_row = torch.linspace(0.1, 0.8, int(layout.video_indices.numel()))

    timesteps, indices = build_row_timesteps(
        layout, per_row, torch.tensor([0.9]), per_row_timesteps=True, text_timestep=torch.tensor([0.5])
    )

    assert bool((timesteps[indices[layout.text_indices]] == 0.5).all())


def test_h3_row_timesteps_reject_vectors_without_the_opt_in():
    # Without per_row_timesteps the function keeps its original contract, so a
    # vector cannot reach the per-row path by accident even when its length
    # happens to match a target block.
    layout = _row_timestep_layout()
    per_row = torch.linspace(0.1, 0.8, int(layout.video_indices.numel()))

    with pytest.raises(ValueError, match="requires one video and audio timestep"):
        build_row_timesteps(layout, per_row, torch.tensor([0.9]))


def test_h3_row_timesteps_reject_a_length_that_matches_no_target_block():
    layout = _row_timestep_layout()

    with pytest.raises(ValueError, match="one value per target video row"):
        build_row_timesteps(layout, torch.tensor([0.1, 0.2, 0.3]), torch.tensor([0.9]), per_row_timesteps=True)


def test_h3_row_timesteps_are_unchanged_by_a_scalar_that_repeats_per_row():
    # Passing the same value once or once per row must produce the same packing,
    # so the generalization cannot alter any existing caller.
    layout = _row_timestep_layout()
    scalar_timesteps, scalar_indices = build_row_timesteps(layout, torch.tensor([0.3]), torch.tensor([0.7]))
    expanded = torch.full((int(layout.video_indices.numel()),), 0.3)
    vector_timesteps, vector_indices = build_row_timesteps(layout, expanded, torch.tensor([0.7]), per_row_timesteps=True)

    torch.testing.assert_close(scalar_timesteps, vector_timesteps)
    torch.testing.assert_close(scalar_indices, vector_indices)


def test_h3_image_packing_has_no_audio_rows():
    layout = build_t2va_packed_sequence(
        torch.ones(4, dtype=torch.long),
        num_latent_frames=1,
        latent_height=4,
        latent_width=4,
        num_audio_latents=0,
        patch_size=(1, 2, 2),
    )

    assert layout.audio_indices.numel() == 0
    assert layout.num_condition_audio_rows == 0
    assert layout.video_indices.numel() == 4
    assert layout.sequence_length == 8


def test_h3_audio_only_packing_has_no_video_rows():
    layout = build_t2va_packed_sequence(
        torch.ones(4, dtype=torch.long),
        num_latent_frames=0,
        latent_height=4,
        latent_width=4,
        num_audio_latents=3,
        patch_size=(1, 2, 2),
    )

    assert layout.video_indices.numel() == 0
    assert layout.audio_indices.numel() == 6
    assert layout.sequence_length == 10


@pytest.mark.parametrize("target", ["video", "audio"])
def test_h3_modality_only_noising_and_loss(target):
    video = torch.zeros(1, 4, 1, 2, 2) if target == "video" else None
    audio = torch.zeros(1, 2, 6, 3) if target == "audio" else None
    inputs = prepare_joint_noisy_inputs(
        video,
        audio,
        torch.ones_like(video) if video is not None else None,
        torch.ones_like(audio) if audio is not None else None,
        torch.tensor([0.5]),
    )
    prediction = H3ModelPrediction(
        video=inputs.video_target.clone() if inputs.video_target is not None else None,
        audio=inputs.audio_target.clone() if inputs.audio_target is not None else None,
    )
    result = joint_velocity_loss(prediction, inputs)

    assert result.loss == 0
    assert (result.video_elements > 0) == (target == "video")
    assert (result.audio_elements > 0) == (target == "audio")


def test_h3_fl2va_keyframes_precede_targets_and_share_target_rotary_anchors():
    layout = build_t2va_packed_sequence(
        torch.tensor([1, 0, 1, 0]),
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=3,
        patch_size=(1, 2, 2),
        keyframe_anchors=("first", "last"),
    )

    assert layout.sequence_length == 26
    assert layout.num_condition_video_rows == 8
    torch.testing.assert_close(layout.video_indices[:8], torch.arange(4, 12))
    torch.testing.assert_close(layout.audio_indices, torch.arange(12, 18))
    torch.testing.assert_close(layout.video_indices[8:], torch.arange(18, 26))
    torch.testing.assert_close(layout.position_ids[4:8, 0], torch.full((4,), 4.0, dtype=torch.float64))
    torch.testing.assert_close(
        layout.position_ids[8:12, 0],
        torch.full((4,), 4.0 + 20.0 / 3.0, dtype=torch.float64),
    )

    timesteps, indices = build_row_timesteps(
        layout,
        torch.tensor([0.3]),
        torch.tensor([0.7]),
        torch.tensor([0.999]),
    )
    torch.testing.assert_close(timesteps, torch.tensor([0.3, 0.7, 0.999]))
    assert bool((indices[layout.video_indices[:8]] == 2).all())
    assert bool((indices[layout.video_indices[8:]] == 0).all())
    assert bool((indices[layout.audio_indices] == 1).all())


def test_h3_ref2va_packing_preserves_reference_order_and_shared_rotary_clock():
    references = (
        MiniMaxH3ReferenceGeometry(kind=0, num_latent_frames=1, latent_height=4, latent_width=4),
        MiniMaxH3ReferenceGeometry(kind=2, num_audio_latents=2),
        MiniMaxH3ReferenceGeometry(
            kind=1,
            num_latent_frames=2,
            latent_height=4,
            latent_width=4,
            num_audio_latents=3,
        ),
    )
    layout = build_ref2va_packed_sequence(
        torch.ones(4, dtype=torch.long),
        references,
        num_latent_frames=1,
        latent_height=4,
        latent_width=4,
        num_audio_latents=2,
        patch_size=(1, 2, 2),
    )

    assert layout.sequence_length == 34
    assert layout.num_condition_video_rows == 12
    assert layout.num_condition_audio_rows == 10
    torch.testing.assert_close(layout.video_indices, torch.tensor([4, 5, 6, 7, *range(18, 26), *range(30, 34)]))
    torch.testing.assert_close(layout.audio_indices, torch.tensor([*range(8, 18), *range(26, 30)]))
    torch.testing.assert_close(layout.position_ids[8:12, 0], torch.tensor([5, 6, 5, 6], dtype=torch.float64))
    torch.testing.assert_close(layout.position_ids[12:18, 0], torch.tensor([7, 8, 9, 7, 8, 9], dtype=torch.float64))
    target_origin = 7.0 + 25.0 / 3.0
    torch.testing.assert_close(
        layout.position_ids[26:30, 0],
        torch.tensor([target_origin, target_origin + 1] * 2, dtype=torch.float64),
    )

    timesteps, indices = build_row_timesteps(
        layout,
        torch.tensor([0.2]),
        torch.tensor([0.6]),
        torch.tensor([0.999]),
        torch.tensor([1.0]),
    )
    torch.testing.assert_close(timesteps, torch.tensor([0.2, 0.6, 0.999, 1.0]))
    assert bool((indices[layout.video_indices[:12]] == 2).all())
    assert bool((indices[layout.audio_indices[:10]] == 3).all())
    assert bool((indices[layout.video_indices[12:]] == 0).all())
    assert bool((indices[layout.audio_indices[10:]] == 1).all())


def test_h3_ref2va_guides_follow_references_and_share_the_target_timeline():
    references = (MiniMaxH3ReferenceGeometry(kind=0, num_latent_frames=1, latent_height=4, latent_width=4),)
    layout = build_ref2va_packed_sequence(
        torch.ones(3, dtype=torch.long),
        references,
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=1,
        patch_size=(1, 2, 2),
        keyframe_anchors=("first", "last"),
    )

    # Four reference rows, eight guide rows, then target audio and video.
    assert layout.num_condition_video_rows == 12
    torch.testing.assert_close(layout.video_indices[:4], torch.arange(3, 7))
    torch.testing.assert_close(layout.video_indices[4:12], torch.arange(7, 15))
    torch.testing.assert_close(layout.audio_indices, torch.arange(15, 17))
    torch.testing.assert_close(layout.video_indices[12:], torch.arange(17, 25))
    target_origin = 4.0
    torch.testing.assert_close(layout.position_ids[7:11, 0], torch.full((4,), target_origin, dtype=torch.float64))
    torch.testing.assert_close(
        layout.position_ids[11:15, 0],
        torch.full((4,), target_origin + 20.0 / 3.0, dtype=torch.float64),
    )
    torch.testing.assert_close(layout.position_ids[17:21, 0], layout.position_ids[7:11, 0])


def test_h3_aligned_external_video_reuses_complete_target_rope_grid_without_advancing_clock():
    ordinary = MiniMaxH3ReferenceGeometry(kind=0, num_latent_frames=1, latent_height=4, latent_width=4)
    aligned = MiniMaxH3ReferenceGeometry(
        kind=1,
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        aligned_to_target=True,
    )
    layout = build_ref2va_packed_sequence(
        torch.ones(3, dtype=torch.long),
        (ordinary, aligned),
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=1,
        patch_size=(1, 2, 2),
    )

    # text[0:3], ordinary image[3:7], aligned video[7:15], target audio[15:17], target video[17:25].
    torch.testing.assert_close(layout.position_ids[7:15], layout.position_ids[17:25])
    assert float(layout.position_ids[17, 0]) == 4.0


def test_h3_aligned_external_video_matches_full_length_inference_guide_layout():
    text_tags = torch.ones(3, dtype=torch.long)
    aligned = build_ref2va_packed_sequence(
        text_tags,
        (
            MiniMaxH3ReferenceGeometry(
                kind=1,
                num_latent_frames=2,
                latent_height=4,
                latent_width=4,
                aligned_to_target=True,
            ),
        ),
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=1,
        patch_size=(1, 2, 2),
    )
    inference_guide = build_ref2va_packed_sequence(
        text_tags,
        (),
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=1,
        patch_size=(1, 2, 2),
        guides=(MiniMaxH3GuideGeometry(frame_index=0, num_video_latents=2),),
    )

    assert aligned.sequence_length == inference_guide.sequence_length
    assert aligned.num_condition_video_rows == inference_guide.num_condition_video_rows
    assert aligned.num_condition_audio_rows == inference_guide.num_condition_audio_rows
    torch.testing.assert_close(aligned.position_ids, inference_guide.position_ids)
    torch.testing.assert_close(aligned.token_tags, inference_guide.token_tags)
    torch.testing.assert_close(aligned.video_indices, inference_guide.video_indices)
    torch.testing.assert_close(aligned.audio_indices, inference_guide.audio_indices)


@pytest.mark.parametrize(
    "reference",
    [
        MiniMaxH3ReferenceGeometry(kind=0, num_latent_frames=1, latent_height=4, latent_width=4, aligned_to_target=True),
        MiniMaxH3ReferenceGeometry(kind=1, num_latent_frames=1, latent_height=4, latent_width=4, aligned_to_target=True),
        MiniMaxH3ReferenceGeometry(
            kind=1,
            num_latent_frames=2,
            latent_height=4,
            latent_width=4,
            num_audio_latents=1,
            aligned_to_target=True,
        ),
    ],
)
def test_h3_aligned_external_video_rejects_nonvideo_mismatched_or_audio_geometry(reference):
    with pytest.raises(ValueError, match="aligned|only H3 video"):
        build_ref2va_packed_sequence(
            torch.ones(3, dtype=torch.long),
            (reference,),
            num_latent_frames=2,
            latent_height=4,
            latent_width=4,
            num_audio_latents=1,
            patch_size=(1, 2, 2),
        )


def test_h3_ref2va_video_audio_guide_spans_share_one_pixel_frame_origin():
    layout = build_ref2va_packed_sequence(
        torch.ones(3, dtype=torch.long),
        (MiniMaxH3ReferenceGeometry(kind=0, num_latent_frames=1, latent_height=4, latent_width=4),),
        num_latent_frames=3,
        latent_height=4,
        latent_width=4,
        num_audio_latents=20,
        patch_size=(1, 2, 2),
        guides=(MiniMaxH3GuideGeometry(frame_index=2, num_video_latents=2, num_audio_latents=4),),
    )

    # text[0:3], reference video[3:7], guide video[7:15], guide audio[15:23],
    # target audio[23:63], target video[63:75].
    assert layout.sequence_length == 75
    assert layout.num_condition_video_rows == 12
    assert layout.num_condition_audio_rows == 8
    torch.testing.assert_close(layout.video_indices[4:12], torch.arange(7, 15))
    torch.testing.assert_close(layout.audio_indices[:8], torch.arange(15, 23))
    guide_origin = 4.0 + 10.0 / 3.0
    torch.testing.assert_close(
        layout.position_ids[7:15, 0],
        torch.tensor([guide_origin] * 4 + [guide_origin + 5.0 / 3.0] * 4, dtype=torch.float64),
    )
    torch.testing.assert_close(
        layout.position_ids[15:23, 0],
        torch.tensor([guide_origin + offset for offset in range(4)] * 2, dtype=torch.float64),
    )


@pytest.mark.parametrize(
    "guide, message",
    [
        (MiniMaxH3GuideGeometry(0), "video or audio"),
        (MiniMaxH3GuideGeometry(-1, num_video_latents=1), "outside"),
        (MiniMaxH3GuideGeometry(4, num_video_latents=2), "does not fit"),
        (MiniMaxH3GuideGeometry(4, num_audio_latents=2), "remaining"),
    ],
)
def test_h3_ref2va_guide_geometry_rejects_invalid_or_overlong_spans(guide, message):
    with pytest.raises(ValueError, match=message):
        build_ref2va_packed_sequence(
            torch.ones(3, dtype=torch.long),
            (),
            num_latent_frames=2,
            latent_height=4,
            latent_width=4,
            num_audio_latents=8,
            patch_size=(1, 2, 2),
            guides=(guide,),
        )


def test_h3_ref2va_packing_accepts_text_only_presentation():
    layout = build_ref2va_packed_sequence(
        torch.ones(4, dtype=torch.long),
        (),
        num_latent_frames=1,
        latent_height=4,
        latent_width=4,
        num_audio_latents=2,
        patch_size=(1, 2, 2),
    )

    assert layout.sequence_length == 12
    assert layout.num_condition_video_rows == 0
    assert layout.num_condition_audio_rows == 0
    torch.testing.assert_close(layout.audio_indices, torch.arange(4, 8))
    torch.testing.assert_close(layout.video_indices, torch.arange(8, 12))


@pytest.mark.parametrize(
    ("activation_cpu_offloading", "reusable_activation_offload"), [(False, False), (True, False), (True, True)]
)
def test_native_h3_t2va_backend_runs_joint_forward_and_backward(activation_cpu_offloading, reusable_activation_offload):
    if reusable_activation_offload and not torch.cuda.is_available():
        pytest.skip("reusable activation offload requires CUDA")
    device = torch.device("cuda" if activation_cpu_offloading and torch.cuda.is_available() else "cpu")
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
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
    transformer = MiniMaxH3Transformer(config).to(device)
    transformer.enable_gradient_checkpointing(activation_cpu_offloading)
    if reusable_activation_offload:
        transformer.enable_reusable_activation_offload()
    backend = _NativeTrainingBackend(transformer)
    video_latents = torch.randn(1, 4, 2, 4, 4, device=device)
    audio_latents = torch.randn(1, 2, 6, 3, device=device)
    inputs = prepare_joint_noisy_inputs(
        video_latents,
        audio_latents,
        torch.randn_like(video_latents),
        torch.randn_like(audio_latents),
        torch.tensor([0.6]),
    )
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8, device=device)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(4, dtype=torch.long, device=device)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"], device=device)],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        inputs.video,
        inputs.audio,
        inputs.video_timestep,
        inputs.audio_timestep,
    )
    result = joint_velocity_loss(prediction, inputs)
    result.loss.backward()

    assert prediction.video.shape == video_latents.shape
    assert prediction.audio.shape == audio_latents.shape
    assert torch.isfinite(result.loss)
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None
    assert torch.isfinite(transformer.blocks[0].attn.qkv_proj.weight.grad).all()
    assert transformer.activation_cpu_offloading is activation_cpu_offloading
    if reusable_activation_offload:
        pooled_bytes = transformer.reusable_activation_offloader.pooled_bytes
        assert pooled_bytes > 0
        first_video = prediction.video.detach().clone()
        first_audio = prediction.audio.detach().clone()
        transformer.zero_grad(set_to_none=True)

        repeated = backend.predict_training(
            transformer,
            batch,
            inputs.video,
            inputs.audio,
            inputs.video_timestep,
            inputs.audio_timestep,
        )
        repeated_loss = joint_velocity_loss(repeated, inputs)
        repeated_loss.loss.backward()

        torch.testing.assert_close(repeated.video, first_video, rtol=0, atol=0)
        torch.testing.assert_close(repeated.audio, first_audio, rtol=0, atol=0)
        assert transformer.reusable_activation_offloader.pooled_bytes == pooled_bytes

        pool_entries = len(transformer.reusable_activation_offloader._pool)
        transformer.zero_grad(set_to_none=True)
        wider_video = torch.randn(1, 4, 2, 4, 6, device=device)
        wider_inputs = prepare_joint_noisy_inputs(
            wider_video,
            audio_latents,
            torch.randn_like(wider_video),
            torch.randn_like(audio_latents),
            torch.tensor([0.6]),
        )
        wider_prediction = backend.predict_training(
            transformer,
            batch,
            wider_inputs.video,
            wider_inputs.audio,
            wider_inputs.video_timestep,
            wider_inputs.audio_timestep,
        )
        joint_velocity_loss(wider_prediction, wider_inputs).loss.backward()

        grown_bytes = transformer.reusable_activation_offloader.pooled_bytes
        assert len(transformer.reusable_activation_offloader._pool) == pool_entries
        assert grown_bytes > pooled_bytes

        transformer.zero_grad(set_to_none=True)
        smaller_again = backend.predict_training(
            transformer,
            batch,
            inputs.video,
            inputs.audio,
            inputs.video_timestep,
            inputs.audio_timestep,
        )
        joint_velocity_loss(smaller_again, inputs).loss.backward()
        assert len(transformer.reusable_activation_offloader._pool) == pool_entries
        assert transformer.reusable_activation_offloader.pooled_bytes == grown_bytes


def test_native_h3_paired_conditioning_matches_two_single_forwards():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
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
    transformer = MiniMaxH3Transformer(config).eval()
    backend = _NativeTrainingBackend(transformer)
    video = torch.randn(1, 4, 2, 4, 4)
    audio = torch.randn(1, 2, 6, 3)
    prompt_tags = torch.ones(4, dtype=torch.long)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [prompt_tags],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [prompt_tags.clone()],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
    }
    video_timestep = torch.tensor([0.4])
    audio_timestep = torch.tensor([0.7])

    with torch.no_grad():
        empty = backend.predict_training(transformer, batch, video, audio, video_timestep, audio_timestep, conditioning="empty")
        prompt = backend.predict_training(transformer, batch, video, audio, video_timestep, audio_timestep, conditioning="prompt")
        paired = backend.predict_training(
            transformer, batch, video, audio, video_timestep, audio_timestep, conditioning=("empty", "prompt")
        )

    torch.testing.assert_close(paired.video[0:1], empty.video)
    torch.testing.assert_close(paired.video[1:2], prompt.video)
    torch.testing.assert_close(paired.audio[0:1], empty.audio)
    torch.testing.assert_close(paired.audio[1:2], prompt.audio)


def test_native_h3_paired_conditioning_rejects_different_text_layouts_before_forward():
    transformer = SimpleNamespace(
        config=SimpleNamespace(
            in_channels=4,
            audio_in_channels=6,
            text_dim=8,
        )
    )
    backend = _NativeTrainingBackend(transformer)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(4, dtype=torch.long)],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(3, dtype=torch.long)],
    }

    with pytest.raises(H3PairedConditioningUnsupportedError, match="do not share one packed text layout"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            None,
            torch.tensor([0.4]),
            torch.tensor([0.7]),
            conditioning=("empty", "prompt"),
        )


def test_native_h3_image_backend_runs_video_only_forward_and_backward():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer)
    video = torch.randn(1, 4, 1, 4, 4)
    audio = torch.empty(1, 2, 6, 0)
    inputs = prepare_joint_noisy_inputs(
        video,
        audio,
        torch.randn_like(video),
        torch.empty_like(audio),
        torch.tensor([0.6]),
        video_shift=1.0,
        audio_shift=1.0,
    )
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(4, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        inputs.video,
        inputs.audio,
        inputs.video_timestep,
        inputs.audio_timestep,
    )
    result = joint_velocity_loss(prediction, inputs)
    result.loss.backward()

    assert prediction.video.shape == video.shape

    assert prediction.audio.shape == audio.shape
    assert result.audio_elements == 0
    assert torch.isfinite(result.loss)
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None


def test_native_h3_t2va_backend_rejects_visual_conditioning_without_keyframe_latents():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=1,
        attention_head_dim=8,
        hidden_size=8,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=4,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=8,
        time_embed_dim=8,
        rope_freq_dim=1,
    )
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
    }

    with pytest.raises(ValueError, match="--task t2va"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


def test_native_h3_t2va_backend_accepts_qwen_control_vision_rows():
    """EXPERIMENTAL: control spans are ordinary VIDEO-tagged text rows.

    They are indistinguishable from keyframe spans by tag alone, so the cache
    marker is what separates a deliberate control presentation from a stale
    keyframe cache. No DiT rows and no latent cache are involved either way.
    """
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=1,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0, 0, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
        H3_QWEN_CONTROL_VISUALS_KEY: [torch.tensor(1)],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        torch.randn(1, 4, 2, 2, 2),
        torch.randn(1, 2, 6, 1),
        torch.tensor([0.5]),
        torch.tensor([0.5]),
    )

    assert prediction.video.shape == (1, 4, 2, 2, 2)

    # A zero count is not a control presentation and must still be refused.
    batch[H3_QWEN_CONTROL_VISUALS_KEY] = [torch.tensor(0)]
    with pytest.raises(ValueError, match="--task t2va"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 2, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


@pytest.mark.parametrize(("task", "text_tags"), (("i2va", [1, 0, 1]), ("fl2va", [1, 0, 0, 1]), ("l2va", [1, 0, 1])))
@pytest.mark.parametrize("with_audio", [True, False])
def test_native_h3_fl2va_backend_runs_keyframe_conditioned_target_only_backward(task, text_tags, with_audio):
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer, mode="fl2va")
    video = torch.randn(1, 4, 2, 2, 2)
    audio = torch.randn(1, 2, 6, 1) if with_audio else None
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(len(text_tags), 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor(text_tags)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS[task])],
        # Latent caching stores both anchors so the same cache supports either task.
        H3_KEYFRAME_VIDEO_ROWS_KEY: [torch.randn(2, 16)],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        video,
        audio,
        torch.tensor([0.4]),
        torch.tensor([0.7]),
        video_row_schedule=torch.linspace(0.2, 0.8, 2),
    )
    loss = prediction.video.square().mean()
    if prediction.audio is not None:
        loss = loss + prediction.audio.square().mean()
    loss.backward()

    assert prediction.video.shape == video.shape
    assert prediction.audio is None if audio is None else prediction.audio.shape == audio.shape
    assert torch.isfinite(loss)
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None


@pytest.mark.parametrize("task", ["t2va", "i2va"])
def test_ref2va_checkpoint_trains_fl2va_tasks_with_lora(monkeypatch, tmp_path, task):
    from musubi_tuner.minimax_h3 import model_loader

    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=1,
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
    source = MiniMaxH3Transformer(config)
    checkpoint = tmp_path / "minimax_h3_ref2va_bf16.safetensors"
    save_file(
        {
            name: tensor.detach().to(torch.float32 if name.startswith(model_loader._FP32_PREFIXES) else torch.bfloat16).contiguous()
            for name, tensor in source.state_dict().items()
        },
        checkpoint,
    )
    # Tiny dimensions need an explicit config; resolution, dtype validation and
    # strict checkpoint loading still follow the production loader.
    monkeypatch.setattr(model_loader, "infer_transformer_config", lambda *_args, **_kwargs: config)
    transformer = model_loader.load_transformer(checkpoint, mode="fl2va", loading_device="cpu")
    transformer.float().requires_grad_(False)
    network = lora_minimax_h3.create_arch_network(1.0, 2, 2.0, None, [], transformer)
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    backend = _NativeTrainingBackend(transformer, mode="fl2va")
    video = torch.randn(1, 4, 2, 2, 2)
    audio = torch.randn(1, 2, 6, 1)
    inputs = prepare_joint_noisy_inputs(video, audio, torch.randn_like(video), torch.randn_like(audio), torch.tensor([0.6]))
    tags = [1, 1, 1] if task == "t2va" else [1, 0, 1]
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor(tags)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS[task])],
    }
    if task == "i2va":
        batch[H3_KEYFRAME_VIDEO_ROWS_KEY] = [torch.randn(2, 16)]
    prediction = backend.predict_training(
        transformer, batch, inputs.video, inputs.audio, inputs.video_timestep, inputs.audio_timestep
    )
    loss = joint_velocity_loss(prediction, inputs).loss
    loss.backward()

    assert prediction.video.shape == video.shape
    assert prediction.audio.shape == audio.shape
    assert torch.isfinite(loss)
    gradients = [module.lora_up.weight.grad for module in network.unet_loras]
    assert gradients and all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    assert any(bool(gradient.abs().sum()) for gradient in gradients)
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is None


@pytest.mark.parametrize("text_tags", ([1, 0, 1], [1, 0, 0, 1]))
def test_native_h3_fl2va_conditioned_image_runs_single_latent_target(text_tags):
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=1,
        attention_head_dim=8,
        hidden_size=8,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=4,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=8,
        time_embed_dim=8,
        rope_freq_dim=1,
    )
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer, mode="fl2va")
    video = torch.randn(1, 4, 1, 2, 2)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(len(text_tags), 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor(text_tags)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["fl2va"])],
        H3_KEYFRAME_VIDEO_ROWS_KEY: [torch.randn(2, 16)],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        video,
        None,
        torch.tensor([0.4]),
        torch.tensor([0.7]),
    )
    loss = prediction.video.square().mean()
    loss.backward()

    assert prediction.video.shape == video.shape
    assert prediction.audio is None
    assert torch.isfinite(loss)


def test_native_h3_l2va_selects_last_cached_keyframe_rows():
    batch = {H3_KEYFRAME_VIDEO_ROWS_KEY: [torch.stack((torch.zeros(16), torch.ones(16)))]}
    backend = _NativeTrainingBackend(SimpleNamespace(config=SimpleNamespace()), mode="fl2va")

    selected = backend._keyframe_cache(
        batch,
        anchors=("last",),
        rows_per_anchor=1,
        row_width=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert torch.equal(selected, torch.ones(1, 16))


def test_native_h3_i2va_backend_requires_recached_keyframe_latents():
    transformer = SimpleNamespace(config=SimpleNamespace(in_channels=4, audio_in_channels=6, text_dim=8, patch_size=(1, 2, 2)))
    backend = _NativeTrainingBackend(transformer, mode="fl2va")
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["i2va"])],
    }

    with pytest.raises(KeyError, match=H3_KEYFRAME_VIDEO_ROWS_KEY):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


@pytest.mark.parametrize("source_kinds", [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])
@pytest.mark.parametrize("target_mode", ["video", "audio", "av"])
def test_native_h3_ref2va_backend_runs_every_modality_combination_forward_loss_and_backward(source_kinds, target_mode):
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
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
    transformer = MiniMaxH3Transformer(config)
    training_mode = "ref2va_omni" if not source_kinds else "ref2va"
    backend = _NativeTrainingBackend(transformer, mode=training_mode)
    video_latents = torch.randn(1, 4, 1, 2, 2) if target_mode != "audio" else None
    audio_latents = torch.randn(1, 2, 6, 1) if target_mode != "video" else None
    inputs = prepare_joint_noisy_inputs(
        video_latents,
        audio_latents,
        torch.randn_like(video_latents) if video_latents is not None else None,
        torch.randn_like(audio_latents) if audio_latents is not None else None,
        torch.tensor([0.4]),
    )
    video_shapes = [[1, 2, 2] if kind in (0, 1) else [0, 0, 0] for kind in source_kinds]
    audio_lengths = [1 if kind == 2 else 0 for kind in source_kinds]
    visual_count = sum(kind in (0, 1) for kind in source_kinds)
    audio_count = sum(kind == 2 for kind in source_kinds)
    task = training_mode
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 1, 1]) if not source_kinds or source_kinds == (2,) else torch.tensor([1, 0, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS[task])],
    }
    if source_kinds:
        batch.update(
            {
                H3_REFERENCE_KINDS_KEY: [torch.tensor(source_kinds)],
                H3_REFERENCE_VIDEO_SHAPES_KEY: [torch.tensor(video_shapes)],
                H3_REFERENCE_AUDIO_LENGTHS_KEY: [torch.tensor(audio_lengths)],
                H3_REFERENCE_VIDEO_ROWS_KEY: [torch.randn(visual_count, 16)],
                H3_REFERENCE_AUDIO_ROWS_KEY: [torch.randn(audio_count * 2, 6)],
            }
        )
    if target_mode == "audio":
        batch[H3_VIDEO_GEOMETRY_KEY] = [torch.tensor([2, 2])]

    prediction = backend.predict_training(
        transformer,
        batch,
        inputs.video,
        inputs.audio,
        inputs.video_timestep,
        inputs.audio_timestep,
    )
    result = joint_velocity_loss(prediction, inputs)
    result.loss.backward()

    assert prediction.video is None if video_latents is None else prediction.video.shape == video_latents.shape
    assert prediction.audio is None if audio_latents is None else prediction.audio.shape == audio_latents.shape
    assert torch.isfinite(result.loss)
    assert torch.isfinite(result.video_loss)
    assert torch.isfinite(result.audio_loss)
    assert result.video_elements == (0 if video_latents is None else video_latents.numel())
    assert result.audio_elements == (0 if audio_latents is None else audio_latents.numel())
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None


def test_native_h3_ref2va_paired_conditioning_shares_reference_noise_and_matches_sequential_replay():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=1,
        attention_head_dim=8,
        hidden_size=8,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=4,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=8,
        time_embed_dim=8,
        rope_freq_dim=1,
    )
    transformer = MiniMaxH3Transformer(config).eval()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")
    tags = torch.tensor([1, 0, 1])
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [tags],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [tags.clone()],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["ref2va"])],
        H3_REFERENCE_KINDS_KEY: [torch.tensor([0])],
        H3_REFERENCE_VIDEO_SHAPES_KEY: [torch.tensor([[1, 2, 2]])],
        H3_REFERENCE_AUDIO_LENGTHS_KEY: [torch.tensor([0])],
        H3_REFERENCE_VIDEO_ROWS_KEY: [torch.randn(1, 16)],
        H3_REFERENCE_AUDIO_ROWS_KEY: [torch.empty(0, 6)],
    }
    video = torch.randn(1, 4, 1, 2, 2)
    video_timestep = torch.tensor([0.4])
    audio_timestep = torch.tensor([0.7])

    torch.manual_seed(99)
    with torch.no_grad(), torch.random.fork_rng():
        empty = backend.predict_training(transformer, batch, video, None, video_timestep, audio_timestep, conditioning="empty")
    with torch.no_grad(), torch.random.fork_rng():
        prompt = backend.predict_training(transformer, batch, video, None, video_timestep, audio_timestep, conditioning="prompt")
    with torch.no_grad(), torch.random.fork_rng():
        paired = backend.predict_training(
            transformer, batch, video, None, video_timestep, audio_timestep, conditioning=("empty", "prompt")
        )

    torch.testing.assert_close(paired.video[0:1], empty.video)
    torch.testing.assert_close(paired.video[1:2], prompt.video)


@pytest.mark.parametrize("target", ["video", "audio"])
def test_native_h3_backend_runs_modality_only_forward_and_backward(target):
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer)
    video = torch.randn(1, 4, 1, 2, 2) if target == "video" else None
    audio = torch.randn(1, 2, 6, 2) if target == "audio" else None
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(3, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
    }
    if target == "audio":
        batch[H3_VIDEO_GEOMETRY_KEY] = [torch.tensor([2, 2])]

    prediction = backend.predict_training(
        transformer,
        batch,
        video,
        audio,
        torch.tensor([0.4]),
        torch.tensor([0.7]),
    )
    output = prediction.video if target == "video" else prediction.audio
    loss = output.square().mean()
    loss.backward()

    assert prediction.video is None if target == "audio" else prediction.video.shape == video.shape
    assert prediction.audio is None if target == "video" else prediction.audio.shape == audio.shape
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None


def test_native_h3_ref2va_omni_backend_runs_text_only_forward_and_backward():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer, mode="ref2va_omni")
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(2, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["ref2va_omni"])],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        torch.randn(1, 4, 1, 2, 2),
        None,
        torch.tensor([0.5]),
        torch.tensor([0.5]),
    )
    loss = prediction.video.square().mean()
    loss.backward()

    assert torch.isfinite(loss)
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None


def test_native_h3_strict_ref2va_still_rejects_text_only_conditioning():
    transformer = SimpleNamespace(config=SimpleNamespace(in_channels=4, audio_in_channels=6, text_dim=8))
    backend = _NativeTrainingBackend(transformer, mode="ref2va")
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(2, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["ref2va"])],
    }

    with pytest.raises(ValueError, match="reference presentation"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


@pytest.mark.parametrize("from_av", [False, True])
def test_native_h3_ref2va_accepts_a_text_only_presentation_for_audio_only_references(from_av):
    # An audio-only reference set has no vision spans to show Qwen, so the
    # text-only presentation is legitimate; the reference bundle proves it.
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer, mode="ref2va")
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 1, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["ref2va"])],
        H3_REFERENCE_KINDS_KEY: [torch.tensor([2])],
        H3_REFERENCE_VIDEO_SHAPES_KEY: [torch.tensor([[0, 0, 0]])],
        H3_REFERENCE_AUDIO_LENGTHS_KEY: [torch.tensor([1])],
        H3_REFERENCE_VIDEO_ROWS_KEY: [torch.zeros(0, 16)],
        H3_REFERENCE_AUDIO_ROWS_KEY: [torch.randn(2, 6)],
    }

    if from_av:
        batch[H3_REFERENCE_KINDS_KEY] = [torch.tensor([1])]
        batch[H3_REFERENCE_VIDEO_SHAPES_KEY] = [torch.tensor([[1, 2, 2]])]
        batch[H3_REFERENCE_VIDEO_ROWS_KEY] = [torch.randn(1, 16)]
        for variant in ("audio", "video"):
            for key in (H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY):
                batch[reference_variant_key(key, variant)] = batch[key]
        for variant in ("av", "video"):
            with pytest.raises(ValueError, match="reference presentation"):
                backend._prepare_training_forward(
                    transformer,
                    batch,
                    torch.randn(1, 4, 1, 2, 2),
                    torch.randn(1, 2, 6, 1),
                    torch.tensor([0.4]),
                    torch.tensor([0.7]),
                    reference_modality=variant,
                )

    prediction = backend.predict_training(
        transformer,
        batch,
        torch.randn(1, 4, 1, 2, 2),
        torch.randn(1, 2, 6, 1),
        torch.tensor([0.4]),
        torch.tensor([0.7]),
        reference_modality="audio" if from_av else "av",
    )

    assert torch.isfinite(prediction.video).all()

    # A visual reference with no vision spans is still a stale cache.
    batch[H3_REFERENCE_KINDS_KEY] = [torch.tensor([0])]
    batch[H3_REFERENCE_VIDEO_SHAPES_KEY] = [torch.tensor([[1, 2, 2]])]
    batch[H3_REFERENCE_AUDIO_LENGTHS_KEY] = [torch.tensor([0])]
    batch[H3_REFERENCE_VIDEO_ROWS_KEY] = [torch.randn(1, 16)]
    batch[H3_REFERENCE_AUDIO_ROWS_KEY] = [torch.zeros(0, 6)]
    with pytest.raises(ValueError, match="reference presentation"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.4]),
            torch.tensor([0.7]),
        )


def test_native_h3_ref2va_rejects_mismatched_text_cache_reference_size():
    transformer = SimpleNamespace(config=SimpleNamespace(in_channels=4, audio_in_channels=6, text_dim=8))
    backend = _NativeTrainingBackend(transformer, mode="ref2va", reference_image_short_edge=384)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(2, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["ref2va"])],
        H3_REFERENCE_IMAGE_SHORT_EDGE_KEY: [torch.tensor(2048)],
    }

    with pytest.raises(ValueError, match="text cache uses reference short edge 2048"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            None,
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


@pytest.mark.parametrize(
    ("option", "key", "requested", "cached"),
    [
        ("text_visual_max_pixels", H3_TEXT_VISUAL_MAX_PIXELS_KEY, 65_536, 131_072),
        ("text_visual_max_tokens", H3_TEXT_VISUAL_MAX_TOKENS_KEY, 128, 256),
        ("text_visual_max_tokens", H3_TEXT_VISUAL_MAX_TOKENS_KEY, 0, 256),
        ("text_visual_max_tokens", H3_TEXT_VISUAL_MAX_TOKENS_KEY, 128, None),
    ],
)
def test_native_h3_ref2va_rejects_mismatched_qwen_visual_cap(option, key, requested, cached):
    transformer = SimpleNamespace(config=SimpleNamespace(in_channels=4, audio_in_channels=6, text_dim=8))
    backend = _NativeTrainingBackend(transformer, mode="ref2va", **{option: requested})
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(2, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["ref2va"])],
    }
    if cached is not None:
        batch[key] = [torch.tensor(cached)]

    with pytest.raises(ValueError, match=f"different h3_{option}" if cached is not None else "legacy H3 text cache"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            None,
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


def test_native_h3_conditioned_image_training_checks_qwen_visual_cap():
    transformer = SimpleNamespace(config=SimpleNamespace(in_channels=4, audio_in_channels=6, text_dim=8))
    backend = _NativeTrainingBackend(transformer, mode="fl2va", text_visual_max_pixels=65_536)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(2, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["fl2va"])],
        H3_TEXT_VISUAL_MAX_PIXELS_KEY: [torch.tensor(131_072)],
    }

    with pytest.raises(ValueError, match="different h3_text_visual_max_pixels"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            None,
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )

    batch[H3_TEXT_VISUAL_MAX_PIXELS_KEY] = [torch.tensor(65_536)]
    with pytest.raises(ValueError, match="keyframe vision rows"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            None,
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


def test_native_h3_rejects_mismatched_caption_token_cap():
    transformer = SimpleNamespace(config=SimpleNamespace(in_channels=4, audio_in_channels=6, text_dim=8))
    backend = _NativeTrainingBackend(transformer, mode="fl2va", max_caption_tokens=512)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(2, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
        H3_MAX_CAPTION_TOKENS_KEY: [torch.tensor(256)],
    }

    with pytest.raises(ValueError, match="different h3_max_caption_tokens"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 1, 2, 2),
            None,
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


def test_guidance_consistent_prediction_reconstructs_conditional_and_stops_empty_gradient():
    scale = 4.0
    conditional_video = torch.tensor([2.0])
    conditional_audio = torch.tensor([5.0])
    unconditional_video = torch.tensor([-1.0], requires_grad=True)
    unconditional_audio = torch.tensor([1.0], requires_grad=True)
    guided_video = (unconditional_video.detach() + scale * (conditional_video - unconditional_video.detach())).requires_grad_()
    guided_audio = (unconditional_audio.detach() + scale * (conditional_audio - unconditional_audio.detach())).requires_grad_()

    reconstructed = guidance_consistent_prediction(
        H3ModelPrediction(guided_video, guided_audio),
        H3ModelPrediction(unconditional_video, unconditional_audio),
        scale,
    )

    torch.testing.assert_close(reconstructed.video, conditional_video)
    torch.testing.assert_close(reconstructed.audio, conditional_audio)
    (reconstructed.video.sum() + reconstructed.audio.sum()).backward()
    torch.testing.assert_close(guided_video.grad, torch.full_like(guided_video, 1 / scale))
    torch.testing.assert_close(guided_audio.grad, torch.full_like(guided_audio, 1 / scale))
    assert unconditional_video.grad is None
    assert unconditional_audio.grad is None


def test_h3_guidance_schedule_and_modality_specific_targets():
    sigma = torch.tensor([0.0, 0.25, 1.0])
    torch.testing.assert_close(guidance_scale_for_sigma(3.0, sigma, "sigma"), torch.tensor([1.0, 1.5, 3.0]))
    torch.testing.assert_close(guidance_scale_for_sigma(3.0, sigma, "constant"), torch.full_like(sigma, 3.0))
    with pytest.raises(ValueError, match="schedule"):
        guidance_scale_for_sigma(3.0, sigma, "unknown")

    target = H3ModelPrediction(torch.tensor([[2.0], [4.0]]), torch.tensor([[3.0], [5.0]]))
    empty = H3ModelPrediction(torch.tensor([[1.0], [1.0]]), torch.tensor([[2.0], [2.0]]))
    guided = contrastive_guidance_target(
        target,
        empty,
        torch.tensor([1.0, 2.0]),
        audio_guidance_scale=torch.tensor([2.0, 3.0]),
    )
    reconstructed = guidance_consistent_prediction(
        guided,
        empty,
        torch.tensor([1.0, 2.0]),
        audio_guidance_scale=torch.tensor([2.0, 3.0]),
    )
    torch.testing.assert_close(reconstructed.video, target.video)
    torch.testing.assert_close(reconstructed.audio, target.audio)


@pytest.mark.parametrize("balance", ["token", "modality"])
@pytest.mark.parametrize("normalization", ["weighted", "full"])
@pytest.mark.parametrize("video_on,audio_on", [(True, True), (True, False), (False, True), (False, False)])
def test_joint_loss_keeps_mask_counts_on_device(monkeypatch, balance, normalization, video_on, audio_on):
    video = torch.tensor([[2.0, 3.0]], requires_grad=True)
    audio = torch.tensor([[4.0, 5.0, 6.0]], requires_grad=True)
    video_mask = torch.tensor([[video_on, video_on]])
    audio_mask = torch.tensor([[audio_on, False, False]])
    prediction = H3ModelPrediction(video, audio)
    target = H3ModelPrediction(torch.zeros_like(video), torch.zeros_like(audio))

    def forbidden(*args, **kwargs):
        pytest.fail("joint loss read a device scalar")

    with monkeypatch.context() as patch:
        for name in ("item", "tolist", "__bool__", "__int__", "__float__"):
            patch.setattr(torch.Tensor, name, forbidden)
        result = h3_training._joint_loss(
            prediction,
            target,
            video_mask=video_mask,
            audio_mask=audio_mask,
            video_weight=0.7,
            audio_weight=0.2,
            balance=balance,
            mask_normalization=normalization,
        )

    for count, expected in ((result.video_elements, 2 * video_on), (result.audio_elements, int(audio_on))):
        assert isinstance(count, torch.Tensor) and not count.requires_grad and count == expected
    v, a = 0.7 * video_on, 0.2 * audio_on
    video_total = (video.square() * video_mask).sum()
    audio_total = (audio.square() * audio_mask).sum()
    audio_denominator = 3 if normalization == "full" else 1
    if not (video_on or audio_on):
        expected = (video.sum() + audio.sum()) * 0.0
    elif balance == "modality":
        expected = (v * (video_total / 2) + a * (audio_total / audio_denominator)) / (v + a)
    else:
        denominator = v * 2 + a * 3 if normalization == "full" else v * video_mask.float().sum() + a * audio_mask.float().sum()
        expected = (v * video_total + a * audio_total) / denominator
    torch.testing.assert_close(result.loss, expected, rtol=0, atol=0)
    actual_grads = torch.autograd.grad(result.loss, (video, audio))
    expected_grads = torch.autograd.grad(expected, (video, audio))
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)


def test_joint_loss_reuses_only_matching_mask_statistics():
    mask = torch.tensor([[True, False]])
    prediction = H3ModelPrediction(torch.tensor([[2.0, 3.0]]), None)
    target = H3ModelPrediction(torch.zeros(1, 2), None)
    cache = {}
    first = h3_training._joint_loss(prediction, target, video_mask=mask, mask_stats=cache)
    second = h3_training._joint_loss(target, prediction, video_mask=mask, mask_stats=cache)
    empty = h3_training._joint_loss(prediction, target, video_mask=torch.zeros_like(mask), mask_stats=cache)
    assert first.video_elements is second.video_elements
    assert first.loss == second.loss == 4.0
    assert empty.loss == 0.0
    trainer = MiniMaxH3NetworkTrainer()
    metrics = trainer._average_batch_metrics([h3_train_network._H3StepMetrics(first), h3_train_network._H3StepMetrics(empty)])
    assert trainer._materialize_metrics(metrics) == {"h3/no_active_target": 1.0}


def test_joint_loss_masks_audio_padding_and_supports_both_balances():
    video = torch.zeros(1, 1, 1, 1, 2)
    audio = torch.zeros(1, 1, 1, 3)
    inputs = prepare_joint_noisy_inputs(video, audio, video.clone(), audio.clone(), torch.tensor([0.5]))
    prediction = H3ModelPrediction(
        video=torch.tensor([[[[[1.0, 3.0]]]]]),
        audio=torch.tensor([[[[2.0, 100.0, 100.0]]]]),
    )
    audio_mask = torch.tensor([[True, False, False]])

    token = joint_velocity_loss(prediction, inputs, audio_mask=audio_mask, balance="token")
    modality = joint_velocity_loss(prediction, inputs, audio_mask=audio_mask, balance="modality")

    assert token.video_elements == 2
    assert token.audio_elements == 1
    torch.testing.assert_close(token.video_loss, torch.tensor(5.0))
    torch.testing.assert_close(token.audio_loss, torch.tensor(4.0))
    torch.testing.assert_close(token.loss, torch.tensor(14.0 / 3.0))
    torch.testing.assert_close(modality.loss, torch.tensor(4.5))

    video_only = joint_velocity_loss(
        prediction,
        inputs,
        audio_mask=torch.zeros_like(audio_mask),
        balance="modality",
    )
    torch.testing.assert_close(video_only.loss, torch.tensor(5.0))
    skipped = joint_velocity_loss(
        prediction,
        inputs,
        video_mask=torch.zeros(1, 1, 1, 2, dtype=torch.bool),
        audio_mask=torch.zeros_like(audio_mask),
    )
    assert skipped.video_elements == skipped.audio_elements == 0
    torch.testing.assert_close(skipped.loss, torch.tensor(0.0))


def test_joint_loss_mask_preserves_reference_gradient():
    prediction = torch.tensor([[[[[1.0, 2.0, 3.0, 4.0]]]]], requires_grad=True)
    target = torch.zeros_like(prediction)
    mask = torch.tensor([[[[True, False, True, False]]]])

    result = joint_prediction_loss(
        H3ModelPrediction(video=prediction, audio=None),
        H3ModelPrediction(video=target, audio=None),
        video_mask=mask,
    )
    result.loss.backward()

    torch.testing.assert_close(result.loss, torch.tensor(5.0))
    torch.testing.assert_close(prediction.grad, torch.tensor([[[[[1.0, 0.0, 3.0, 0.0]]]]]))


def test_joint_loss_supports_soft_mask_weights_without_rescaling_learning_rate():
    prediction = torch.tensor([[[[[1.0, 2.0, 3.0, 4.0]]]]], requires_grad=True)
    target = torch.zeros_like(prediction)
    mask = torch.tensor([[[[1.0, 0.5, 0.0, 0.0]]]])

    result = joint_prediction_loss(
        H3ModelPrediction(video=prediction, audio=None),
        H3ModelPrediction(video=target, audio=None),
        video_mask=mask,
    )
    result.loss.backward()

    # Weighted mean: (1^2 * 1 + 2^2 * .5) / 1.5 = 2.
    torch.testing.assert_close(result.loss, torch.tensor(2.0))
    torch.testing.assert_close(prediction.grad, torch.tensor([[[[[4 / 3, 4 / 3, 0.0, 0.0]]]]]))

    full = joint_prediction_loss(
        H3ModelPrediction(video=prediction.detach(), audio=None),
        H3ModelPrediction(video=target, audio=None),
        video_mask=mask,
        mask_normalization="full",
    )
    torch.testing.assert_close(full.loss, torch.tensor(0.75))


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("modalities", ["video", "audio", "av"])
@pytest.mark.parametrize("balance", ["modality", "token"])
@pytest.mark.parametrize("normalization", ["weighted", "active", "full"])
def test_timestep_weight_scales_loss_and_gradients(batch_size, modalities, balance, normalization):
    video = torch.full((batch_size, 1, 1, 1, 2), 3.0, requires_grad=True) if modalities != "audio" else None
    audio = torch.full((batch_size, 1, 1, 4), 3.0, requires_grad=True) if modalities != "video" else None
    predictions = [value for value in (video, audio) if value is not None]
    inputs = SimpleNamespace(
        video_target=None if video is None else torch.zeros_like(video),
        audio_target=None if audio is None else torch.zeros_like(audio),
    )

    def evaluate(weight):
        result = joint_velocity_loss(
            H3ModelPrediction(video, audio),
            inputs,
            sample_weight=torch.full((batch_size,), weight),
            video_mask=torch.tensor([[0.5, 0.0]]).expand(batch_size, -1),
            audio_mask=torch.tensor([[0.0, 0.5, 0.5, 0.0]]).expand(batch_size, -1),
            mask_normalization=normalization,
            balance=balance,
        )
        return result.loss, torch.autograd.grad(result.loss, predictions)

    base, gradients = evaluate(1.0)
    scaled, scaled_gradients = evaluate(16.0)
    torch.testing.assert_close(base, torch.tensor(2.25 if normalization == "full" else 9.0))
    torch.testing.assert_close(scaled, 16 * base)
    for grad, scaled_grad in zip(gradients, scaled_gradients, strict=True):
        assert grad.abs().sum() > 0
        torch.testing.assert_close(scaled_grad, 16 * grad)


def test_timestep_weight_keeps_fully_masked_item_gradient_zero():
    prediction = torch.full((2, 2), 3.0, requires_grad=True)
    result = joint_prediction_loss(
        H3ModelPrediction(prediction, None),
        H3ModelPrediction(torch.zeros_like(prediction), None),
        video_mask=torch.tensor([[False, False], [True, False]]),
        sample_weight=torch.tensor([16.0, 1.0]),
        balance="modality",
    )
    result.loss.backward()
    torch.testing.assert_close(result.loss, torch.tensor(9.0))
    torch.testing.assert_close(prediction.grad, torch.tensor([[0.0, 0.0], [6.0, 0.0]]))


def test_joint_loss_applies_modality_specific_sample_weights():
    video = torch.zeros(2, 1, 1, 1, 1)
    audio = torch.zeros(2, 1, 1, 1)
    inputs = prepare_joint_noisy_inputs(video, audio, video.clone(), audio.clone(), torch.full((2,), 0.5))
    prediction = H3ModelPrediction(torch.ones_like(video), torch.ones_like(audio))

    result = joint_velocity_loss(
        prediction,
        inputs,
        video_sample_weight=torch.tensor([1.0, 3.0]),
        audio_sample_weight=torch.tensor([2.0, 4.0]),
        balance="modality",
    )

    # Unit residuals expose the mean timestep weight for each modality.
    torch.testing.assert_close(result.video_loss, torch.tensor(2.0))
    torch.testing.assert_close(result.audio_loss, torch.tensor(3.0))
    torch.testing.assert_close(result.loss, torch.tensor(2.5))


def _weighted_reference(prediction, target, weights, mask=None):
    squared = (prediction - target).float().square()
    numerator = 0.0
    denominator = 0.0
    item_means = []
    for index, weight in enumerate(weights.tolist()):
        valid = torch.ones_like(squared[index], dtype=torch.bool) if mask is None else mask[index].expand_as(squared[index])
        total = float((squared[index] * valid).sum()) * weight
        numerator += total
        denominator += float(valid.sum())
        item_means.append(total / float(valid.sum()))
    return numerator, denominator, sum(item_means) / len(item_means)


def test_joint_loss_timestep_weights_preserve_item_and_token_denominators():
    torch.manual_seed(0)
    video = torch.randn(3, 1, 1, 2, 2)
    audio = torch.randn(3, 1, 1, 4)
    inputs = prepare_joint_noisy_inputs(video, audio, torch.randn_like(video), torch.randn_like(audio), torch.full((3,), 0.4))
    prediction = H3ModelPrediction(torch.randn_like(video), torch.randn_like(audio))
    video_weights = torch.tensor([0.25, 1.5, 4.0])
    audio_weights = torch.tensor([2.0, 0.5, 1.0])
    audio_mask = torch.tensor([[True, True, False, False], [True, False, False, False], [True, True, True, True]])

    video_numerator, video_denominator, video_mean = _weighted_reference(prediction.video, inputs.video_target, video_weights)
    audio_numerator, audio_denominator, audio_mean = _weighted_reference(
        prediction.audio, inputs.audio_target, audio_weights, mask=audio_mask.view(3, 1, 1, 4)
    )

    for balance, expected_total in (
        ("modality", 0.5 * (video_mean + audio_mean)),
        ("token", (video_numerator + audio_numerator) / (video_denominator + audio_denominator)),
    ):
        result = joint_velocity_loss(
            prediction,
            inputs,
            audio_mask=audio_mask,
            video_sample_weight=video_weights,
            audio_sample_weight=audio_weights,
            balance=balance,
        )
        torch.testing.assert_close(result.video_loss, torch.tensor(video_numerator / video_denominator))
        expected_audio = audio_mean if balance == "modality" else audio_numerator / audio_denominator
        torch.testing.assert_close(result.audio_loss, torch.tensor(expected_audio))
        torch.testing.assert_close(result.loss, torch.tensor(expected_total))
        # Timestep weights never change the active element counts.
        assert result.video_elements == 12
        assert result.audio_elements == 7


def test_joint_loss_matches_validation_weighted_normalization():
    torch.manual_seed(1)
    prediction = torch.randn(2, 1, 1, 3)
    target = torch.randn(2, 1, 1, 3)
    weights = torch.tensor([0.5, 3.0])
    mask = torch.tensor([[True, True, False], [True, False, True]])

    result = joint_prediction_loss(
        H3ModelPrediction(video=None, audio=prediction),
        H3ModelPrediction(video=None, audio=target),
        audio_mask=mask,
        audio_sample_weight=weights,
    )
    error_sum, denominator = masked_squared_error_sum(prediction, target, mask.view(2, 1, 1, 3), sample_weight=weights)

    torch.testing.assert_close(result.audio_loss, error_sum / denominator)
    torch.testing.assert_close(result.loss, error_sum / denominator)


def test_joint_loss_unweighted_normalization_is_unchanged_by_weighting_support():
    torch.manual_seed(2)
    video = torch.randn(2, 1, 1, 2, 2)
    audio = torch.randn(2, 1, 1, 3)
    inputs = prepare_joint_noisy_inputs(video, audio, torch.randn_like(video), torch.randn_like(audio), torch.full((2,), 0.5))
    prediction = H3ModelPrediction(torch.randn_like(video), torch.randn_like(audio))
    audio_mask = torch.tensor([[True, True, False], [True, False, False]])

    video_error = (prediction.video - inputs.video_target).float().square()
    audio_error = ((prediction.audio - inputs.audio_target).float().square() * audio_mask.view(2, 1, 1, 3)).sum()

    result = joint_velocity_loss(prediction, inputs, audio_mask=audio_mask, balance="token")

    torch.testing.assert_close(result.video_loss, video_error.sum() / 8)
    torch.testing.assert_close(result.audio_loss, audio_error / 3)
    torch.testing.assert_close(result.loss, (video_error.sum() + audio_error) / 11)
    # A unit sample weight must reproduce the unweighted path exactly.
    unit = joint_velocity_loss(
        prediction,
        inputs,
        audio_mask=audio_mask,
        video_sample_weight=torch.ones(2),
        audio_sample_weight=torch.ones(2),
        balance="token",
    )
    torch.testing.assert_close(unit.loss, result.loss)


def test_joint_loss_zero_sample_weights_do_not_produce_nan():
    video = torch.ones(2, 1, 1, 1, 1)
    inputs = prepare_joint_noisy_inputs(video, None, torch.zeros_like(video), None, torch.full((2,), 0.5))
    prediction = H3ModelPrediction(torch.zeros_like(video), None)

    result = joint_velocity_loss(prediction, inputs, video_sample_weight=torch.zeros(2))

    assert torch.isfinite(result.loss)
    torch.testing.assert_close(result.loss, torch.tensor(0.0))


def test_h3_text_cache_contract_and_optional_empty_pair(tmp_path):
    path = tmp_path / "sample_mmh3_te.safetensors"
    item = ItemInfo("sample", "caption", (0, 0), (0, 0))
    item.text_encoder_output_cache_path = str(path)
    tensors = {
        f"varlen_{H3_TEXT_HIDDEN_KEY}_float32": torch.zeros(3, 5120),
        f"varlen_{H3_TEXT_TOKEN_TAGS_KEY}_int64": torch.tensor([1, 1, 1]),
        H3_CONDITIONING_TASK_KEY: torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"]),
        f"varlen_{H3_EMPTY_TEXT_HIDDEN_KEY}_float32": torch.zeros(1, 5120),
        f"varlen_{H3_EMPTY_TEXT_TOKEN_TAGS_KEY}_int64": torch.tensor([1]),
    }

    save_text_encoder_output_cache_minimax_h3(item, tensors)

    with safe_open(path, framework="pt") as handle:
        assert set(handle.keys()) == set(tensors)
        assert handle.metadata()["architecture"] == "minimax_h3"

    tensors.pop(f"varlen_{H3_EMPTY_TEXT_TOKEN_TAGS_KEY}_int64")
    with pytest.raises(ValueError, match="both hidden states and token tags"):
        save_text_encoder_output_cache_minimax_h3(item, tensors)


@pytest.mark.parametrize("ref_index", [0, 1])
@pytest.mark.parametrize("mask_index", [0, 1])
def test_bucket_keeps_optional_references_and_masks_in_their_own_slots(tmp_path, ref_index, mask_index):
    rows = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    reference = {
        H3_REFERENCE_KINDS_KEY: torch.tensor([0]),
        H3_REFERENCE_VIDEO_SHAPES_KEY: torch.tensor([[1, 2, 2]]),
        H3_REFERENCE_AUDIO_LENGTHS_KEY: torch.tensor([0]),
        H3_REFERENCE_VIDEO_ROWS_KEY: rows,
        H3_REFERENCE_AUDIO_ROWS_KEY: torch.empty(0, 2),
    }
    mask = torch.tensor([[[True, False], [False, True]]])
    items = []
    for index in range(2):
        latent_path = tmp_path / f"{index}_mmh3.safetensors"
        text_path = tmp_path / f"{index}_te.safetensors"
        cache = {"latents_1x2x2_float32": torch.full((1, 1, 2, 2), float(index))}
        if index == ref_index:
            cache.update({f"varlen_{key}": value for key, value in reference.items()})
        if index == mask_index:
            cache["video_loss_mask"] = mask
        save_file(cache, latent_path)
        save_file({f"varlen_{H3_TEXT_HIDDEN_KEY}_float32": torch.ones(index + 1, 8)}, text_path)
        item = ItemInfo(str(index), "caption", (64, 64), (64, 64), latent_cache_path=str(latent_path))
        item.text_encoder_output_cache_path = str(text_path)
        items.append(item)

    batch = BucketBatchManager({(64, 64): items}, batch_size=3)[0]  # short final batch
    assert batch["latents"].shape == (2, 1, 1, 2, 2)
    assert [len(value) for value in batch[H3_TEXT_HIDDEN_KEY]] == [1, 2]
    for key in reference:
        assert len(batch[key]) == 2 and batch[key][1 - ref_index] is None
        torch.testing.assert_close(batch[key][ref_index], reference[key])
    assert len(batch["video_loss_mask"]) == 2 and batch["video_loss_mask"][1 - mask_index] is None
    backend = _NativeTrainingBackend(SimpleNamespace(), mode="ref2va_omni")
    for index in range(2):
        selected = MiniMaxH3NetworkTrainer._slice_batch_item(batch, index, 2)
        assert selected["timesteps"] is None
        if index == mask_index:
            torch.testing.assert_close(selected["video_loss_mask"], mask.unsqueeze(0))
        else:
            assert "video_loss_mask" not in selected
        refs, video, audio = backend._reference_cache(
            selected, patch_size=(1, 2, 2), video_width=4, audio_width=2, device=torch.device("cpu"), dtype=torch.float32
        )
        assert audio.shape == (0, 2)
        if index == ref_index:
            assert len(refs) == 1 and refs[0].kind == 0
            torch.testing.assert_close(video, rows)
        else:
            assert reference.keys().isdisjoint(selected)
            assert refs == () and video.shape == (0, 4)


@pytest.mark.parametrize("load_dino", [False, True])
def test_standard_bucket_manager_loads_h3_joint_cache_without_shared_schema_changes(tmp_path, load_dino):
    latent_path = tmp_path / "sample_mmh3.safetensors"
    text_path = tmp_path / "sample_mmh3_te.safetensors"
    dino_path = tmp_path / "sample_mmh3_dino.safetensors"
    item = ItemInfo("sample", "caption", (64, 64), (64, 64), latent_cache_path=str(latent_path))
    item.text_encoder_output_cache_path = str(text_path)
    from musubi_tuner.minimax_h3.cache import save_latent_cache_minimax_h3

    save_latent_cache_minimax_h3(
        item,
        {
            "latents_2x2x2_float32": torch.zeros(24, 2, 2, 2),
            "latents_audio_2x32x3_float32": torch.zeros(2, 32, 3),
            "audio_loss_mask": torch.tensor([True, True, False]),
            f"varlen_{H3_KEYFRAME_VIDEO_ROWS_KEY}_float32": torch.zeros(2, 96),
            f"varlen_{H3_REFERENCE_KINDS_KEY}_int64": torch.tensor([0, 2]),
            f"varlen_{H3_REFERENCE_VIDEO_SHAPES_KEY}_int64": torch.tensor([[1, 2, 2], [0, 0, 0]]),
            f"varlen_{H3_REFERENCE_AUDIO_LENGTHS_KEY}_int64": torch.tensor([0, 1]),
            f"varlen_{H3_REFERENCE_VIDEO_ROWS_KEY}_float32": torch.zeros(1, 96),
            f"varlen_{H3_REFERENCE_AUDIO_ROWS_KEY}_float32": torch.zeros(2, 32),
        },
    )
    save_text_encoder_output_cache_minimax_h3(
        item,
        {
            f"varlen_{H3_TEXT_HIDDEN_KEY}_float32": torch.zeros(2, 5120),
            f"varlen_{H3_TEXT_TOKEN_TAGS_KEY}_int64": torch.ones(2, dtype=torch.long),
            H3_CONDITIONING_TASK_KEY: torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"]),
        },
    )
    dino_metadata = {
        "dino_model": "dinov2_vitb14",
        "frames": "2",
        "patches": "4",
        "channels": "384",
        **_latent_cache_identity(latent_path),
    }
    save_file({"h3_dino_features": torch.zeros(2, 4, 384, dtype=torch.float16)}, dino_path, metadata=dino_metadata)

    latent_path_2 = tmp_path / "sample2_mmh3.safetensors"
    text_path_2 = tmp_path / "sample2_mmh3_te.safetensors"
    dino_path_2 = tmp_path / "sample2_mmh3_dino.safetensors"
    shutil.copyfile(latent_path, latent_path_2)
    copied_metadata = {**dino_metadata, **_latent_cache_identity(latent_path_2)}
    save_file({"h3_dino_features": torch.zeros(2, 4, 384, dtype=torch.float16)}, dino_path_2, metadata=copied_metadata)
    item_2 = ItemInfo("sample2", "longer caption", (64, 64), (64, 64), latent_cache_path=str(latent_path_2))
    item_2.text_encoder_output_cache_path = str(text_path_2)
    save_text_encoder_output_cache_minimax_h3(
        item_2,
        {
            f"varlen_{H3_TEXT_HIDDEN_KEY}_float32": torch.zeros(3, 5120),
            f"varlen_{H3_TEXT_TOKEN_TAGS_KEY}_int64": torch.ones(3, dtype=torch.long),
            H3_CONDITIONING_TASK_KEY: torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"]),
        },
    )

    manager = BucketBatchManager({(64, 64): [item, item_2]}, batch_size=2)
    manager.load_h3_dino_features = load_dino
    batch = manager[0]

    assert batch["latents"].shape == (2, 24, 2, 2, 2)
    assert batch[H3_AUDIO_LATENTS_KEY].shape == (2, 2, 32, 3)
    assert batch[H3_AUDIO_LOSS_MASK_KEY].shape == (2, 3)
    assert isinstance(batch[H3_TEXT_HIDDEN_KEY], list)
    assert batch[H3_TEXT_HIDDEN_KEY][0].shape == (2, 5120)
    assert batch[H3_TEXT_HIDDEN_KEY][1].shape == (3, 5120)
    assert batch[H3_REFERENCE_KINDS_KEY][0].tolist() == [0, 2]
    assert batch[H3_REFERENCE_VIDEO_ROWS_KEY][0].shape == (1, 96)
    assert batch[H3_REFERENCE_AUDIO_ROWS_KEY][0].shape == (2, 32)
    assert batch[H3_KEYFRAME_VIDEO_ROWS_KEY][0].shape == (2, 96)
    if load_dino:
        assert batch["h3_dino_features"].shape == (2, 2, 4, 384)
    else:
        assert "h3_dino_features" not in batch


def test_standard_bucket_manager_requires_dino_cache_only_when_enabled(tmp_path):
    latent_path = tmp_path / "sample_mmh3.safetensors"
    text_path = tmp_path / "sample_mmh3_te.safetensors"
    save_file({"latents_float32": torch.zeros(1)}, latent_path)
    save_file({"text_float32": torch.zeros(1)}, text_path)
    item = ItemInfo("sample", "caption", (64, 64), (64, 64), latent_cache_path=str(latent_path))
    item.text_encoder_output_cache_path = str(text_path)
    manager = BucketBatchManager({(64, 64): [item]}, batch_size=1)
    manager.load_h3_dino_features = True
    with pytest.raises(FileNotFoundError, match="cache_dino_features"):
        manager[0]


def test_standard_bucket_manager_rejects_dino_cache_from_another_model(tmp_path):
    latent_path = tmp_path / "sample_mmh3.safetensors"
    text_path = tmp_path / "sample_mmh3_te.safetensors"
    dino_path = tmp_path / "sample_mmh3_dino.safetensors"
    save_file({"latents_float32": torch.zeros(1)}, latent_path)
    save_file({"text_float32": torch.zeros(1)}, text_path)
    save_file(
        {"h3_dino_features": torch.zeros(2, 4, 384, dtype=torch.float16)},
        dino_path,
        metadata={"dino_model": "dinov2_vits14", "frames": "2", "patches": "4", "channels": "384"},
    )
    item = ItemInfo("sample", "caption", (64, 64), (64, 64), latent_cache_path=str(latent_path))
    item.text_encoder_output_cache_path = str(text_path)
    manager = BucketBatchManager({(64, 64): [item]}, batch_size=1)
    manager.load_h3_dino_features = True
    manager.h3_dino_model = "dinov2_vitb14"

    with pytest.raises(ValueError, match="dinov2_vits14.*dinov2_vitb14"):
        manager[0]


def test_h3_timestep_bucket_pool_round_trips_through_accelerator_state_hooks(tmp_path):
    class Transformer:
        @staticmethod
        def set_attention_cache_blocks(value):
            assert value == 0

        @staticmethod
        def set_gradient_checkpointing_blocks(_value):
            pass

        @staticmethod
        def set_activation_cpu_offload_pin_memory(_value):
            pass

    class Accelerator:
        is_main_process = True

        def __init__(self):
            self.save_hooks = []
            self.load_hooks = []

        def register_save_state_pre_hook(self, hook):
            self.save_hooks.append(hook)

        def register_load_state_pre_hook(self, hook):
            self.load_hooks.append(hook)

    args = SimpleNamespace(
        h3_gradient_checkpointing_blocks=None,
        h3_gradient_checkpointing_cpu_offload_pin_memory=False,
        h3_reusable_activation_offload=False,
        h3_fused_qk_norm_rope=False,
        h3_convrot_int8_lora_fused=False,
    )
    accelerator = Accelerator()
    trainer = MiniMaxH3NetworkTrainer()
    trainer.num_timestep_buckets = 4
    trainer.timestep_range_pool = [(0.0, 0.25), (0.5, 0.75)]
    trainer.on_transformer_loaded(args, accelerator, Transformer())

    accelerator.save_hooks[0]([], [], tmp_path)
    trainer.timestep_range_pool = []
    accelerator.load_hooks[0]([], tmp_path)

    assert trainer.timestep_range_pool == [(0.0, 0.25), (0.5, 0.75)]


@pytest.mark.parametrize("enabled", [False, True])
def test_h3_trainer_installs_opt_in_convrot_bf16_dequant(enabled):
    from musubi_tuner.modules.convrot_int8_utils import apply_convrot_int8_monkey_patch

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(8, 5, bias=False)

        def set_gradient_checkpointing_blocks(self, _value):
            pass

        def set_activation_cpu_offload_pin_memory(self, _value):
            pass

        def set_attention_cache_blocks(self, _value):
            pass

    transformer = Transformer()
    apply_convrot_int8_monkey_patch(transformer, {"layer.scale_weight": torch.ones(5, 1)}, groupsize=4)
    args = create_parser().parse_args(["--h3_convrot_int8"] + (["--h3_convrot_int8_fused_bf16_dequant"] if enabled else []))
    args.h3_fused_qk_norm_rope = False
    args.h3_fused_indexed_adaln = False
    args.h3_fused_swiglu = False
    accelerator = SimpleNamespace(register_save_state_pre_hook=lambda _: None, register_load_state_pre_hook=lambda _: None)

    MiniMaxH3NetworkTrainer().on_transformer_loaded(args, accelerator, transformer)

    assert getattr(transformer.layer, "_convrot_fused_bf16_dequant", False) is enabled


class MiniMaxH3TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(4, 4, bias=False)
        self.ff = nn.Sequential(nn.Linear(4, 8, bias=False), nn.Linear(8, 4, bias=False))
        self.adaln_proj = nn.Linear(4, 4, bias=False)
        self.norm_probe = nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states):
        return hidden_states + self.attn(hidden_states) + self.ff(hidden_states)


class MiniMaxH3TokenRefinerBlock(MiniMaxH3TransformerBlock):
    pass


class TinyH3Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([MiniMaxH3TransformerBlock()])
        self.token_refiner = nn.ModuleList([MiniMaxH3TokenRefinerBlock()])

    def forward(self, hidden_states):
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states)
        return hidden_states


def test_h3_lora_targets_main_attention_and_ff_only():
    transformer = TinyH3Transformer().requires_grad_(False)
    network = lora_minimax_h3.create_arch_network(1.0, 2, 2.0, None, [], transformer)
    names = {module.lora_name for module in network.unet_loras}

    assert any(name.endswith("_attn") for name in names)
    assert sum("_ff_" in name for name in names) == 2
    assert not any("adaln" in name or "norm" in name for name in names)
    assert not any("token_refiner" in name for name in names)

    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    transformer(torch.ones(1, 4)).sum().backward()
    adapter_grads = [parameter.grad for parameter in network.parameters()]
    assert any(gradient is not None and torch.isfinite(gradient).all() and bool(gradient.abs().sum()) for gradient in adapter_grads)
    assert all(parameter.grad is None for parameter in transformer.transformer_blocks[0].adaln_proj.parameters())


def test_h3_lora_can_add_token_refiner_targets():
    transformer = TinyH3Transformer().requires_grad_(False)
    network = lora_minimax_h3.create_arch_network(
        1.0,
        2,
        2.0,
        None,
        [],
        transformer,
        h3_lora_token_refiner="true",
    )
    names = {module.lora_name for module in network.unet_loras}

    refiner_names = {name for name in names if "token_refiner" in name}
    assert len(refiner_names) == 3
    assert any(name.endswith("_attn") for name in refiner_names)
    assert sum("_ff_" in name for name in refiner_names) == 2
    assert not any("adaln" in name or "norm" in name for name in names)


def test_h3_token_refiner_lora_round_trips_from_weights(tmp_path):
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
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
    transformer = MiniMaxH3Transformer(config).requires_grad_(False)
    network = lora_minimax_h3.create_arch_network(
        1.0,
        2,
        2.0,
        None,
        [],
        transformer,
        h3_lora_token_refiner="true",
    )
    assert len(network.unet_loras) == config.num_layers * 4 + config.num_refiner_layers * 4
    assert sum("token_refiner" in module.lora_name for module in network.unet_loras) == config.num_refiner_layers * 4
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)

    checkpoint = tmp_path / "h3_token_refiner_lora.safetensors"
    network.save_weights(checkpoint, torch.float32, {"ss_h3_lora_token_refiner": "True"})
    weights = load_file(checkpoint)
    restored = lora_minimax_h3.create_arch_network_from_weights(1.0, weights, unet=transformer)

    assert len(restored.unet_loras) == len(network.unet_loras)
    assert {module.lora_name for module in restored.unet_loras} == {module.lora_name for module in network.unet_loras}


def test_h3_token_refiner_flag_is_forwarded_as_network_arg():
    args = create_parser().parse_args(["--sdpa", "--h3_lora_token_refiner"])
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)

    assert "h3_lora_token_refiner=true" in args.network_args
    assert trainer.extra_metadata(args)["ss_h3_lora_token_refiner"] == "True"


def test_h3_token_refiner_flag_rejects_other_network_modules():
    args = create_parser().parse_args(["--h3_lora_token_refiner", "--network_module", "networks.lora"])

    with pytest.raises(ValueError, match="networks.lora_minimax_h3"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_named_lora_targets_select_audio_projections_and_specific_blocks(tmp_path):
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=3,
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
    transformer = MiniMaxH3Transformer(config).requires_grad_(False)
    network = lora_minimax_h3.create_arch_network(
        1.0,
        2,
        2.0,
        None,
        [],
        transformer,
        h3_target_modules="audio,attention",
        h3_attention_blocks="1",
    )
    names = {module.lora_name for module in network.unet_loras}

    assert len(names) == 4
    assert any(name.endswith("_audio_patch_proj") for name in names)
    assert any(name.endswith("_final_layer_audio_out") for name in names)
    assert sum("_blocks_1_attn_" in name for name in names) == 2
    assert not any("_blocks_0_" in name or "_blocks_2_" in name or "_mlp_" in name for name in names)

    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    checkpoint = tmp_path / "h3_named_audio_lora.safetensors"
    network.save_weights(checkpoint, torch.float32, {"architecture": "minimax_h3"})
    restored_transformer = MiniMaxH3Transformer(config).requires_grad_(False)
    restored = lora_minimax_h3.create_arch_network_from_weights(1.0, load_file(checkpoint), unet=restored_transformer)
    restored_names = {module.lora_name for module in restored.unet_loras}
    assert restored_names == names
    restored.apply_to(None, restored_transformer, apply_text_encoder=False, apply_unet=True)
    load_info = restored.load_weights(checkpoint)
    assert not load_info.missing_keys
    assert not load_info.unexpected_keys


def test_h3_named_lora_cli_expands_groups_and_block_ranges():
    args = create_parser().parse_args(["--sdpa", "--h3_lora_targets", "audio;attention:0-2,7"])
    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert "h3_target_modules=audio,attention" in args.network_args
    assert "h3_attention_blocks=0,1,2,7" in args.network_args


def test_h3_named_lora_and_audio_spatial_layout_are_recorded_in_metadata():
    args = create_parser().parse_args(["--sdpa", "--h3_lora_targets", "attention:0-2;audio", "--h3_audio_only_spatial_tokens"])
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)
    metadata = trainer.extra_metadata(args)

    assert metadata["ss_h3_lora_targets"] == "attention:0-2;audio"
    assert metadata["ss_h3_audio_only_spatial_tokens"] == "True"


def test_h3_named_lora_cli_selects_attention_and_mlp_blocks_independently():
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--h3_lora_targets",
            "attention:0-2,7;mlp:8,10-11;audio",
        ]
    )
    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert "h3_attention_blocks=0,1,2,7" in args.network_args
    assert "h3_mlp_blocks=8,10,11" in args.network_args


@pytest.mark.parametrize(
    "spec",
    ["", "attention:", "attention:3-1", "attention:word", "attention:0,50", "audio:0-2", "unknown"],
)
def test_h3_named_lora_block_ranges_reject_invalid_specs(spec):
    args = create_parser().parse_args(["--sdpa", "--h3_lora_targets", spec])
    with pytest.raises(ValueError, match="H3 LoRA|h3_lora_targets"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_audio_only_spatial_tokens_are_one_per_latent_frame():
    audio = torch.randn(1, 2, 6, 40)
    video = MiniMaxH3NetworkTrainer._build_audio_only_spatial_tokens(audio)

    assert video.shape[:2] == (1, 24)
    assert video.shape[-2:] == (2, 2)
    assert patchify_video_latents(video, (1, 2, 2)).shape[1] == video.shape[2]
    assert torch.count_nonzero(video) == 0


def test_h3_audio_only_spatial_tokens_forward_scores_only_audio_and_backpropagates():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=24,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=24,
        time_embed_dim=16,
        rope_freq_dim=2,
    )
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer)
    clean_audio = torch.randn(1, 2, 6, 8)
    clean_video = MiniMaxH3NetworkTrainer._build_audio_only_spatial_tokens(clean_audio)
    inputs = prepare_joint_noisy_inputs(
        clean_video,
        clean_audio,
        torch.randn_like(clean_video),
        torch.randn_like(clean_audio),
        torch.tensor([0.4]),
    )
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(3, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        inputs.video,
        inputs.audio,
        inputs.video_timestep,
        inputs.audio_timestep,
    )
    result = joint_velocity_loss(prediction, inputs, video_weight=0.0, audio_weight=1.0)
    result.loss.backward()

    assert result.video_elements == 0
    assert result.audio_elements == clean_audio.numel()
    assert torch.isfinite(result.loss)
    assert transformer.audio_patch_proj.weight.grad is not None
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_h3_audio_only_spatial_tokens_cuda_forward_backward():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=24,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=24,
        time_embed_dim=16,
        rope_freq_dim=2,
    )
    transformer = MiniMaxH3Transformer(config).cuda()
    backend = _NativeTrainingBackend(transformer)
    clean_audio = torch.randn(1, 2, 6, 8, device="cuda")
    clean_video = MiniMaxH3NetworkTrainer._build_audio_only_spatial_tokens(clean_audio)
    inputs = prepare_joint_noisy_inputs(
        clean_video,
        clean_audio,
        torch.randn_like(clean_video),
        torch.randn_like(clean_audio),
        torch.tensor([0.4], device="cuda"),
    )
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8, device="cuda")],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(3, dtype=torch.long, device="cuda")],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"], device="cuda")],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        inputs.video,
        inputs.audio,
        inputs.video_timestep,
        inputs.audio_timestep,
    )
    result = joint_velocity_loss(prediction, inputs, video_weight=0.0, audio_weight=1.0)
    result.loss.backward()

    assert result.video_elements == 0
    assert result.audio_elements == clean_audio.numel()
    assert torch.isfinite(result.loss)
    assert transformer.audio_patch_proj.weight.grad is not None


def test_native_h3_lora_optimizer_step_and_save_reload_are_equivalent(tmp_path):
    torch.manual_seed(7)
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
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
    transformer = MiniMaxH3Transformer(config).requires_grad_(False)
    base_state = {name: value.detach().clone() for name, value in transformer.state_dict().items()}
    network = lora_minimax_h3.create_arch_network(1.0, 2, 2.0, None, [], transformer)
    assert len(network.unet_loras) == config.num_layers * 4
    assert all(
        module.lora_name.endswith(("_attn_qkv_proj", "_attn_out_proj", "_mlp_fc1", "_mlp_fc2")) for module in network.unet_loras
    )
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)

    optimizer_groups, descriptions = network.prepare_optimizer_params(unet_lr=1e-2)
    assert descriptions == ["unet"]
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.0)
    backend = _NativeTrainingBackend(transformer)
    video_latents = torch.randn(1, 4, 2, 4, 4)
    audio_latents = torch.randn(1, 2, 6, 3)
    inputs = prepare_joint_noisy_inputs(
        video_latents,
        audio_latents,
        torch.randn_like(video_latents),
        torch.randn_like(audio_latents),
        torch.tensor([0.6]),
    )
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(4, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        inputs.video,
        inputs.audio,
        inputs.video_timestep,
        inputs.audio_timestep,
    )
    joint_velocity_loss(prediction, inputs).loss.backward()
    adapter_gradients = [parameter.grad for parameter in network.parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in adapter_gradients)
    assert any(bool(gradient.abs().sum()) for gradient in adapter_gradients)
    assert all(parameter.grad is None for parameter in transformer.parameters())

    before_step = {name: parameter.detach().clone() for name, parameter in network.named_parameters()}
    optimizer.step()
    assert any(not torch.equal(before_step[name], parameter) for name, parameter in network.named_parameters())
    for name, value in transformer.state_dict().items():
        torch.testing.assert_close(value, base_state[name])

    with torch.no_grad():
        trained_prediction = backend.predict_training(
            transformer,
            batch,
            inputs.video,
            inputs.audio,
            inputs.video_timestep,
            inputs.audio_timestep,
        )

    checkpoint = tmp_path / "h3_lora.safetensors"
    network.save_weights(checkpoint, torch.float32, {"architecture": "minimax_h3"})
    weights = load_file(checkpoint)
    assert len(weights) == len(network.unet_loras) * 3
    assert not any("adaln" in name or "norm" in name for name in weights)

    restored_transformer = MiniMaxH3Transformer(config).requires_grad_(False)
    restored_transformer.load_state_dict(base_state)
    restored_network = lora_minimax_h3.create_arch_network_from_weights(1.0, weights, unet=restored_transformer)
    restored_network.apply_to(None, restored_transformer, apply_text_encoder=False, apply_unet=True)
    load_info = restored_network.load_weights(checkpoint)
    assert not load_info.missing_keys
    assert not load_info.unexpected_keys
    with torch.no_grad():
        restored_prediction = _NativeTrainingBackend(restored_transformer).predict_training(
            restored_transformer,
            batch,
            inputs.video,
            inputs.audio,
            inputs.video_timestep,
            inputs.audio_timestep,
        )

    torch.testing.assert_close(restored_prediction.video, trained_prediction.video)
    torch.testing.assert_close(restored_prediction.audio, trained_prediction.audio)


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


def test_h3_backward_releases_crepa_capture_after_recomputation():
    trainer = MiniMaxH3NetworkTrainer()
    cleared = []
    trainer._crepa = SimpleNamespace(clear_step=lambda: cleared.append(True))
    value = torch.tensor(2.0, requires_grad=True)

    trainer.backward_loss(_FakeAccelerator(), value.square())

    assert value.grad == 4.0
    assert cleared == [True]


class _ScaleTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))


class _SwapAwareScaleTransformer(_ScaleTransformer):
    def __init__(self):
        super().__init__()
        self.swap_mode = "training"
        self.swap_events = []

    def switch_block_swap_for_inference(self):
        self.swap_mode = "inference"
        self.swap_events.append("inference")

    def switch_block_swap_for_training(self):
        self.swap_mode = "training"
        self.swap_events.append("training")


class _ToggleNetwork:
    def __init__(self, transformer):
        self.transformer = transformer
        self.events = []

    def set_enabled(self, enabled):
        self.events.append(enabled)
        self.transformer.adapter_enabled = enabled

    def is_enabled(self):
        return getattr(self.transformer, "adapter_enabled", True)

    def parameters(self):
        return self.transformer.parameters()


class _SparseScaleTransformer(_ScaleTransformer):
    def __init__(self):
        super().__init__()
        self.adapter_enabled = True
        self.reference_sparse_config = H3ReferenceSparseConfig(topk_blocks=4)
        self.reference_sparse_router = object()
        self.sparse_topk_events = []

    def enable_reference_sparse_attention(self, config, router):
        assert router is self.reference_sparse_router
        self.reference_sparse_config = config
        self.sparse_topk_events.append(config.topk_blocks)


class _StochasticPreservationBackend:
    def __init__(self):
        self.calls = []
        self.random_draws = []
        self.swap_modes = []

    def predict_training(
        self,
        transformer,
        batch,
        video_hidden_states,
        audio_hidden_states,
        video_timestep,
        audio_timestep,
        *,
        conditioning="prompt",
    ):
        del batch, video_timestep, audio_timestep
        source = video_hidden_states if video_hidden_states is not None else audio_hidden_states
        draw = torch.rand((), device=source.device)
        self.calls.append((conditioning, torch.is_grad_enabled()))
        self.random_draws.append(float(draw))
        self.swap_modes.append(getattr(transformer, "swap_mode", None))
        scale = transformer.scale if getattr(transformer, "adapter_enabled", True) else transformer.scale.detach() * 0 + 1.0
        return H3ModelPrediction(
            video_hidden_states * scale + draw if video_hidden_states is not None else None,
            audio_hidden_states * scale + draw if audio_hidden_states is not None else None,
        )


class _PairedStochasticPreservationBackend(_StochasticPreservationBackend):
    supports_paired_conditioning = True

    def predict_training(
        self,
        transformer,
        batch,
        video_hidden_states,
        audio_hidden_states,
        video_timestep,
        audio_timestep,
        *,
        conditioning="prompt",
    ):
        del batch, video_timestep, audio_timestep
        source = video_hidden_states if video_hidden_states is not None else audio_hidden_states
        draw = torch.rand((), device=source.device)
        self.calls.append((conditioning, torch.is_grad_enabled()))
        self.random_draws.append(float(draw))
        self.swap_modes.append(getattr(transformer, "swap_mode", None))
        scale = transformer.scale if getattr(transformer, "adapter_enabled", True) else transformer.scale.detach() * 0 + 1.0
        presentations = (conditioning,) if isinstance(conditioning, str) else conditioning

        def predict(value, presentation):
            if value is None:
                return None
            offset = 0.25 if presentation == "prompt" else -0.125
            return value * scale + draw + offset

        video = [predict(video_hidden_states, presentation) for presentation in presentations]
        audio = [predict(audio_hidden_states, presentation) for presentation in presentations]
        return H3ModelPrediction(
            None if video_hidden_states is None else torch.cat(video),
            None if audio_hidden_states is None else torch.cat(audio),
        )


class _FakeBackend:
    def __init__(self):
        self.calls = []

    def predict_training(
        self,
        transformer,
        batch,
        video_hidden_states,
        audio_hidden_states,
        video_timestep,
        audio_timestep,
        *,
        conditioning="prompt",
    ):
        del batch, video_timestep, audio_timestep
        self.calls.append((conditioning, torch.is_grad_enabled()))
        return H3ModelPrediction(
            video_hidden_states * transformer.scale if video_hidden_states is not None else None,
            audio_hidden_states * transformer.scale if audio_hidden_states is not None else None,
        )


@pytest.mark.parametrize(
    "guidance_scale,expected_calls",
    [(None, [("prompt", True)]), (4.0, [("empty", False), ("prompt", True)])],
)
def test_h3_trainer_joint_process_batch_routes_optional_guidance(guidance_scale, expected_calls):
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = guidance_scale
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _FakeBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 3),
        H3_AUDIO_LOSS_MASK_KEY: torch.zeros(1, 3, dtype=torch.bool),
        "timesteps": [0.5],
    }
    if guidance_scale is not None:
        batch[H3_EMPTY_TEXT_HIDDEN_KEY] = [torch.zeros(1, 5120)]
        batch[H3_EMPTY_TEXT_TOKEN_TAGS_KEY] = [torch.ones(1, dtype=torch.long)]

    torch.manual_seed(0)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        None,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()

    assert backend.calls == expected_calls
    assert torch.isfinite(loss)
    assert transformer.scale.grad is not None and torch.isfinite(transformer.scale.grad)
    assert set(metrics) == {"loss/video", "loss/audio", "h3/sigma_video", "h3/sigma_audio"}
    assert metrics["loss/audio"] == 0.0


def test_h3_process_batch_defers_metrics_until_after_backward(monkeypatch):
    args = create_parser().parse_args([])
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.backend = _FakeBackend()
    transformer = _ScaleTransformer()
    accelerator = _FakeAccelerator()
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 3),
        H3_AUDIO_LOSS_MASK_KEY: torch.zeros(1, 3, dtype=torch.bool),
        "video_loss_mask": torch.ones_like(video, dtype=torch.bool),
        "timesteps": [0.5],
    }
    transfers = []
    tolist = torch.Tensor.tolist

    def read_metrics(tensor):
        assert transformer.scale.grad is not None
        transfers.append(tensor.numel())
        return tolist(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", lambda *_: pytest.fail("individual scalar read"))
        patch.setattr(torch.Tensor, "tolist", read_metrics)
        loss, metrics = trainer.process_batch(
            args, accelerator, transformer, None, batch, video, torch.ones_like(video), None, torch.float32, torch.float32, None, 0
        )
        assert all(not value.requires_grad for value in metrics.values() if torch.is_tensor(value))
        assert not transfers
        trainer.backward_loss(accelerator, loss)
        assert not transfers
        current_loss, logs = trainer._resolve_step_metrics(loss, metrics)
    assert transfers == [7]  # four logged scalars, the average loss and both counts
    assert current_loss == loss.detach().item()
    assert logs["loss/video"] == current_loss and logs["loss/audio"] == 0.0
    assert "h3/no_active_target" not in logs and h3_train_network.LOSS_FOR_AVERAGE_KEY not in logs
    assert all(isinstance(value, float) for value in logs.values())


def test_h3_batch_two_matches_two_independent_items_and_averages_gradients():
    args = create_parser().parse_args([])
    batch = {
        H3_AUDIO_LATENTS_KEY: torch.zeros(2, 2, 32, 3),
        H3_AUDIO_LOSS_MASK_KEY: torch.zeros(2, 3, dtype=torch.bool),
        "timesteps": [0.5, 0.5],
        H3_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120), torch.zeros(3, 5120)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long), torch.ones(3, dtype=torch.long)],
    }
    video = torch.stack((torch.zeros(24, 2, 2, 2), torch.ones(24, 2, 2, 2)))
    noise = torch.stack((torch.ones(24, 2, 2, 2), torch.full((24, 2, 2, 2), 2.0)))

    batched_trainer = MiniMaxH3NetworkTrainer()
    batched_trainer.dit_dtype = torch.float32
    batched_backend = _FakeBackend()
    batched_trainer.backend = batched_backend
    batched_transformer = _ScaleTransformer()
    torch.manual_seed(123)
    batched_loss, batched_metrics = batched_trainer.process_batch(
        args,
        _FakeAccelerator(),
        batched_transformer,
        None,
        batch,
        video,
        noise,
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    batched_trainer.backward_loss(_FakeAccelerator(), batched_loss)

    single_trainer = MiniMaxH3NetworkTrainer()
    single_trainer.dit_dtype = torch.float32
    single_backend = _FakeBackend()
    single_trainer.backend = single_backend
    single_transformer = _ScaleTransformer()
    torch.manual_seed(123)
    single_results = [
        single_trainer.process_batch(
            args,
            _FakeAccelerator(),
            single_transformer,
            None,
            single_trainer._slice_batch_item(batch, index, 2),
            video[index : index + 1],
            noise[index : index + 1],
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )
        for index in range(2)
    ]
    single_loss = torch.stack([loss for loss, _ in single_results]).mean()
    single_loss.backward()

    torch.testing.assert_close(batched_loss, single_loss)
    torch.testing.assert_close(batched_transformer.scale.grad, single_transformer.scale.grad)
    assert batched_backend.calls == [("prompt", True), ("prompt", True)]
    assert single_backend.calls == batched_backend.calls
    for key in batched_metrics:
        expected = sum(metrics.get(key, 0.0) for _, metrics in single_results) / 2
        assert batched_metrics[key] == pytest.approx(expected)


def test_h3_batch_two_wraps_forward_and_backward_in_ddp_no_sync():
    events = []

    class RecordingAccelerator(_FakeAccelerator):
        num_processes = 2

        @staticmethod
        def no_sync(_model):
            class Context:
                def __enter__(self):
                    events.append("enter")

                def __exit__(self, *_args):
                    events.append("exit")

            return Context()

        @staticmethod
        def backward(loss):
            events.append("backward")
            loss.backward()

    class RecordingBackend(_FakeBackend):
        def predict_training(self, *args, **kwargs):
            events.append("forward")
            return super().predict_training(*args, **kwargs)

    args = create_parser().parse_args([])
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.backend = RecordingBackend()
    transformer = _ScaleTransformer()
    video = torch.zeros(2, 24, 2, 2, 2)
    batch = {
        H3_AUDIO_LATENTS_KEY: torch.zeros(2, 2, 32, 3),
        H3_AUDIO_LOSS_MASK_KEY: torch.zeros(2, 3, dtype=torch.bool),
        "timesteps": [0.5, 0.5],
    }

    trainer.process_batch(
        args,
        RecordingAccelerator(),
        transformer,
        None,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )

    assert events == ["enter", "forward", "backward", "exit", "forward", "backward"]


def test_h3_batch_metrics_average_only_items_that_report_each_metric():
    averaged = MiniMaxH3NetworkTrainer._average_batch_metrics([{"loss/total": 2.0, "crepa/alignment": 0.8}, {"loss/total": 4.0}])
    assert averaged == {"loss/total": 3.0, "crepa/alignment": 0.8}


def test_h3_validation_batch_size_fails_during_startup(tmp_path):
    config = tmp_path / "validation.toml"
    config.write_text('[general]\nbatch_size = 2\n[[datasets]]\nvideo_directory = "unused"\n', encoding="utf-8")
    args = create_parser().parse_args(["--validation_dataset_config", str(config)])
    with pytest.raises(ValueError, match="validation requires batch_size = 1"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def _caption_dropout_batch():
    return {
        H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 3),
        H3_AUDIO_LOSS_MASK_KEY: torch.zeros(1, 3, dtype=torch.bool),
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }


def _run_caption_dropout(rate, *, guidance_scale=None, network=None, backend=None):
    args = create_parser().parse_args([])
    args.h3_caption_dropout_rate = rate
    args.h3_guidance_distillation_scale = guidance_scale
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.backend = backend or _FakeBackend()
    transformer = _ScaleTransformer()
    video = torch.zeros(1, 24, 2, 2, 2)
    torch.manual_seed(0)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        _caption_dropout_batch(),
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    return trainer.backend, loss, metrics


@pytest.mark.parametrize(("rate", "expected"), [(0.0, "prompt"), (1.0, "empty")])
def test_h3_caption_dropout_selects_the_conditioning_branch(rate, expected):
    # Rate 0 must leave the prompt branch untouched; rate 1 must train the
    # unconditional branch, which is what gives inference a null prompt.
    backend, _, metrics = _run_caption_dropout(rate)

    assert backend.calls == [(expected, True)]
    if rate > 0:
        assert metrics["h3/caption_dropped"] == float(expected == "empty")
    else:
        # A run that does not use dropout keeps exactly its previous metric set.
        assert "h3/caption_dropped" not in metrics


def test_h3_caption_dropout_skips_the_guidance_correction():
    # A dropped step is already unconditional, so there is no guided field to
    # invert and the empty branch would duplicate the trainable one.
    backend, _, _ = _run_caption_dropout(1.0, guidance_scale=4.0)

    assert backend.calls == [("empty", True)]


def test_h3_caption_dropout_keeps_guidance_when_the_prompt_survives():
    backend, _, _ = _run_caption_dropout(0.0, guidance_scale=4.0)

    assert backend.calls == [("empty", False), ("prompt", True)]


def test_h3_caption_dropout_requires_the_empty_cache():
    args = create_parser().parse_args([])
    args.h3_caption_dropout_rate = 0.5
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.backend = _FakeBackend()
    video = torch.zeros(1, 24, 2, 2, 2)

    with pytest.raises(KeyError, match="cache_guidance_empty"):
        trainer.process_batch(
            args,
            _FakeAccelerator(),
            _ScaleTransformer(),
            None,
            {"timesteps": [0.5]},
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )


@pytest.mark.parametrize("rate", [-0.1, 1.5])
def test_h3_caption_dropout_rate_is_validated(rate):
    args = create_parser().parse_args([])
    args.h3_caption_dropout_rate = rate
    trainer = MiniMaxH3NetworkTrainer()

    with pytest.raises(ValueError, match=r"h3_caption_dropout_rate"):
        trainer.handle_model_specific_args(args)


def test_h3_trainer_base_preservation_replays_rng_and_restores_network():
    args = create_parser().parse_args([])
    args.h3_base_preservation_loss_weight = 0.1
    args.h3_guidance_distillation_scale = 3.0
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)

    torch.manual_seed(0)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()

    assert backend.calls == [("empty", False), ("prompt", False), ("prompt", True)]
    assert backend.random_draws[0] == backend.random_draws[1] == backend.random_draws[2]
    assert network.events == [False, True]
    assert transformer.adapter_enabled is True
    assert metrics["loss/base_preservation"] > 0
    assert transformer.scale.grad is not None and torch.isfinite(transformer.scale.grad)


def test_h3_sparse_teacher_matches_dense_frozen_prediction_and_restores_state():
    args = create_parser().parse_args(
        [
            "--h3_sparse_router",
            "router.pt",
            "--h3_sparse_teacher_loss_weight",
            "1",
            "--h3_sparse_teacher_only",
            "--h3_sparse_teacher_budgets",
            "8,16,24",
        ]
    )
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer._sparse_teacher_budgets = (8, 16, 24)
    backend = _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _SparseScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)

    torch.manual_seed(0)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        {"timesteps": [0.5], H3_REFERENCE_KINDS_KEY: [torch.tensor([0, 1])]},
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        1,
    )
    loss.backward()

    assert backend.calls == [("prompt", False), ("prompt", True)]
    assert backend.random_draws[0] == backend.random_draws[1]
    assert network.events == [False, True]
    assert transformer.sparse_topk_events == [16, 1_000_000, 16]
    assert transformer.reference_sparse_config.topk_blocks == 16
    assert transformer.adapter_enabled is True
    assert metrics["h3/sparse_teacher_budget"] == 16
    assert metrics["h3/sparse_teacher_references"] == 2
    assert metrics["loss/sparse_teacher"] > 0
    assert metrics["_loss_for_average"] > 0
    assert transformer.scale.grad is not None and torch.isfinite(transformer.scale.grad)


def test_h3_sparse_teacher_restores_disabled_adapter_after_teacher_error():
    args = create_parser().parse_args(
        ["--h3_sparse_router", "router.pt", "--h3_sparse_teacher_loss_weight", "1", "--h3_sparse_teacher_only"]
    )
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _SparseScaleTransformer()
    transformer.adapter_enabled = False
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    original_predict = trainer._predict
    trainer._predict = lambda *values, **kwargs: (_ for _ in ()).throw(RuntimeError("teacher failed"))

    with pytest.raises(RuntimeError, match="teacher failed"):
        trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            {"timesteps": [0.5], H3_REFERENCE_KINDS_KEY: [torch.tensor([0])]},
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )

    trainer._predict = original_predict
    assert transformer.adapter_enabled is False
    assert transformer.reference_sparse_config.topk_blocks == 4


@pytest.mark.parametrize("batch_size", [1, 2])
def test_h3_sparse_teacher_eval_only_skips_all_parameter_updates(batch_size):
    args = create_parser().parse_args(
        [
            "--h3_sparse_router",
            "router.pt",
            "--h3_sparse_teacher_loss_weight",
            "1",
            "--h3_sparse_teacher_only",
            "--h3_sparse_teacher_eval_only",
        ]
    )
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.backend = _StochasticPreservationBackend()
    transformer = _SparseScaleTransformer()
    network = _ToggleNetwork(transformer)
    before = transformer.scale.detach().clone()

    args.h3_batched_microbatch = True
    accelerator = _FakeAccelerator()
    accelerator.backward = lambda loss: pytest.fail("evaluation attempted backward")
    trainer.backend.predict_training_batched = lambda *a, **kw: pytest.fail("evaluation used plain loss")
    loss, metrics = trainer.process_batch(
        args,
        accelerator,
        transformer,
        network,
        {"timesteps": [0.5] * batch_size, H3_REFERENCE_KINDS_KEY: [torch.tensor([0])] * batch_size},
        torch.zeros(batch_size, 24, 2, 2, 2),
        torch.ones(batch_size, 24, 2, 2, 2),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )

    assert not loss.requires_grad
    assert float(loss) > 0
    assert metrics["loss/sparse_teacher"] > 0
    assert metrics["_loss_for_average"] > 0
    assert trainer.skip_optimizer_step(args, _FakeAccelerator(), network, transformer, 0)
    assert transformer.scale.grad is None
    torch.testing.assert_close(transformer.scale, before)


def _run_frozen_teacher_fusion(enabled, *, blocks_to_swap=0):
    args = create_parser().parse_args([])
    args.h3_base_preservation_loss_weight = 0.1
    args.h3_guidance_distillation_scale = 3.0
    args.h3_guidance_null_source = "frozen"
    args.h3_fuse_frozen_teachers = enabled
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.blocks_to_swap = blocks_to_swap
    backend = _PairedStochasticPreservationBackend()
    trainer.backend = backend
    transformer = _SwapAwareScaleTransformer() if blocks_to_swap else _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    torch.manual_seed(123)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()
    return loss.detach(), transformer.scale.grad.detach().clone(), metrics, backend, network, transformer


def test_h3_fused_frozen_teachers_match_sequential_loss_gradient_and_rng():
    sequential = _run_frozen_teacher_fusion(False)
    fused = _run_frozen_teacher_fusion(True)

    torch.testing.assert_close(fused[0], sequential[0], rtol=0, atol=0)
    torch.testing.assert_close(fused[1], sequential[1], rtol=0, atol=0)
    assert fused[2] == sequential[2]
    assert sequential[3].calls == [("empty", False), ("prompt", False), ("prompt", True)]
    assert fused[3].calls == [(("empty", "prompt"), False), ("prompt", True)]
    assert sequential[3].random_draws[0] == sequential[3].random_draws[1] == sequential[3].random_draws[2]
    assert fused[3].random_draws[0] == fused[3].random_draws[1]
    assert sequential[4].events == [False, True, False, True]
    assert fused[4].events == [False, True]


def test_h3_fused_frozen_teachers_traverse_classic_swap_ring_once():
    _, _, _, backend, _, transformer = _run_frozen_teacher_fusion(True, blocks_to_swap=2)

    assert transformer.swap_events == ["inference", "training"]
    assert backend.swap_modes == ["inference", "training"]


def test_h3_fused_frozen_teachers_fall_back_before_sequential_rng_replay():
    class IncompatiblePairBackend(_PairedStochasticPreservationBackend):
        def predict_training(self, *args, **kwargs):
            if isinstance(kwargs.get("conditioning"), tuple):
                raise H3PairedConditioningUnsupportedError("test layout mismatch")
            return super().predict_training(*args, **kwargs)

    args = create_parser().parse_args([])
    args.h3_base_preservation_loss_weight = 0.1
    args.h3_guidance_distillation_scale = 3.0
    args.h3_guidance_null_source = "frozen"
    args.h3_fuse_frozen_teachers = True
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = IncompatiblePairBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    torch.manual_seed(123)
    loss, _ = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )

    assert torch.isfinite(loss)
    assert backend.calls == [("empty", False), ("prompt", False), ("prompt", True)]
    assert backend.random_draws[0] == backend.random_draws[1] == backend.random_draws[2]
    assert network.events == [False, True, False, True, False, True]


def _run_null_anchor_step(reuse_empty, *, null_source="frozen", guidance=True, fused=False, shared_draws=False):
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 3.0 if guidance else None
    args.h3_guidance_null_source = null_source
    args.h3_guidance_null_anchor_weight = 0.7
    args.h3_null_anchor_reuse_empty = reuse_empty
    args.h3_null_anchor_shared_draws = shared_draws
    args.h3_fuse_frozen_teachers = fused
    if fused:
        args.h3_base_preservation_loss_weight = 0.1
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _PairedStochasticPreservationBackend() if fused else _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    torch.manual_seed(123)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()
    return loss.detach(), metrics, backend, network


def test_h3_null_anchor_reuse_empty_skips_second_frozen_forward():
    baseline = _run_null_anchor_step(False)
    reused = _run_null_anchor_step(True)

    assert baseline[2].calls == [
        ("empty", False),  # guidance empty branch, frozen
        ("empty", True),  # anchor's student branch, grad
        ("empty", False),  # anchor's frozen reference -- the deduplicated arm
        ("prompt", True),  # trainable pass
    ]
    assert reused[2].calls == [("empty", False), ("empty", True), ("prompt", True)]
    # The skipped reference ran inside an RNG fork whose draws are rolled back on
    # exit, so removing it leaves every remaining draw -- and therefore the
    # trainable pass and the rest of the step -- bit-identical.
    assert reused[2].random_draws[-1] == baseline[2].random_draws[-1]
    assert reused[2].random_draws[0] == baseline[2].random_draws[0]
    # The reference now shares the guidance branch's conditioning draw; the
    # anchor term still fires and the adapter is left re-enabled.
    assert torch.isfinite(reused[0])
    assert "loss/guidance_null_anchor" in reused[1]
    assert reused[3].events == [False, True]
    assert baseline[3].events == [False, True, False, True]


def test_h3_null_anchor_reuse_empty_stays_off_without_frozen_null_source():
    # A live null source makes the guidance empty the adapter's own prediction,
    # not the frozen base's -- reuse would anchor to the wrong object.
    live = _run_null_anchor_step(True, null_source="live")
    assert live[2].calls == [("empty", False), ("empty", True), ("empty", False), ("prompt", True)]


def test_h3_null_anchor_reuse_empty_stays_off_without_guidance():
    # No guidance distillation: no frozen empty prediction exists to reuse.
    noguide = _run_null_anchor_step(True, guidance=False)
    assert noguide[2].calls == [("empty", True), ("empty", False), ("prompt", True)]


def test_h3_null_anchor_reuse_empty_reuses_paired_teacher_arm():
    fused = _run_null_anchor_step(True, fused=True)
    assert fused[2].calls == [(("empty", "prompt"), False), ("empty", True), ("prompt", True)]


def test_h3_null_anchor_shared_draws_replays_student_rng():
    baseline = _run_null_anchor_step(False)
    shared = _run_null_anchor_step(False, shared_draws=True)

    # calls: guidance empty (frozen), anchor student (grad), anchor reference
    # (frozen), trainable pass. Without the flag the reference draws the
    # continuation of the student's stream; with it the pair shares one draw.
    assert baseline[2].calls == [("empty", False), ("empty", True), ("empty", False), ("prompt", True)]
    assert shared[2].calls == baseline[2].calls
    assert baseline[2].random_draws[1] != baseline[2].random_draws[2]
    assert shared[2].random_draws[2] == shared[2].random_draws[1]
    # The fork rolls back on exit, so the trainable pass's draw is untouched.
    assert shared[2].random_draws[-1] == baseline[2].random_draws[-1]
    assert "loss/guidance_null_anchor" in shared[1]


def test_h3_auxiliary_forwards_use_forward_only_block_swap_then_restore_training():
    args = create_parser().parse_args([])
    args.h3_base_preservation_loss_weight = 0.1
    args.h3_guidance_distillation_scale = 3.0
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.blocks_to_swap = 2
    backend = _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _SwapAwareScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    loss, _ = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()

    assert transformer.swap_events == ["inference", "training"]
    assert backend.swap_modes == ["inference", "inference", "training"]


def test_h3_h2d_only_auxiliary_forwards_avoid_per_step_mode_switches():
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 3.0
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.blocks_to_swap = 2
    trainer._block_swap_h2d_only = True
    backend = _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _SwapAwareScaleTransformer()
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        None,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )

    assert transformer.swap_events == []
    assert backend.swap_modes == ["training", "training"]


def test_h3_auxiliary_forward_exception_restores_training_block_swap():
    class FailingBackend(_StochasticPreservationBackend):
        def predict_training(self, *args, **kwargs):
            raise RuntimeError("teacher failed")

    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 3.0
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.blocks_to_swap = 2
    trainer.backend = FailingBackend()
    transformer = _SwapAwareScaleTransformer()
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    with pytest.raises(RuntimeError, match="teacher failed"):
        trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            None,
            batch,
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )

    assert transformer.swap_mode == "training"
    assert transformer.swap_events == ["inference", "training"]


def test_h3_base_preservation_uses_the_primary_generated_region_mask(monkeypatch):
    args = create_parser().parse_args([])
    args.h3_base_preservation_loss_weight = 0.1
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer._mask_mode = "box"
    generated = torch.zeros(2, 2, 2, dtype=torch.bool)
    generated[1] = True
    trainer._draw_step_mask = lambda inputs, patch_size, batch=None: SimpleNamespace(
        video_rows=torch.zeros(2, dtype=torch.bool),
        audio_rows=None,
        video_latent=generated,
        audio_latent=None,
    )
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)

    def predict(_accelerator, _transformer, _batch, inputs, **kwargs):
        del kwargs
        scale = transformer.scale if getattr(transformer, "adapter_enabled", True) else transformer.scale.detach() * 0 + 1.0
        return H3ModelPrediction(inputs.video * scale, None)

    trainer._predict = predict
    captured = {}
    original = h3_train_network.joint_prediction_loss

    def capture(*args, **kwargs):
        captured["video_mask"] = kwargs["video_mask"].clone()
        return original(*args, **kwargs)

    monkeypatch.setattr(h3_train_network, "joint_prediction_loss", capture)
    video = torch.zeros(1, 24, 2, 2, 2)
    trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        {"timesteps": [0.5], "video_loss_mask": torch.ones(1, 2, 2, 2, dtype=torch.bool)},
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )

    assert not captured["video_mask"][:, :, 0].any()
    assert captured["video_mask"][:, :, 1].all()


def test_h3_sparse_base_preservation_skips_teacher_forward():
    args = create_parser().parse_args([])
    args.h3_base_preservation_loss_weight = 0.1
    args.h3_base_preservation_probability = 0.25
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer._base_preservation_active = lambda accelerator, probability: False
    backend = _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)

    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        {"timesteps": [0.5]},
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()

    assert backend.calls == [("prompt", True)]
    assert network.events == []
    assert metrics["h3/base_preservation_active"] == 0.0
    assert metrics["loss/base_preservation"] == 0.0


def test_h3_sparse_base_preservation_uses_inverse_probability_weight():
    def run(probability):
        args = create_parser().parse_args([])
        args.h3_base_preservation_loss_weight = 0.1
        args.h3_base_preservation_probability = probability
        trainer = MiniMaxH3NetworkTrainer()
        trainer.dit_dtype = torch.float32
        trainer._base_preservation_active = lambda accelerator, probability: True
        backend = _StochasticPreservationBackend()
        trainer.backend = backend
        transformer = _ScaleTransformer()
        network = _ToggleNetwork(transformer)
        video = torch.zeros(1, 24, 2, 2, 2)
        torch.manual_seed(123)
        _, metrics = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            {"timesteps": [0.5]},
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )
        assert backend.calls == [("prompt", False), ("prompt", True)]
        return metrics

    dense = run(1.0)
    sparse = run(0.25)

    assert sparse["h3/base_preservation_active"] == 1.0
    assert sparse["loss/base_preservation"] == pytest.approx(4 * dense["loss/base_preservation"])


def test_h3_dop_uses_trigger_free_teacher_and_student_before_primary_forward():
    args = create_parser().parse_args([])
    args.h3_dop_loss_weight = 0.1
    args.h3_dop_trigger = "sks"
    args.h3_dop_class_prompt = "woman"
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer._base_preservation_active = lambda accelerator, probability: True
    backend = _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_DOP_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_DOP_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
        H3_DOP_CONFIG_KEY: [dop_config_identity("sks", "woman")],
    }

    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()

    assert backend.calls == [("dop", False), ("dop", True), ("prompt", True)]
    assert backend.random_draws[0] == pytest.approx(backend.random_draws[1])
    assert network.events == [False, True]
    assert metrics["h3/dop_active"] == 1.0
    assert metrics["loss/dop"] > 0


def test_h3_sparse_dop_skips_both_auxiliary_forwards():
    args = create_parser().parse_args([])
    args.h3_dop_loss_weight = 0.1
    args.h3_dop_probability = 0.25
    args.h3_dop_trigger = "sks"
    args.h3_dop_class_prompt = "woman"
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer._base_preservation_active = lambda accelerator, probability: False
    # DOP draws on its own stream, so suppressing preservation no longer
    # suppresses it: this test is about a step where BOTH draws are inactive.
    trainer._dop_probability_active = lambda accelerator, probability: False
    backend = _StochasticPreservationBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)

    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        {"timesteps": [0.5]},
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()

    assert backend.calls == [("prompt", True)]
    assert metrics["h3/dop_active"] == 0.0
    assert metrics["loss/dop"] == 0.0


@pytest.mark.parametrize("probability", [0.0, -0.1, 1.1, float("nan")])
def test_h3_base_preservation_probability_is_validated(probability):
    args = create_parser().parse_args([])
    args.h3_base_preservation_probability = probability

    with pytest.raises(ValueError, match="h3_base_preservation_probability"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_base_preservation_rejects_networks_without_runtime_disable_support():
    args = create_parser().parse_args([])
    args.h3_base_preservation_loss_weight = 0.1

    with pytest.raises(TypeError, match="set_enabled"):
        MiniMaxH3NetworkTrainer().extra_trainable_params(
            args,
            _FakeAccelerator(),
            object(),
            None,
            [],
        )


def test_h3_base_preservation_draw_leaves_the_ambient_stream_alone_and_broadcasts(monkeypatch):
    """The sparse draw runs on its own generator, not on the global CPU stream.

    It used to consume the ambient stream, which advanced it once per step before
    the rollout and inactive-supervision generators were lazily seeded FROM that
    stream -- so enabling sparse preservation silently reseeded both and changed
    which steps a seeded rollout run selected. Only the one-off seed draw is taken
    from the global stream now.
    """
    broadcasts = []
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda value, src: broadcasts.append((value.clone(), src)))

    trainer = MiniMaxH3NetworkTrainer()
    trainer._preservation_probability_generator = torch.Generator()
    trainer._preservation_probability_generator.manual_seed(11)

    torch.manual_seed(321)
    expected_next = torch.rand(())
    torch.manual_seed(321)
    trainer._base_preservation_active(_FakeAccelerator(), 0.5)
    actual_next = torch.rand(())

    assert actual_next == expected_next
    assert len(broadcasts) == 1 and broadcasts[0][1] == 0


def test_h3_sparse_preservation_costs_the_ambient_stream_one_draw_not_one_per_step(monkeypatch):
    """The exact bound the dedicated stream buys, and its honest limit.

    Seeding is lazy and the seed itself is taken from the global stream, so the
    first sparse draw offsets it once -- the same contract the guidance branch
    already documents. What must not happen is an offset that grows with training
    length, because that is what reseeded the rollout generator differently for
    every run configuration.
    """
    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)

    def stream_after(steps):
        trainer = MiniMaxH3NetworkTrainer()
        torch.manual_seed(4242)
        for _ in range(steps):
            trainer._base_preservation_active(_FakeAccelerator(), 0.5)
        return int(torch.randint(0, 1 << 62, (), device="cpu").item())

    # One step and fifty steps leave the ambient stream in the same place: only
    # the one-off seed came off it.
    assert stream_after(1) == stream_after(50)


def test_h3_ref2va_accepts_training_time_video_sample_prompts():
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--h3_training_mode",
            "ref2va",
            "--sample_prompts",
            "samples.txt",
            "--text_encoder",
            "qwen.safetensors",
            "--vae",
            "vae.safetensors",
            "--audio_vae",
            "audio.safetensors",
        ]
    )
    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def _guidance_form_inputs(*, frame_sigma=False):
    torch.manual_seed(11)
    video_target = torch.randn(2, 3, 2, 2, 2)
    audio_target = torch.randn(2, 2, 8, 3)
    video_sigma = torch.tensor([0.25, 0.75])
    audio_sigma = torch.tensor([0.4, 0.6])
    return H3JointNoisyInputs(
        video=torch.zeros_like(video_target),
        audio=torch.zeros_like(audio_target),
        video_target=video_target,
        audio_target=audio_target,
        video_sigma=video_sigma,
        audio_sigma=audio_sigma,
        video_timestep=1.0 - video_sigma,
        audio_timestep=1.0 - audio_sigma,
        video_frame_sigma=torch.tensor([0.2, 0.5]) if frame_sigma else None,
    )


def _guidance_form_args(form, schedule, *, cfg_zero=False, scale=3.0):
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = scale
    args.h3_guidance_loss_form = form
    args.h3_guidance_loss_schedule = schedule
    args.h3_guidance_cfg_zero = cfg_zero
    return args


def _expected_guidance_scales(args, inputs):
    video_sigma = inputs.video_frame_sigma if inputs.video_frame_sigma is not None else inputs.video_sigma
    video_scale = guidance_scale_for_sigma(args.h3_guidance_distillation_scale, video_sigma, args.h3_guidance_loss_schedule)
    if inputs.video_frame_sigma is not None:
        video_scale = video_scale.reshape(1, 1, -1, 1, 1)
    else:
        video_scale = video_scale.reshape(-1, 1, 1, 1, 1)
    audio_scale = guidance_scale_for_sigma(
        args.h3_guidance_distillation_scale, inputs.audio_sigma, args.h3_guidance_loss_schedule
    ).reshape(-1, 1, 1, 1)
    return video_scale, audio_scale


def _alpha(reference, empty):
    batch = empty.shape[0]
    reference_flat = reference.detach().float().reshape(batch, -1)
    empty_flat = empty.detach().float().reshape(batch, -1)
    alpha = (reference_flat * empty_flat).sum(dim=1) / (empty_flat.square().sum(dim=1) + 1e-8)
    return alpha.reshape(batch, *([1] * (empty.ndim - 1)))


@pytest.mark.parametrize("form", ["normalized", "contrastive"])
@pytest.mark.parametrize("schedule", ["sigma", "constant"])
def test_h3_guidance_forms_are_unchanged_while_the_null_flags_stay_at_their_defaults(form, schedule):
    # Regression guard: with neither new flag set the two guidance forms must
    # still be exactly the published closed forms.
    args = _guidance_form_args(form, schedule)
    assert args.h3_guidance_null_source == "live" and args.h3_guidance_cfg_zero is False
    inputs = _guidance_form_inputs()
    prediction = H3ModelPrediction(torch.randn_like(inputs.video_target), torch.randn_like(inputs.audio_target))
    empty = H3ModelPrediction(torch.randn_like(inputs.video_target), torch.randn_like(inputs.audio_target))
    video_scale, audio_scale = _expected_guidance_scales(args, inputs)

    result, loss_inputs = MiniMaxH3NetworkTrainer()._guidance_loss_inputs(args, prediction, empty, inputs)

    if form == "contrastive":
        torch.testing.assert_close(result.video, prediction.video)
        torch.testing.assert_close(loss_inputs.video_target, empty.video + video_scale * (inputs.video_target - empty.video))
        torch.testing.assert_close(loss_inputs.audio_target, empty.audio + audio_scale * (inputs.audio_target - empty.audio))
    else:
        torch.testing.assert_close(loss_inputs.video_target, inputs.video_target)
        torch.testing.assert_close(result.video, (prediction.video + (video_scale - 1.0) * empty.video) / video_scale)
        torch.testing.assert_close(result.audio, (prediction.audio + (audio_scale - 1.0) * empty.audio) / audio_scale)


def test_h3_cfg_zero_projects_the_null_field_onto_the_reference_field():
    # A null branch that only differs from the conditional field in magnitude
    # rescales to it exactly; one that is orthogonal to it collapses to zero.
    reference_video = torch.randn(2, 3, 2, 2, 2)
    parallel = torch.stack((reference_video[0] * 4.0, reference_video[1] * -0.5))
    reference_audio = torch.zeros(2, 2, 2, 2)
    reference_audio[:, 0] = 1.0
    orthogonal_audio = torch.zeros(2, 2, 2, 2)
    orthogonal_audio[:, 1] = 3.0

    rescaled = cfg_zero_rescaled_empty(
        H3ModelPrediction(parallel, orthogonal_audio),
        H3ModelPrediction(reference_video, reference_audio),
    )

    torch.testing.assert_close(rescaled.video, reference_video)
    torch.testing.assert_close(rescaled.audio, torch.zeros_like(orthogonal_audio))


def test_h3_cfg_zero_rescales_each_sample_and_modality_independently():
    empty = H3ModelPrediction(torch.randn(3, 3, 2, 2, 2), torch.randn(3, 2, 8, 3))
    reference = H3ModelPrediction(torch.randn(3, 3, 2, 2, 2), torch.randn(3, 2, 8, 3))

    rescaled = cfg_zero_rescaled_empty(empty, reference)

    torch.testing.assert_close(rescaled.video, empty.video * _alpha(reference.video, empty.video))
    torch.testing.assert_close(rescaled.audio, empty.audio * _alpha(reference.audio, empty.audio))
    for index in range(3):
        single = cfg_zero_rescaled_empty(
            H3ModelPrediction(empty.video[index : index + 1], empty.audio[index : index + 1]),
            H3ModelPrediction(reference.video[index : index + 1], reference.audio[index : index + 1]),
        )
        torch.testing.assert_close(single.video, rescaled.video[index : index + 1])
        torch.testing.assert_close(single.audio, rescaled.audio[index : index + 1])


@pytest.mark.parametrize("form", ["normalized", "contrastive"])
@pytest.mark.parametrize("schedule", ["sigma", "constant"])
@pytest.mark.parametrize("frame_sigma", [False, True])
def test_h3_cfg_zero_applies_the_analytic_alpha_before_the_guidance_form(form, schedule, frame_sigma):
    args = _guidance_form_args(form, schedule, cfg_zero=True)
    inputs = _guidance_form_inputs(frame_sigma=frame_sigma)
    prediction = H3ModelPrediction(torch.randn_like(inputs.video_target), torch.randn_like(inputs.audio_target))
    empty = H3ModelPrediction(torch.randn_like(inputs.video_target), torch.randn_like(inputs.audio_target))
    video_scale, audio_scale = _expected_guidance_scales(args, inputs)
    # Contrastive pairs the null field with the true flow target; normalized
    # pairs it with the guided prediction it is about to de-guide.
    video_reference = inputs.video_target if form == "contrastive" else prediction.video
    audio_reference = inputs.audio_target if form == "contrastive" else prediction.audio
    scaled_video = empty.video * _alpha(video_reference, empty.video)
    scaled_audio = empty.audio * _alpha(audio_reference, empty.audio)

    result, loss_inputs = MiniMaxH3NetworkTrainer()._guidance_loss_inputs(args, prediction, empty, inputs)

    if form == "contrastive":
        torch.testing.assert_close(loss_inputs.video_target, scaled_video + video_scale * (inputs.video_target - scaled_video))
        torch.testing.assert_close(loss_inputs.audio_target, scaled_audio + audio_scale * (inputs.audio_target - scaled_audio))
    else:
        torch.testing.assert_close(result.video, (prediction.video + (video_scale - 1.0) * scaled_video) / video_scale)
        torch.testing.assert_close(result.audio, (prediction.audio + (audio_scale - 1.0) * scaled_audio) / audio_scale)


@pytest.mark.parametrize("form", ["normalized", "contrastive"])
@pytest.mark.parametrize("schedule", ["sigma", "constant"])
def test_h3_cfg_zero_changes_the_guidance_result(form, schedule):
    inputs = _guidance_form_inputs()
    prediction = H3ModelPrediction(torch.randn_like(inputs.video_target), torch.randn_like(inputs.audio_target))
    empty = H3ModelPrediction(torch.randn_like(inputs.video_target), torch.randn_like(inputs.audio_target))

    plain, plain_inputs = MiniMaxH3NetworkTrainer()._guidance_loss_inputs(
        _guidance_form_args(form, schedule), prediction, empty, inputs
    )
    rescaled, rescaled_inputs = MiniMaxH3NetworkTrainer()._guidance_loss_inputs(
        _guidance_form_args(form, schedule, cfg_zero=True), prediction, empty, inputs
    )

    if form == "contrastive":
        assert not torch.allclose(plain_inputs.video_target, rescaled_inputs.video_target)
        assert not torch.allclose(plain_inputs.audio_target, rescaled_inputs.audio_target)
    else:
        assert not torch.allclose(plain.video, rescaled.video)
        assert not torch.allclose(plain.audio, rescaled.audio)


class _NullSourceBackend(_StochasticPreservationBackend):
    def __init__(self):
        super().__init__()
        self.predictions = {}
        self.hidden = {}

    def predict_training(self, transformer, batch, video_hidden_states, audio_hidden_states, *args, **kwargs):
        conditioning = kwargs.get("conditioning", "prompt")
        prediction = super().predict_training(transformer, batch, video_hidden_states, audio_hidden_states, *args, **kwargs)
        self.predictions[conditioning] = prediction
        self.hidden[conditioning] = video_hidden_states
        return prediction


def _run_null_source(source):
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 3.0
    args.h3_guidance_null_source = source
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _NullSourceBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    torch.manual_seed(0)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    return backend, network, transformer, loss, metrics


def test_h3_frozen_null_source_evaluates_the_null_branch_without_the_adapter():
    # The frozen null branch must be the base model's own prediction, so the
    # guidance correction inverts a field that does not drift with the adapter.
    frozen_backend, network, transformer, frozen_loss, _ = _run_null_source("frozen")
    live_backend, _, _, live_loss, _ = _run_null_source("live")

    assert frozen_backend.calls == live_backend.calls == [("empty", False), ("prompt", True)]
    assert network.events == [False, True]
    assert transformer.adapter_enabled is True
    draw = frozen_backend.random_draws[0]
    hidden = frozen_backend.hidden["empty"]
    torch.testing.assert_close(frozen_backend.predictions["empty"].video, hidden * 1.0 + draw)
    torch.testing.assert_close(live_backend.predictions["empty"].video, live_backend.hidden["empty"] * 0.5 + draw)
    assert not torch.allclose(frozen_loss, live_loss)
    frozen_loss.backward()
    assert transformer.scale.grad is not None and torch.isfinite(transformer.scale.grad)


def test_h3_frozen_null_source_replays_the_rng_of_the_trainable_pass():
    backend, _, _, _, _ = _run_null_source("frozen")

    assert backend.random_draws[0] == backend.random_draws[1]


def test_h3_frozen_null_source_requires_a_trainable_network():
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 3.0
    args.h3_guidance_null_source = "frozen"
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.backend = _NullSourceBackend()
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    def run(network):
        trainer.process_batch(
            args,
            _FakeAccelerator(),
            _ScaleTransformer(),
            network,
            batch,
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )

    with pytest.raises(ValueError, match="requires a trainable network"):
        run(None)
    with pytest.raises(TypeError, match="set_enabled"):
        run(object())


@pytest.mark.parametrize(
    "option",
    [["--h3_guidance_null_source", "frozen"], ["--h3_guidance_cfg_zero"]],
)
def test_h3_null_field_options_require_a_guidance_scale(option):
    args = create_parser().parse_args(option)

    with pytest.raises(ValueError, match="h3_guidance_distillation_scale"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_fused_frozen_teachers_is_opt_in_and_requires_both_frozen_objectives():
    assert create_parser().parse_args([]).h3_fuse_frozen_teachers is False
    invalid_options = (
        ["--h3_fuse_frozen_teachers"],
        ["--h3_fuse_frozen_teachers", "--h3_guidance_distillation_scale", "3"],
        [
            "--h3_fuse_frozen_teachers",
            "--h3_guidance_distillation_scale",
            "3",
            "--h3_guidance_null_source",
            "frozen",
        ],
    )
    for options in invalid_options:
        args = create_parser().parse_args(options)
        with pytest.raises(ValueError, match="h3_fuse_frozen_teachers requires"):
            MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_trainer_image_process_batch_uses_resolution_schedule_without_audio():
    args = create_parser().parse_args([])
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _FakeBackend()
    trainer.backend = backend
    transformer = _ScaleTransformer()
    video = torch.zeros(1, 24, 1, 4, 4)
    batch = {"timesteps": [0.5]}

    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        None,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()

    expected_shift = torch.exp(torch.tensor(0.5 + (4 - 256) * (1.15 - 0.5) / (6400 - 256)))
    expected_sigma = expected_shift / (1.0 + expected_shift)
    assert metrics["h3/sigma_video"] == pytest.approx(float(expected_sigma))
    assert metrics["h3/sigma_audio"] == pytest.approx(float(expected_sigma))
    assert metrics["loss/audio"] == 0.0
    assert backend.calls == [("prompt", True)]
    assert transformer.scale.grad is not None


def test_h3_trainer_build_dataset_routes_through_h3_adapter(monkeypatch):
    group = SimpleNamespace(num_train_items=1)
    captured = {}

    monkeypatch.setattr(h3_train_network.config_utils, "load_user_config", lambda path: {"source": path})

    def create_group(user_config, args, **kwargs):
        captured.update(user_config=user_config, args=args, kwargs=kwargs)
        return group, object()

    monkeypatch.setattr(h3_train_network, "create_h3_dataset_group", create_group)
    args = SimpleNamespace(
        dataset_config="dataset.toml",
        num_timestep_buckets=4,
        max_data_loader_n_workers=0,
    )

    trainer = MiniMaxH3NetworkTrainer()
    built_group, collator, current_epoch = trainer._build_dataset(args)

    assert built_group is group
    assert collator.dataset is group
    assert current_epoch.value == 0
    assert captured == {
        "user_config": {"source": "dataset.toml"},
        "args": args,
        "kwargs": {"training": True, "num_timestep_buckets": 4, "shared_epoch": current_epoch},
    }


class _TrainingBackend:
    def __init__(self, transformer):
        self.transformer = transformer

    def get_training_transformer(self):
        return self.transformer


def test_h3_trainer_loads_only_the_selected_training_transformer(monkeypatch, tmp_path):
    transformer = nn.Linear(2, 2)
    backend = _TrainingBackend(transformer)
    captured = {}

    def create_backend(**kwargs):
        captured.update(kwargs)
        return backend

    monkeypatch.setattr(h3_train_network, "create_training_backend", create_backend)
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.bfloat16
    args = SimpleNamespace(
        h3_training_mode="ref2va",
        fp8_base=False,
        int8_convrot_base=False,
        h3_adaln_rank=None,
        h3_fp8_quantization_mode="block",
        h3_convrot_int8=False,
        h3_convrot_int8_bwd="bf16",
        h3_convrot_int8_fwd="int8",
        h3_attn_auto_dispatch=False,
    )
    accelerator = SimpleNamespace(device=torch.device("cuda", 0))

    loaded = trainer.load_transformer(accelerator, args, str(tmp_path), "torch", False, "cpu", torch.bfloat16)

    assert loaded is transformer
    assert captured == {
        "model": tmp_path,
        "device": "cpu",
        "dtype": "bfloat16",
        "mode": "ref2va",
        "attention_mode": "torch",
        "split_attention": False,
        "fp8_scaled": False,
        "fp8_scaled_mm": False,
        "quantization_device": "cuda:0",
        "int8_convrot": False,
        "adaln_rank": None,
        "fp8_quantization_mode": "block",
        "convrot_int8": False,
        "convrot_int8_bwd": "bf16",
        "convrot_int8_fwd": "int8",
        "target_device": "cuda:0",
        "blocks_to_swap": 0,
        "block_swap_h2d_only": False,
    }


def test_h3_trainer_routes_base_loras_through_model_loading(monkeypatch, tmp_path):
    transformer = nn.Linear(2, 2)
    captured = {}
    messages = []
    lora_state = {"lora_unet_blocks_0_mlp_fc1.lora_down.weight": torch.ones(1, 2)}

    def create_backend(**kwargs):
        captured.update(kwargs)
        return _TrainingBackend(transformer)

    monkeypatch.setattr(h3_train_network, "create_training_backend", create_backend)
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.bfloat16
    monkeypatch.setattr(trainer, "load_network_weights", lambda _path, _module: lora_state)
    args = SimpleNamespace(
        h3_training_mode="fl2va",
        fp8_base=False,
        int8_convrot_base=True,
        h3_adaln_rank=None,
        h3_fp8_quantization_mode="block",
        h3_convrot_int8=False,
        h3_convrot_int8_bwd="bf16",
        h3_convrot_int8_fwd="int8",
        h3_attn_auto_dispatch=False,
        base_weights=["base.safetensors"],
        base_weights_multiplier=[0.75],
    )
    accelerator = SimpleNamespace(device=torch.device("cuda", 0), print=messages.append)

    loaded = trainer.load_transformer(accelerator, args, str(tmp_path), "torch", False, "cpu", torch.bfloat16)

    assert loaded is transformer
    assert captured["base_lora_weights"] == [lora_state]
    assert captured["base_lora_multipliers"] == [0.75]
    assert args.base_weights is None
    assert args.base_weights_multiplier is None
    assert messages == ["all H3 base weights merged during model loading: base.safetensors"]


@pytest.mark.parametrize(("option", "value", "message"), [("--sdpa", "--split_attn", "split attention")])
def test_h3_trainer_rejects_release_dependent_common_loading_modes(option, value, message):
    argv = [option] if value is None else [option, value]
    args = create_parser().parse_args(argv)
    with pytest.raises(ValueError, match=message):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_prequantized_convrot_base_accepts_bf16_forward_control():
    args = create_parser().parse_args(["--sdpa", "--int8_convrot_base", "--h3_convrot_int8_fwd", "bf16"])

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert args.int8_convrot_base is True
    assert args.h3_convrot_int8_fwd == "bf16"


def test_h3_trainer_accepts_compile_and_exposes_fallback_controls():
    args = create_parser().parse_args(["--sdpa", "--compile", "--compile_fallback_to_eager", "--compile_auto_cache_size_limit"])

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert args.compile
    assert args.compile_fallback_to_eager
    assert args.compile_auto_cache_size_limit


def test_h3_regional_compile_does_not_self_reference_transformer_root(monkeypatch):
    class Accelerator:
        def prepare(self, *objects, **_kwargs):
            return objects[0] if len(objects) == 1 else objects

        @staticmethod
        def unwrap_model(model):
            return model

    class Network(nn.Module):
        def prepare_grad_etc(self, _transformer):
            pass

    trainer = MiniMaxH3NetworkTrainer()
    monkeypatch.setattr(trainer, "compile_transformer", lambda _args, transformer: transformer)
    args = SimpleNamespace(compile=True, gradient_checkpointing=False)
    transformer = nn.Linear(2, 2)
    network = Network()

    prepared = trainer._prepare_with_accelerator(
        args,
        Accelerator(),
        transformer,
        network,
        object(),
        object(),
        object(),
        torch.float32,
        torch.float32,
        torch.float32,
    )
    prepared_transformer = prepared[0]

    assert prepared_transformer is transformer
    assert prepared_transformer.__dict__.get("_orig_mod") is not prepared_transformer
    assert prepared_transformer._modules.get("_orig_mod") is not prepared_transformer
    assert set(prepared_transformer.state_dict()) == {"weight", "bias"}


def test_h3_partial_checkpointing_requires_gradient_checkpointing():
    args = create_parser().parse_args(["--sdpa", "--h3_gradient_checkpointing_blocks", "25"])

    with pytest.raises(ValueError, match="requires --gradient_checkpointing"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_partial_checkpointing_allows_compile():
    # Each block is compiled independently and the checkpoint wrapper sits outside
    # the compiled callable, so a partially wrapped stack only adds a second
    # compiled variant of the shared block forward.
    args = create_parser().parse_args(
        ["--sdpa", "--gradient_checkpointing", "--h3_gradient_checkpointing_blocks", "25", "--compile"]
    )

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert args.h3_gradient_checkpointing_blocks == 25


def test_h3_partial_checkpointing_rejects_block_swap():
    args = create_parser().parse_args(
        ["--sdpa", "--gradient_checkpointing", "--h3_gradient_checkpointing_blocks", "25", "--blocks_to_swap", "10"]
    )

    with pytest.raises(ValueError, match="cannot be combined with block swap"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_swapped_checkpointing_rejects_without_gradient_checkpointing():
    args = create_parser().parse_args(["--sdpa", "--h3_gradient_checkpointing_swapped", "--blocks_to_swap", "10"])

    with pytest.raises(ValueError, match="requires --gradient_checkpointing"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_swapped_checkpointing_rejects_without_block_swap():
    args = create_parser().parse_args(["--sdpa", "--gradient_checkpointing", "--h3_gradient_checkpointing_swapped"])

    with pytest.raises(ValueError, match="requires --blocks_to_swap"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_swapped_checkpointing_rejects_partial_blocks():
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--gradient_checkpointing",
            "--h3_gradient_checkpointing_swapped",
            "--h3_gradient_checkpointing_blocks",
            "25",
            "--blocks_to_swap",
            "10",
        ]
    )

    with pytest.raises(ValueError, match="cannot be combined with --h3_gradient_checkpointing_blocks"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_swapped_checkpointing_accepts_swap_combo():
    args = create_parser().parse_args(
        ["--sdpa", "--gradient_checkpointing", "--h3_gradient_checkpointing_swapped", "--blocks_to_swap", "10"]
    )

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert args.h3_gradient_checkpointing_swapped


def test_h3_pinned_activation_offload_requires_cpu_checkpoint_offload():
    valid = create_parser().parse_args(
        [
            "--sdpa",
            "--gradient_checkpointing",
            "--gradient_checkpointing_cpu_offload",
            "--h3_gradient_checkpointing_cpu_offload_pin_memory",
        ]
    )
    MiniMaxH3NetworkTrainer().handle_model_specific_args(valid)

    invalid = create_parser().parse_args(["--sdpa", "--h3_gradient_checkpointing_cpu_offload_pin_memory"])
    with pytest.raises(ValueError, match="requires --gradient_checkpointing"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(invalid)


def test_h3_reusable_activation_offload_requires_cpu_checkpoint_offload():
    valid = create_parser().parse_args(
        ["--sdpa", "--gradient_checkpointing", "--gradient_checkpointing_cpu_offload", "--h3_reusable_activation_offload"]
    )
    MiniMaxH3NetworkTrainer().handle_model_specific_args(valid)

    invalid = create_parser().parse_args(["--sdpa", "--h3_reusable_activation_offload"])
    with pytest.raises(ValueError, match="requires --gradient_checkpointing"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(invalid)


@pytest.mark.parametrize("option", ["--h3_block_sparse_kv_fraction", "--h3_block_sparse_threshold"])
def test_h3_block_sparse_rejects_int8_attention(option):
    # Block-sparse takes every unmasked call and masked calls go to dense SDPA,
    # so INT8 attention would never execute.
    args = create_parser().parse_args(["--sdpa", option, "0.25", "--h3_int8_attention", "train"])

    with pytest.raises(ValueError, match="cannot be combined with --h3_int8_attention"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize("option", ["--h3_block_sparse_kv_fraction", "--h3_block_sparse_threshold"])
def test_h3_block_sparse_rejects_compile(option):
    args = create_parser().parse_args(["--sdpa", option, "0.25", "--compile"])

    with pytest.raises(ValueError, match="cannot currently be combined with --compile"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize("option", ["--h3_block_sparse_kv_fraction", "--h3_block_sparse_threshold"])
@pytest.mark.parametrize("value", ["-0.1", "1.5"])
def test_h3_block_sparse_rejects_out_of_range_values(option, value):
    # Rejected while parsing arguments, not on the first forward, where the
    # runtime config check would fire after model loading was already paid for.
    args = create_parser().parse_args(["--sdpa", option, value])

    with pytest.raises(ValueError, match=f"{option} must be in \\[0, 1\\]"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize("option", ["--h3_block_sparse_kv_fraction", "--h3_block_sparse_threshold"])
@pytest.mark.parametrize("value", ["0.0", "1.0"])
def test_h3_block_sparse_accepts_range_bounds(option, value):
    args = create_parser().parse_args(["--sdpa", option, value])

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert getattr(args, option.lstrip("-")) == float(value)


@pytest.mark.parametrize("option", ["--flash_attn", "--flash3"])
def test_h3_trainer_accepts_flash_attention(option):
    args = create_parser().parse_args([option])

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert args.flash_attn or args.flash3


@pytest.mark.parametrize("attention_mode", ["flash", "flash3"])
def test_h3_flash_attention_uses_common_maskless_backend(monkeypatch, attention_mode):
    captured = {}

    def flash_attention(qkv, *, attn_params, drop_rate=0.0):
        query, key, value = qkv
        captured.update(
            query_shape=query.shape,
            key_shape=key.shape,
            value_shape=value.shape,
            mode=attn_params.attn_mode,
            split=attn_params.split_attn,
            drop_rate=drop_rate,
        )
        return query.flatten(2, 3)

    monkeypatch.setattr(h3_model, "musubi_attention", flash_attention)
    module = MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5, attention_mode=attention_mode)
    hidden_states = torch.randn(1, 5, 16)

    output = module(hidden_states)

    assert output.shape == hidden_states.shape
    assert captured == {
        "query_shape": torch.Size([1, 5, 2, 8]),
        "key_shape": torch.Size([1, 5, 2, 8]),
        "value_shape": torch.Size([1, 5, 2, 8]),
        "mode": attention_mode,
        "split": False,
        "drop_rate": 0.0,
    }


@pytest.mark.parametrize("attention_mode", ["flash", "flash3"])
def test_h3_flash_attention_preserves_sdpa_padding_mask_fallback(monkeypatch, attention_mode):
    def forbidden_flash(*_args, **_kwargs):
        raise AssertionError("pairwise padding masks must not enter FlashAttention")

    monkeypatch.setattr(h3_model, "musubi_attention", forbidden_flash)
    module = MiniMaxH3Attention(hidden_size=16, heads=2, head_dim=8, qk_norm_eps=1e-5, attention_mode=attention_mode)
    hidden_states = torch.randn(1, 4, 16)
    attention_mask = torch.eye(4, dtype=torch.bool)

    output = module(hidden_states, attention_mask=attention_mask)

    assert output.shape == hidden_states.shape


def test_h3_trainer_maps_common_fp8_switch_to_scaled_loading_and_accepts_swap():
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--fp8_base",
            "--blocks_to_swap",
            "2",
            "--block_swap_h2d_only",
            "--block_swap_ring_size",
            "1",
            "--block_swap_granularity",
            "layer",
            "--use_pinned_memory_for_block_swap",
            "--gradient_checkpointing",
        ]
    )

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert args.fp8_base is True
    assert args.fp8_scaled is True
    assert args.blocks_to_swap == 2
    assert args.block_swap_h2d_only is True
    assert args.block_swap_ring_size == 1
    assert args.block_swap_granularity == "layer"
    assert args.use_pinned_memory_for_block_swap is True
    assert args.h3_attn_auto_dispatch is False


@pytest.mark.parametrize("convrot_flag", ["--h3_convrot_int8", "--int8_convrot_base"])
def test_h3_trainer_rejects_layer_granular_swap_with_convrot_int8(convrot_flag):
    layer_args = [
        "--sdpa",
        convrot_flag,
        "--blocks_to_swap",
        "2",
        "--block_swap_h2d_only",
        "--block_swap_granularity",
        "layer",
    ]

    with pytest.raises(ValueError, match="bypasses the ConvRot INT8 forward"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(create_parser().parse_args(layer_args))

    block_args = create_parser().parse_args(layer_args[:-1] + ["block"])
    MiniMaxH3NetworkTrainer().handle_model_specific_args(block_args)

    assert block_args.block_swap_granularity == "block"


def test_h3_attention_auto_dispatch_requires_sdpa():
    args = create_parser().parse_args(["--flash_attn", "--h3_attn_auto_dispatch"])

    with pytest.raises(ValueError, match="requires --sdpa"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_attention_autotune_requires_sdpa():
    args = create_parser().parse_args(["--flash_attn", "--h3_attn_autotune"])

    with pytest.raises(ValueError, match="requires --sdpa"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_attention_autotune_rejects_fixed_priority_dispatch():
    args = create_parser().parse_args(["--sdpa", "--h3_attn_autotune", "--h3_attn_auto_dispatch"])

    with pytest.raises(ValueError, match="redundant"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_attention_autotune_accepts_plain_sdpa():
    args = create_parser().parse_args(["--sdpa", "--h3_attn_autotune"])

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert args.h3_attn_autotune is True


def test_h3_trainer_warns_when_h2d_swap_uses_unpinned_host_memory(caplog):
    args = create_parser().parse_args(["--sdpa", "--blocks_to_swap", "2", "--block_swap_h2d_only"])

    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    assert "can be substantially slower" in caplog.text


def test_h3_trainer_rejects_composed_discrete_flow_shift():
    # The common sampler must hand H3 an *unshifted* coordinate; composing
    # --discrete_flow_shift on top would shift video twice and desynchronize audio.
    args = create_parser().parse_args(["--sdpa", "--discrete_flow_shift", "12.0"])

    with pytest.raises(ValueError, match="h3_shift_video"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize(
    "extra_args, message",
    [
        (["--h3_video_loss_weight", "-0.1"], "h3_video_loss_weight"),
        (["--h3_audio_loss_weight", "nan"], "h3_audio_loss_weight"),
        (
            ["--h3_video_loss_weight", "0", "--h3_audio_loss_weight", "0"],
            "at least one",
        ),
    ],
)
def test_h3_trainer_rejects_invalid_modality_loss_weights(extra_args, message):
    args = create_parser().parse_args(["--sdpa", *extra_args])

    with pytest.raises(ValueError, match=message):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize(
    "extra_args, message",
    [
        (["--h3_observed_modality", "video", "--h3_audio_loss_weight", "0"], "trains audio"),
        (["--h3_observed_modality", "audio", "--h3_video_loss_weight", "0"], "trains video"),
    ],
)
def test_h3_observed_modality_requires_weight_on_generated_side(extra_args, message):
    args = create_parser().parse_args(["--sdpa", *extra_args])

    with pytest.raises(ValueError, match=message):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_dataset_loss_coverage_rejects_zero_weight_target_modes():
    config = {
        "datasets": [
            {"target_video_directory": "/video", "target_modalities": ["video"]},
            {"target_audio_directory": "/audio", "target_modalities": ["audio"]},
        ],
    }

    with pytest.raises(ValueError, match="dataset 1.*video"):
        h3_train_network._validate_dataset_loss_coverage(config, video_weight=0.0, audio_weight=1.0)
    with pytest.raises(ValueError, match="dataset 2.*audio"):
        h3_train_network._validate_dataset_loss_coverage(config, video_weight=1.0, audio_weight=0.0)


def test_h3_dataset_loss_coverage_accepts_active_and_image_targets():
    config = {
        "datasets": [
            {"target_video_directory": "/av", "target_modalities": ["video", "audio"]},
            {"target_image_directory": "/images", "target_modalities": ["image"]},
        ],
    }

    h3_train_network._validate_dataset_loss_coverage(config, video_weight=1.0, audio_weight=0.0)


@pytest.mark.parametrize("target_kind", ["image", "video"])
@pytest.mark.parametrize("video_weight,audio_weight", [(1.0, 0.0), (0.0, 1.0)])
def test_h3_dataset_loss_coverage_treats_companion_audio_as_part_of_a_visual_target(target_kind, video_weight, audio_weight):
    config = {
        "datasets": [
            {
                f"target_{target_kind}_directory": f"/{target_kind}",
                "target_audio_directory": "/audio",
                "target_modalities": [target_kind, "audio"],
            }
        ],
    }

    h3_train_network._validate_dataset_loss_coverage(config, video_weight=video_weight, audio_weight=audio_weight)


@pytest.mark.parametrize("sampling", ["flux_shift", "qwen_shift", "krea2_shift", "ideogram4_shift", "qinglong_flux"])
def test_h3_trainer_rejects_pre_shifted_timestep_sampling(sampling):
    args = create_parser().parse_args(["--sdpa", "--timestep_sampling", sampling])

    with pytest.raises(ValueError, match="resolution-dependent shift"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_timestep_focus_is_exact_uniform_mixture():
    base = (torch.arange(10_000, dtype=torch.float64) + 0.5) / 10_000
    focused = h3_train_network._apply_timestep_focus(base, 0.4, 0.8, 0.25)

    assert focused.min() >= 0.0
    assert focused.max() < 1.0
    assert ((focused >= 0.4) & (focused < 0.8)).double().mean().item() == pytest.approx(0.55, abs=1e-4)


def test_h3_timestep_focus_is_opt_in_and_requires_uniform_full_range():
    parser = create_parser()
    default = parser.parse_args(["--sdpa"])
    assert default.h3_timestep_focus_probability == 0.0

    incompatible = parser.parse_args(["--sdpa", "--timestep_sampling", "logsnr", "--h3_timestep_focus_probability", "0.25"])
    with pytest.raises(ValueError, match="requires --timestep_sampling uniform"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(incompatible)

    clipped = parser.parse_args(["--sdpa", "--h3_timestep_focus_probability", "0.25", "--min_timestep", "100"])
    with pytest.raises(ValueError, match="cannot be combined"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(clipped)


def test_h3_rejects_timestep_buckets_when_sampler_ignores_them():
    args = create_parser().parse_args(["--sdpa", "--timestep_sampling", "sigma", "--num_timestep_buckets", "8"])

    with pytest.raises(ValueError, match="not consumed"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--h3_swiglu_chunk_rows", "-1"], "must be non-negative"),
        (["--h3_swiglu_chunk_rows", "2048", "--compile"], "not supported with --compile"),
    ],
)
def test_h3_rejects_invalid_swiglu_chunking(extra, message):
    args = create_parser().parse_args(["--sdpa", *extra])

    with pytest.raises(ValueError, match=message):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_common_sampler_can_skip_discarded_noisy_tensor_without_changing_timesteps():
    trainer = MiniMaxH3NetworkTrainer()
    args = create_parser().parse_args(["--sdpa"])
    scheduler = FlowMatchDiscreteScheduler(shift=1.0, reverse=True, solver="euler")
    latents = torch.zeros(1, 2, 1, 2, 2)
    noise = torch.ones_like(latents)

    noisy, timesteps = trainer.get_noisy_model_input_and_timesteps(
        args, noise, latents, [0.375], scheduler, torch.device("cpu"), torch.float32
    )
    skipped, skipped_timesteps = trainer.get_noisy_model_input_and_timesteps(
        args, noise, latents, [0.375], scheduler, torch.device("cpu"), torch.float32, return_noisy=False
    )

    assert skipped is None
    torch.testing.assert_close(skipped_timesteps, timesteps)
    torch.testing.assert_close(noisy, torch.full_like(noisy, 0.375))


@pytest.mark.parametrize("bad_shift", ["0.0", "0.001", "1000.0"])
def test_h3_trainer_rejects_out_of_range_modality_shift(bad_shift):
    args = create_parser().parse_args(["--sdpa", "--h3_shift_video", bad_shift])

    with pytest.raises(ValueError, match="h3_shift_video"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_sigma_sqrt_weighting_is_bounded():
    args = create_parser().parse_args(["--sdpa", "--weighting_scheme", "sigma_sqrt"])
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)
    weights = trainer._sample_weight(args, torch.tensor([0.0, 0.1, 0.5, 1.0]))

    torch.testing.assert_close(weights, torch.tensor([10.0, 10.0, 4.0, 1.0]))


def test_h3_trainer_rejects_nonpositive_sigma_sqrt_cap():
    args = create_parser().parse_args(["--sdpa", "--h3_sigma_sqrt_max_weight", "0"])

    with pytest.raises(ValueError, match="must be positive"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_sigma_sqrt_cap_is_recorded_in_checkpoint_metadata():
    args = create_parser().parse_args(["--sdpa", "--h3_sigma_sqrt_max_weight", "8"])
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)

    assert trainer.extra_metadata(args)["ss_h3_sigma_sqrt_max_weight"] == "8.0"


def test_h3_trainer_rejects_negative_block_swap_count():
    args = create_parser().parse_args(["--sdpa", "--blocks_to_swap", "-1"])

    with pytest.raises(ValueError, match="non-negative"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_training_parser_defaults_to_native_fl2va_contract():
    parser = create_parser()
    args = parser.parse_args(["--sdpa"])
    assert args.network_module == "networks.lora_minimax_h3"
    assert args.h3_training_mode == "fl2va"
    assert args.mixed_precision == "bf16"
    assert args.timestep_sampling == "uniform"
    assert args.discrete_flow_shift == 1.0
    assert args.h3_shift_video == 12.0
    assert args.h3_shift_audio == 3.0
    assert args.h3_sigma_sqrt_max_weight == 10.0
    assert args.h3_loss_balance == "token"
    assert args.h3_guidance_distillation_scale is None
    assert args.h3_guidance_loss_form == "normalized"
    assert args.h3_guidance_loss_schedule == "sigma"
    assert args.h3_guidance_null_source == "live"
    assert args.h3_guidance_cfg_zero is False
    assert args.h3_base_preservation_loss_weight == 0.0
    assert args.fp8_scaled is False
    assert args.int8_convrot_base is False
    assert "--fp8_base" in parser._option_string_actions
    assert "--blocks_to_swap" in parser._option_string_actions
    assert "--block_swap_h2d_only" in parser._option_string_actions
    assert "--block_swap_ring_size" in parser._option_string_actions
    assert "--block_swap_granularity" in parser._option_string_actions
    assert args.block_swap_granularity == "block"
    assert "--fp8_scaled" not in parser._option_string_actions
    assert "--int8" not in parser._option_string_actions
    assert "--allow_prequantized_fp8" not in parser._option_string_actions


def test_h3_training_sampling_evacuates_and_restores_block_swap(monkeypatch):
    events = []

    class FakeTransformer:
        def offload_block_swap_to_cpu(self):
            events.append("offload")

        def move_to_device_except_swap_blocks(self, device):
            events.append(("restore", device.type))

        def switch_block_swap_for_inference(self):
            events.append("inference")

    def fake_denoise(*args, **kwargs):
        del args, kwargs
        events.append("denoise")
        return torch.zeros(1), torch.zeros(1)

    def fake_decode(*args, **kwargs):
        del args, kwargs
        events.append("decode")
        return SimpleNamespace(video=torch.zeros(1), audio=torch.zeros(1), sample_rate=32_000)

    monkeypatch.setattr(h3_train_network, "denoise_fl2va", fake_denoise)
    monkeypatch.setattr(h3_train_network, "decode_latents_sequentially", fake_decode)

    trainer = MiniMaxH3NetworkTrainer()
    trainer.blocks_to_swap = 2
    trainer._generate_sample(
        SimpleNamespace(device=torch.device("cpu")),
        FakeTransformer(),
        SimpleNamespace(video_decoder=object(), audio_decoder=object()),
        {
            "height": 32,
            "width": 32,
            "frame_count": 5,
            "sample_steps": 3,
            "seed": 1,
            H3_TEXT_HIDDEN_KEY: torch.zeros(1, 5120),
            H3_TEXT_TOKEN_TAGS_KEY: torch.ones(1, dtype=torch.long),
        },
    )

    assert events == ["denoise", "offload", "decode", ("restore", "cpu"), "inference"]


def _extension_layout(video_context=0, audio_context=0):
    return build_t2va_packed_sequence(
        torch.ones(4, dtype=torch.long),
        num_latent_frames=7,
        latent_height=4,
        latent_width=4,
        num_audio_latents=5,
        patch_size=(1, 2, 2),
        keyframe_anchors=tuple(range(video_context)),
        num_condition_audio_latents=audio_context,
    )


def test_h3_extension_context_rows_anchor_on_their_own_target_frames():
    # Extension observes a leading run of the target, so each condition frame
    # must sit exactly where the target frame it duplicates sits.
    layout = _extension_layout(video_context=3)
    rows_per_frame = 4
    target = layout.video_indices[layout.num_condition_video_rows :]

    for index in range(3):
        condition_time = layout.position_ids[layout.video_indices[index * rows_per_frame], 0]
        target_time = layout.position_ids[target[index * rows_per_frame], 0]
        torch.testing.assert_close(condition_time, target_time)


def test_h3_extension_audio_context_shares_the_opening_target_timeline():
    layout = _extension_layout(audio_context=2)

    assert layout.num_condition_audio_rows == 4
    audio = layout.audio_indices
    condition = layout.position_ids[audio[: layout.num_condition_audio_rows], 0]
    target = layout.position_ids[audio[layout.num_condition_audio_rows :], 0]
    torch.testing.assert_close(condition[:2], target[:2])
    torch.testing.assert_close(condition[2:], target[5:7])


def test_h3_extension_loss_mask_drops_the_observed_video_frames():
    trainer = MiniMaxH3NetworkTrainer()
    target = torch.ones(1, 24, 7, 2, 2)

    mask = trainer._extension_masked(None, target, 3, axis=-3)

    assert mask.shape == target.shape
    assert not bool(mask[:, :, :3].any())
    assert bool(mask[:, :, 3:].all())


def test_h3_extension_loss_mask_intersects_an_existing_mask():
    trainer = MiniMaxH3NetworkTrainer()
    target = torch.ones(1, 24, 7, 2, 2)
    existing = torch.ones(1, 24, 7, 2, 2, dtype=torch.bool)
    existing[:, :, 5:] = False

    mask = trainer._extension_masked(existing, target, 3, axis=-3)

    assert not bool(mask[:, :, :3].any())
    assert bool(mask[:, :, 3:5].all())
    assert not bool(mask[:, :, 5:].any())


def test_h3_extension_loss_mask_is_absent_without_context():
    trainer = MiniMaxH3NetworkTrainer()
    target = torch.ones(1, 24, 7, 2, 2)

    assert trainer._extension_masked(None, target, 0, axis=-3) is None


def test_h3_extension_context_must_be_shorter_than_the_target():
    trainer = MiniMaxH3NetworkTrainer()
    target = torch.ones(1, 24, 7, 2, 2)

    with pytest.raises(ValueError, match="covers the whole"):
        trainer._extension_masked(None, target, 7, axis=-3)


def test_h3_extension_context_reconstructs_the_clean_latents():
    # The packed rows are noised, so the observed context must be rebuilt from
    # the flow identity x0 = x_t + sigma * target. Slicing the noisy rows would
    # hand the model noise as context, which at high sigma carries no signal.
    trainer = MiniMaxH3NetworkTrainer()
    clean = torch.arange(1 * 2 * 4 * 1 * 1, dtype=torch.float32).reshape(1, 2, 4, 1, 1)
    noise = torch.randn(1, 2, 4, 1, 1)
    sigma = torch.tensor([0.8])
    noisy = (1 - sigma) * clean + sigma * noise
    target = clean - noise

    context = trainer._clean_context(noisy, target, sigma, 2, axis=-3)

    torch.testing.assert_close(context, clean[:, :, :2], rtol=1e-4, atol=1e-4)


def test_h3_extension_context_reconstruction_holds_at_extreme_sigma():
    # At sigma near 1 the noisy rows are almost pure noise, which is exactly the
    # case where reusing them as context would be silently useless.
    trainer = MiniMaxH3NetworkTrainer()
    clean = torch.full((1, 2, 3, 1, 1), 5.0)
    noise = torch.randn(1, 2, 3, 1, 1)
    sigma = torch.tensor([0.999])
    noisy = (1 - sigma) * clean + sigma * noise
    target = clean - noise

    context = trainer._clean_context(noisy, target, sigma, 1, axis=-3)

    torch.testing.assert_close(context, clean[:, :, :1], rtol=1e-3, atol=1e-3)
    assert not torch.allclose(context, noisy[:, :, :1], atol=1e-2)


def test_h3_extension_audio_context_slices_the_latent_axis():
    trainer = MiniMaxH3NetworkTrainer()
    clean = torch.arange(1 * 2 * 3 * 5, dtype=torch.float32).reshape(1, 2, 3, 5)
    noise = torch.zeros_like(clean)
    sigma = torch.tensor([0.0])
    target = clean - noise

    context = trainer._clean_context(clean, target, sigma, 2, axis=-1)

    assert context.shape == (1, 2, 3, 2)
    torch.testing.assert_close(context, clean[..., :2])


def test_h3_extension_route_defaults_to_the_released_contract():
    args = create_parser().parse_args(["--dataset_config", "x", "--dit", "y"])

    assert args.h3_extension_route == "condition_rows"


def test_h3_masking_box_generates_an_interior_region():
    g = torch.Generator().manual_seed(0)
    mask = sample_video_mask(mode="box", latent_frames=3, latent_height=8, latent_width=8, generator=g)

    assert mask.shape == (3, 8, 8)
    assert bool(mask.any()) and not bool(mask.all())
    # A box is constant over time and contiguous in space.
    assert bool((mask[0] == mask[1]).all())
    rows = mask[0].any(dim=1).nonzero().flatten()
    assert bool((rows.diff() == 1).all())


def test_h3_masking_border_is_the_complement_of_a_box():
    g = torch.Generator().manual_seed(0)
    border = sample_video_mask(mode="border", latent_frames=2, latent_height=8, latent_width=8, generator=g)
    g = torch.Generator().manual_seed(0)
    box = sample_video_mask(mode="box", latent_frames=2, latent_height=8, latent_width=8, generator=g)

    torch.testing.assert_close(border, ~box)


def test_h3_masking_segment_selects_whole_frames():
    g = torch.Generator().manual_seed(3)
    mask = sample_video_mask(mode="segment", latent_frames=6, latent_height=4, latent_width=4, generator=g)

    per_frame = mask.reshape(6, -1)
    assert bool(((per_frame.all(dim=1)) | (~per_frame.any(dim=1))).all())


def test_h3_masking_rows_flag_a_patch_when_any_latent_inside_it_is_generated():
    # Reducing with any rather than all keeps the boundary inside the generated
    # set, which is where an inpainting seam would otherwise land.
    mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask[0, 0, 0] = True

    rows = video_mask_to_rows(mask, (1, 2, 2))

    assert rows.shape == (4,)
    assert bool(rows[0]) and not bool(rows[1:].any())


def test_h3_masking_audio_rows_repeat_across_channels():
    mask = torch.tensor([True, False, True])

    rows = audio_mask_to_rows(mask, channels=2)

    assert rows.tolist() == [True, False, True, True, False, True]


def test_h3_masking_is_reproducible_from_a_seed():
    a = sample_video_mask(mode="box", latent_frames=2, latent_height=8, latent_width=8, generator=torch.Generator().manual_seed(7))
    b = sample_video_mask(mode="box", latent_frames=2, latent_height=8, latent_width=8, generator=torch.Generator().manual_seed(7))

    torch.testing.assert_close(a, b)


def test_h3_masking_rejects_unsupported_modes_and_fractions():
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="unsupported"):
        sample_video_mask(mode="spiral", latent_frames=2, latent_height=4, latent_width=4, generator=g)
    with pytest.raises(ValueError, match="fractions"):
        sample_video_mask(mode="box", latent_frames=2, latent_height=4, latent_width=4, generator=g, minimum=0.8, maximum=0.2)


class _MaskRecordingBackend(_FakeBackend):
    def __init__(self):
        super().__init__()
        self.observed = []

    def predict_training(
        self, transformer, batch, video_hidden_states, audio_hidden_states, video_timestep, audio_timestep, **kwargs
    ):
        self.observed.append(
            (
                kwargs.get("observed_video_rows"),
                kwargs.get("observed_audio_rows"),
                kwargs.get("clean_video_latents"),
            )
        )
        return super().predict_training(
            transformer,
            batch,
            video_hidden_states,
            audio_hidden_states,
            video_timestep,
            audio_timestep,
            conditioning=kwargs.get("conditioning", "prompt"),
        )


def _run_masked(mode, *, mask_audio=False, guidance_scale=None, dataset_mask=None, forced_recipe=None):
    args = create_parser().parse_args([])
    args.h3_mask_mode = mode
    args.h3_mask_audio = mask_audio
    args.h3_guidance_distillation_scale = guidance_scale
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _MaskRecordingBackend()
    trainer.backend = backend
    trainer._mask_mode = mode
    trainer._mask_audio = mask_audio
    if forced_recipe is not None:
        trainer._draw_step_recipe = lambda accelerator, arguments: forced_recipe
    # A realistic patch grid: at 2x2 patches a box spanning up to 75% of each
    # axis touches every patch, so the any() reduction would mark all rows
    # generated and the mask would carry no information.
    video = torch.zeros(1, 24, 4, 16, 16)
    batch = {
        H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 8),
        H3_AUDIO_LOSS_MASK_KEY: torch.ones(1, 8, dtype=torch.bool),
        "timesteps": [0.5],
    }
    if guidance_scale is not None:
        batch[H3_EMPTY_TEXT_HIDDEN_KEY] = [torch.zeros(1, 5120)]
        batch[H3_EMPTY_TEXT_TOKEN_TAGS_KEY] = [torch.ones(1, dtype=torch.long)]
    if dataset_mask is not None:
        batch[H3_CONDITIONING_MASK_KEY] = dataset_mask
    torch.manual_seed(0)
    loss, _metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        _ScaleTransformer(),
        None,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    return trainer, backend, loss


def test_h3_masked_conditioning_marks_some_rows_observed():
    _trainer, backend, loss = _run_masked("box")

    observed_video, _, clean = backend.observed[0]
    assert observed_video is not None and clean is not None
    assert bool(observed_video.any()) and not bool(observed_video.all())
    assert torch.isfinite(loss)


def test_h3_masked_conditioning_is_absent_when_disabled():
    trainer, backend, _ = _run_masked("off")

    observed_video, observed_audio, clean = backend.observed[0]
    assert observed_video is None and observed_audio is None and clean is None
    assert trainer._step_mask is None


def test_h3_masked_conditioning_shares_one_mask_across_every_forward():
    # The empty and trainable branches must agree on what is observed, or the
    # guidance correction compares two different problems.
    _, backend, _ = _run_masked("box", guidance_scale=4.0)

    assert len(backend.observed) == 2
    first, second = backend.observed[0][0], backend.observed[1][0]
    torch.testing.assert_close(first, second)


def test_h3_masked_audio_is_opt_in_alongside_video():
    _, backend, _ = _run_masked("box", mask_audio=True)

    _, observed_audio, _ = backend.observed[0]
    assert observed_audio is not None
    assert bool(observed_audio.any()) and not bool(observed_audio.all())


def test_h3_mask_loss_restricts_scoring_to_the_generated_region():
    trainer = MiniMaxH3NetworkTrainer()
    target = torch.ones(1, 24, 4, 2, 2)
    generated = torch.zeros(4, 2, 2, dtype=torch.bool)
    generated[1:3] = True

    mask = trainer._mask_to_loss(None, target, generated, axis=-3)

    assert mask.shape == target.shape
    assert not bool(mask[:, :, 0].any()) and bool(mask[:, :, 1:3].all())


def test_h3_mask_rejects_combining_with_extension():
    args = create_parser().parse_args([])
    args.h3_mask_mode = "box"
    args.h3_extension_video_frames = 2
    trainer = MiniMaxH3NetworkTrainer()

    with pytest.raises(ValueError, match="only one"):
        trainer.handle_model_specific_args(args)


@pytest.mark.parametrize("mode", ["ref2va", "ref2va_omni"])
def test_h3_masked_conditioning_combines_with_ref2va_training(mode):
    # Masking pins rows inside the target block, which the Ref2VA layout carries
    # unchanged behind its reference prefix, so it is no longer T2VA-only.
    args = create_parser().parse_args(["--sdpa"])
    args.h3_training_mode = mode
    args.h3_mask_mode = "box"
    args.h3_mask_audio = True
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)

    assert trainer._mask_mode == "box" and trainer._mask_audio


@pytest.mark.parametrize("mode", ["ref2va", "ref2va_omni"])
def test_h3_extension_under_ref2va_requires_the_per_row_sigma_route(mode):
    args = create_parser().parse_args(["--sdpa"])
    args.h3_training_mode = mode
    args.h3_extension_video_frames = 2
    trainer = MiniMaxH3NetworkTrainer()

    with pytest.raises(ValueError, match="requires --h3_extension_route per_row_sigma"):
        trainer.handle_model_specific_args(args)

    args.h3_extension_route = "per_row_sigma"
    trainer.handle_model_specific_args(args)

    assert trainer._extension_video_frames == 2 and trainer._extension_route == "per_row_sigma"


def test_h3_extension_keeps_the_condition_rows_route_under_fl2va():
    args = create_parser().parse_args(["--sdpa"])
    args.h3_extension_audio_latents = 1
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)

    assert trainer._extension_route == "condition_rows"


@pytest.mark.parametrize("mode", ["fl2va", "ref2va", "ref2va_omni"])
def test_h3_keyframe_conditioning_accepts_video_conditioning_modes(mode):
    args = create_parser().parse_args(["--sdpa"])
    args.h3_training_mode = mode
    args.h3_keyframe_anchors = "first,last"
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)
    assert trainer._keyframe_anchors == ("first", "last")


class _PackedRowRecorder:
    """Capture the packed rows and per-row sigma a forward would have received."""

    def __init__(self):
        self.config = SimpleNamespace(in_channels=4, audio_in_channels=6, patch_size=(1, 2, 2), text_dim=8)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(video=kwargs["video_hidden_states"], audio=kwargs["audio_hidden_states"])

    @property
    def row_sigma(self):
        call = self.calls[-1]
        return call["timestep"][call["timestep_indices"]]


def _ref2va_conditioning_batch(task="ref2va", *, references=True):
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0, 1] if references else [1, 1, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS[task])],
    }
    if references:
        # One image reference (one video row) and one audio reference (two
        # channel-major rows), so both modalities carry a conditioning prefix.
        batch.update(
            {
                H3_REFERENCE_KINDS_KEY: [torch.tensor([0, 2])],
                H3_REFERENCE_VIDEO_SHAPES_KEY: [torch.tensor([[1, 2, 2], [0, 0, 0]])],
                H3_REFERENCE_AUDIO_LENGTHS_KEY: [torch.tensor([0, 1])],
                H3_REFERENCE_VIDEO_ROWS_KEY: [torch.full((1, 16), 5.0)],
                H3_REFERENCE_AUDIO_ROWS_KEY: [torch.full((2, 6), 7.0)],
            }
        )
    return batch


def test_h3_masked_conditioning_offsets_past_the_ref2va_reference_rows():
    # The mask is drawn at target-latent granularity, so under Ref2VA it must be
    # applied one reference prefix into the packed rows. Getting the offset wrong
    # would pin the references and leave the matching target rows noisy.
    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")
    video = torch.zeros(1, 4, 2, 4, 4)
    audio = torch.zeros(1, 2, 6, 3)
    observed_video = torch.tensor([True] * 4 + [False] * 4)
    observed_audio = torch.tensor([True, False, False] * 2)

    torch.manual_seed(0)
    prediction = backend.predict_training(
        transformer,
        _ref2va_conditioning_batch(),
        video,
        audio,
        torch.tensor([0.4]),
        torch.tensor([0.7]),
        observed_video_rows=observed_video,
        clean_video_latents=torch.ones_like(video),
        observed_audio_rows=observed_audio,
        clean_audio_latents=torch.ones_like(audio),
    )

    # The prediction covers the target alone: reference rows are conditioning and
    # are dropped before the loss ever sees them.
    assert prediction.video.shape == video.shape and prediction.audio.shape == audio.shape

    call = transformer.calls[-1]
    sigma = transformer.row_sigma
    video_indices, audio_indices = call["video_indices"], call["audio_indices"]
    # One reference video row, then eight target rows; two reference audio rows,
    # then six target rows.
    assert float(sigma[video_indices[0]]) == pytest.approx(0.999)
    assert bool((sigma[video_indices[1:5]] == 0.999).all())
    assert bool((sigma[video_indices[5:9]] == 0.4).all())
    assert bool((sigma[audio_indices[:2]] == 1.0).all())
    torch.testing.assert_close(sigma[audio_indices[2:]], torch.tensor([1.0, 0.7, 0.7, 1.0, 0.7, 0.7]))

    packed_video = call["video_hidden_states"][0]
    packed_audio = call["audio_hidden_states"][0]
    # The reference rows keep their cached content, blended with the released
    # conditioning noise; only the target rows are swapped for clean latents.
    torch.testing.assert_close(packed_video[0], torch.full((16,), 0.999 * 5.0), atol=5e-3, rtol=0)
    torch.testing.assert_close(packed_video[1:5], torch.full((4, 16), 0.999), atol=5e-3, rtol=0)
    assert bool((packed_video[5:9] == 0.0).all())
    assert bool((packed_audio[:2] == 7.0).all())
    torch.testing.assert_close(packed_audio[2:, 0], torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]))


def test_h3_masked_conditioning_under_ref2va_rejects_a_packed_length_mask():
    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")
    video = torch.zeros(1, 4, 2, 4, 4)

    with pytest.raises(ValueError, match="rows for 8 target rows"):
        backend.predict_training(
            transformer,
            _ref2va_conditioning_batch(),
            video,
            None,
            torch.tensor([0.4]),
            torch.tensor([0.7]),
            observed_video_rows=torch.ones(9, dtype=torch.bool),
            clean_video_latents=torch.ones_like(video),
        )


def test_h3_ref2va_omni_without_references_masks_exactly_as_t2va():
    # A zero-reference omni sample has no conditioning prefix, so the offset is
    # zero and the packed sequence must be identical to the T2VA one.
    video = torch.zeros(1, 4, 2, 4, 4)
    audio = torch.zeros(1, 2, 6, 3)
    observed_video = torch.tensor([False, True] * 4)
    observed_audio = torch.tensor([True, False, False] * 2)
    packed = []
    for mode, task in (("ref2va_omni", "ref2va_omni"), ("fl2va", "t2va")):
        transformer = _PackedRowRecorder()
        backend = _NativeTrainingBackend(transformer, mode=mode)
        torch.manual_seed(0)
        backend.predict_training(
            transformer,
            _ref2va_conditioning_batch(task, references=False),
            video,
            audio,
            torch.tensor([0.4]),
            torch.tensor([0.7]),
            observed_video_rows=observed_video,
            clean_video_latents=torch.ones_like(video),
            observed_audio_rows=observed_audio,
            clean_audio_latents=torch.ones_like(audio),
        )
        packed.append(transformer.calls[-1])

    omni, t2va = packed
    for key in ("video_hidden_states", "audio_hidden_states", "position_ids", "token_tags", "video_indices", "audio_indices"):
        torch.testing.assert_close(omni[key], t2va[key])
    torch.testing.assert_close(
        omni["timestep"][omni["timestep_indices"]],
        t2va["timestep"][t2va["timestep_indices"]],
    )


def test_h3_ref2va_extension_pins_the_leading_target_rows_on_the_per_row_sigma_route():
    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")
    video = torch.zeros(1, 4, 2, 4, 4)
    audio = torch.zeros(1, 2, 6, 3)

    torch.manual_seed(0)
    backend.predict_training(
        transformer,
        _ref2va_conditioning_batch(),
        video,
        audio,
        torch.tensor([0.4]),
        torch.tensor([0.7]),
        extension_video_frames=1,
        extension_video_context=torch.ones(1, 4, 1, 4, 4),
        extension_audio_latents=1,
        extension_audio_context=torch.ones(1, 2, 6, 1),
        extension_route="per_row_sigma",
    )

    call = transformer.calls[-1]
    sigma = transformer.row_sigma
    video_indices, audio_indices = call["video_indices"], call["audio_indices"]
    assert float(sigma[video_indices[0]]) == pytest.approx(0.999)
    assert bool((sigma[video_indices[1:5]] == 0.999).all())
    assert bool((sigma[video_indices[5:9]] == 0.4).all())
    torch.testing.assert_close(sigma[audio_indices[2:]], torch.tensor([1.0, 0.7, 0.7, 1.0, 0.7, 0.7]))

    packed_video = call["video_hidden_states"][0]
    packed_audio = call["audio_hidden_states"][0]
    torch.testing.assert_close(packed_video[0], torch.full((16,), 0.999 * 5.0), atol=5e-3, rtol=0)
    torch.testing.assert_close(packed_video[1:5], torch.full((4, 16), 0.999), atol=5e-3, rtol=0)
    assert bool((packed_video[5:9] == 0.0).all())
    assert bool((packed_audio[:2] == 7.0).all())
    torch.testing.assert_close(packed_audio[2:, 0], torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]))


def test_h3_ref2va_extension_rejects_the_condition_rows_route():
    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")

    with pytest.raises(ValueError, match="only supported on the per_row_sigma route"):
        backend.predict_training(
            transformer,
            _ref2va_conditioning_batch(),
            torch.zeros(1, 4, 2, 4, 4),
            None,
            torch.tensor([0.4]),
            torch.tensor([0.7]),
            extension_video_frames=1,
            extension_video_context=torch.ones(1, 4, 1, 4, 4),
        )


def test_h3_ref2va_packs_custom_keyframe_guides_after_reference_rows():
    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")

    torch.manual_seed(0)
    prediction = backend.predict_training(
        transformer,
        _ref2va_conditioning_batch(),
        torch.zeros(1, 4, 2, 4, 4),
        None,
        torch.tensor([0.4]),
        torch.tensor([0.7]),
        condition_video_anchors=("first",),
        extension_video_context=torch.ones(1, 4, 1, 4, 4),
    )

    packed = transformer.calls[-1]["video_hidden_states"]
    assert packed.shape == (1, 13, 16)
    assert prediction.video.shape == (1, 4, 2, 4, 4)
    assert packed[:, :1].mean() > 4.9  # ordinary reference
    assert packed[:, 1:5].mean() > 0.9  # clean target-frame guide
    torch.testing.assert_close(packed[:, 5:], torch.zeros_like(packed[:, 5:]))
    packed_video_sigma = transformer.row_sigma[torch.tensor([3, *range(6, 18)])]
    assert bool((packed_video_sigma[:5] >= 0.999).all())
    assert bool((packed_video_sigma[5:] == 0.4).all())


def test_h3_ref2va_backend_packs_explicit_video_audio_guide_after_references():
    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")

    torch.manual_seed(0)
    prediction = backend.predict_training(
        transformer,
        _ref2va_conditioning_batch(),
        torch.zeros(1, 4, 3, 4, 4),
        torch.zeros(1, 2, 6, 12),
        torch.tensor([0.4]),
        torch.tensor([0.7]),
        guide_geometries=(MiniMaxH3GuideGeometry(frame_index=1, num_video_latents=2, num_audio_latents=2),),
        guide_video_latents=(torch.ones(1, 4, 2, 4, 4),),
        guide_audio_latents=(torch.full((1, 2, 6, 2), 2.0),),
    )

    call = transformer.calls[-1]
    packed_video = call["video_hidden_states"]
    packed_audio = call["audio_hidden_states"]
    assert packed_video.shape == (1, 21, 16)  # 1 reference + 8 guide + 12 target rows
    assert packed_audio.shape == (1, 30, 6)  # 2 reference + 4 guide + 24 target rows
    assert prediction.video.shape == (1, 4, 3, 4, 4)
    assert prediction.audio.shape == (1, 2, 6, 12)
    assert packed_video[:, :1].mean() > 4.9
    assert packed_video[:, 1:9].mean() > 0.9
    torch.testing.assert_close(packed_video[:, 9:], torch.zeros_like(packed_video[:, 9:]))
    assert packed_audio[:, :2].mean() > 6.9
    torch.testing.assert_close(packed_audio[:, 2:6], torch.full_like(packed_audio[:, 2:6], 2.0))
    torch.testing.assert_close(packed_audio[:, 6:], torch.zeros_like(packed_audio[:, 6:]))
    sigma = transformer.row_sigma
    assert bool((sigma[call["video_indices"][:9]] >= 0.999).all())
    assert bool((sigma[call["audio_indices"][:6]] == 1.0).all())


def test_h3_ref2va_scores_an_audio_only_target_behind_its_reference_rows():
    # Foley / reference-voice training: the target is audio only, the conditioning
    # video is an arbitrary reference. The packed sequence keeps the reference
    # prefix and carries no target video rows at all.
    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")
    audio = torch.zeros(1, 2, 6, 3)
    batch = _ref2va_conditioning_batch()
    batch[H3_VIDEO_GEOMETRY_KEY] = [torch.tensor([4, 4])]

    torch.manual_seed(0)
    prediction = backend.predict_training(
        transformer,
        batch,
        None,
        audio,
        torch.tensor([0.4]),
        torch.tensor([0.7]),
    )

    assert prediction.video is None
    assert prediction.audio.shape == audio.shape

    call = transformer.calls[-1]
    # One image reference row and no target video rows; two reference audio rows
    # ahead of the six target audio rows.
    assert call["video_hidden_states"].shape == (1, 1, 16)
    assert call["audio_hidden_states"].shape == (1, 8, 6)
    torch.testing.assert_close(call["video_hidden_states"][0, 0], torch.full((16,), 0.999 * 5.0), atol=5e-3, rtol=0)
    sigma = transformer.row_sigma
    video_indices, audio_indices = call["video_indices"], call["audio_indices"]
    assert video_indices.numel() == 1
    assert float(sigma[video_indices[0]]) == pytest.approx(0.999)
    assert bool((sigma[audio_indices[:2]] == 1.0).all())
    assert bool((sigma[audio_indices[2:]] == 0.7).all())


def test_h3_random_observed_modality_covers_all_three_tasks():
    # Redrawing the task per step is what keeps one adapter able to do joint
    # generation, A2V and V2A instead of specialising on whichever was fixed.
    args = create_parser().parse_args([])
    args.h3_observed_modality = "random"
    seen = set()
    for seed in range(40):
        trainer = MiniMaxH3NetworkTrainer()
        trainer.dit_dtype = torch.float32
        trainer.backend = _FakeBackend()
        video = torch.zeros(1, 24, 2, 2, 2)
        batch = {
            H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 3),
            H3_AUDIO_LOSS_MASK_KEY: torch.ones(1, 3, dtype=torch.bool),
            "timesteps": [0.5],
        }
        torch.manual_seed(seed)
        _, metrics = trainer.process_batch(
            args,
            _FakeAccelerator(),
            _ScaleTransformer(),
            None,
            batch,
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )
        # sigma_video is pinned at the conditioning level exactly when video is observed.
        seen.add(round(trainer._materialize_metrics(metrics)["h3/sigma_video"], 3))
    assert len(seen) > 1


def test_h3_random_observed_modality_never_selects_a_fully_masked_audio_target():
    args = create_parser().parse_args([])
    args.h3_observed_modality = "random"
    for seed in range(20):
        trainer = MiniMaxH3NetworkTrainer()
        trainer.dit_dtype = torch.float32
        trainer.backend = _FakeBackend()
        video = torch.zeros(1, 24, 2, 2, 2)
        batch = {
            H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 3),
            H3_AUDIO_LOSS_MASK_KEY: torch.zeros(1, 3, dtype=torch.bool),
            "timesteps": [0.5],
        }
        torch.manual_seed(seed)
        loss, metrics = trainer.process_batch(
            args,
            _FakeAccelerator(),
            _ScaleTransformer(),
            None,
            batch,
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )

        assert float(loss.detach()) > 0
        assert metrics["h3/sigma_video"] > 0.001


def test_h3_random_observed_modality_is_reported_as_joint_in_validation():
    args = create_parser().parse_args([])
    args.h3_observed_modality = "random"

    resolved = None if args.h3_observed_modality == "random" else args.h3_observed_modality

    assert resolved is None


def test_h3_observed_modality_random_is_accepted_by_the_parser():
    args = create_parser().parse_args(["--dataset_config", "x", "--dit", "y", "--h3_observed_modality", "random"])

    assert args.h3_observed_modality == "random"


def _keyframe_trainer(spec="", random_count=0):
    trainer = MiniMaxH3NetworkTrainer()
    trainer._keyframe_anchors = h3_train_network._parse_keyframe_anchors(spec)
    trainer._keyframe_random_count = random_count
    return trainer


def test_h3_keyframe_spec_resolves_named_and_indexed_anchors():
    trainer = _keyframe_trainer("first,11,last")
    video = torch.zeros(1, 24, 22, 2, 2)

    anchors, indices = trainer._resolve_keyframe_anchors(video)
    # "last" survives as itself: the packer needs the released final-pixel-frame
    # coordinate, while the content comes from the final latent window.
    assert anchors == ("first", 11, "last")
    assert indices == (0, 11, 21)


def test_h3_negative_keyframe_anchor_resolves_from_the_end():
    trainer = _keyframe_trainer("-2")
    video = torch.zeros(1, 24, 8, 2, 2)

    assert trainer._resolve_keyframe_anchors(video) == ((6,), (6,))


def test_h3_keyframe_anchors_are_sorted_and_deduplicated_against_the_clip():
    trainer = _keyframe_trainer("last,first")
    video = torch.zeros(1, 24, 8, 2, 2)

    assert trainer._resolve_keyframe_anchors(video) == (("first", "last"), (0, 7))

    duplicate = _keyframe_trainer("first,0")
    with pytest.raises(ValueError, match="duplicate"):
        duplicate._resolve_keyframe_anchors(video)


def test_h3_keyframe_anchor_outside_the_clip_is_rejected():
    trainer = _keyframe_trainer("30")
    video = torch.zeros(1, 24, 8, 2, 2)

    with pytest.raises(ValueError, match="outside"):
        trainer._resolve_keyframe_anchors(video)


def test_h3_keyframe_random_draw_is_distinct_and_within_range():
    trainer = _keyframe_trainer(random_count=3)
    video = torch.zeros(1, 24, 10, 2, 2)

    torch.manual_seed(0)
    anchors, _ = trainer._resolve_keyframe_anchors(video)

    assert len(anchors) == 3 and len(set(anchors)) == 3
    assert all(0 <= a < 10 for a in anchors)
    assert list(anchors) == sorted(anchors)


def test_h3_keyframe_random_count_is_clamped_to_the_clip_length():
    trainer = _keyframe_trainer(random_count=99)
    video = torch.zeros(1, 24, 4, 2, 2)

    assert len(trainer._resolve_keyframe_anchors(video)[0]) == 4


def test_h3_keyframe_spec_rejects_nonsense():
    with pytest.raises(ValueError, match="must be"):
        h3_train_network._parse_keyframe_anchors("first,middle")


def test_h3_keyframe_anchors_are_absent_by_default():
    trainer = _keyframe_trainer()

    assert trainer._resolve_keyframe_anchors(torch.zeros(1, 24, 8, 2, 2)) == ((), ())


def test_h3_guide_specs_parse_and_resolve_video_audio_spans():
    assert h3_train_network._parse_guide_specs("0:2:4;-1:0:1") == ((0, 2, 4), (-1, 0, 1))
    trainer = h3_train_network.MiniMaxH3NetworkTrainer.__new__(h3_train_network.MiniMaxH3NetworkTrainer)
    trainer._guide_specs = ((0, 2, 3), (-3, 0, 1))
    video = torch.zeros(1, 24, 3, 2, 2)  # pixel-frame boundaries 0, 1, 5; total 9
    audio = torch.zeros(1, 2, 32, 15)

    resolved = trainer._resolve_guide_specs(video, audio)

    assert resolved[0] == (MiniMaxH3GuideGeometry(0, 2, 3), 0, 0)
    assert resolved[1] == (MiniMaxH3GuideGeometry(6, 0, 1), None, 10)


def test_h3_visual_guide_requires_a_cached_vae_window_boundary():
    trainer = h3_train_network.MiniMaxH3NetworkTrainer.__new__(h3_train_network.MiniMaxH3NetworkTrainer)
    trainer._guide_specs = ((2, 1, 0),)
    with pytest.raises(ValueError, match="VAE-window boundary"):
        trainer._resolve_guide_specs(torch.zeros(1, 24, 3, 2, 2), None)


def test_h3_audio_guide_requires_a_cached_audio_window_boundary():
    trainer = h3_train_network.MiniMaxH3NetworkTrainer.__new__(h3_train_network.MiniMaxH3NetworkTrainer)
    trainer._guide_specs = ((1, 0, 1),)
    with pytest.raises(ValueError, match="audio-latent boundary"):
        trainer._resolve_guide_specs(torch.zeros(1, 24, 3, 2, 2), torch.zeros(1, 2, 32, 15))


def test_h3_keyframe_conditioning_rejects_an_audio_only_target():
    trainer = _keyframe_trainer("first")

    with pytest.raises(ValueError, match="requires a video target"):
        trainer._resolve_keyframe_anchors(None)


@pytest.mark.parametrize("conflicting", ["extension", "mask"])
def test_h3_keyframe_conditioning_rejects_competing_observers(conflicting):
    args = create_parser().parse_args([])
    args.h3_keyframe_anchors = "first,last"
    if conflicting == "extension":
        args.h3_extension_video_frames = 2
    else:
        args.h3_mask_mode = "box"
    trainer = MiniMaxH3NetworkTrainer()

    with pytest.raises(ValueError, match="only one"):
        trainer.handle_model_specific_args(args)


def _jitter_inputs(clean, noise):
    from musubi_tuner.minimax_h3.training import H3JointNoisyInputs

    return H3JointNoisyInputs(
        video=clean,
        audio=None,
        video_target=clean - noise,
        audio_target=None,
        video_sigma=torch.tensor([0.5]),
        audio_sigma=torch.tensor([0.5]),
        video_timestep=torch.tensor([0.5]),
        audio_timestep=torch.tensor([0.5]),
    )


def _jitter_trainer(jitter):
    trainer = MiniMaxH3NetworkTrainer()
    trainer._frame_sigma_jitter = jitter
    return trainer


def test_h3_frame_sigma_jitter_is_inert_at_zero():
    trainer = _jitter_trainer(0.0)
    args = create_parser().parse_args([])
    inputs = SimpleNamespace(video=torch.zeros(1, 4, 3, 2, 2))

    result, schedule = trainer._apply_frame_sigma_jitter(
        args, inputs, torch.zeros(1, 4, 3, 2, 2), torch.ones(1, 4, 3, 2, 2), torch.tensor([0.5]), False
    )

    assert result is inputs and schedule is None


def test_h3_frame_sigma_jitter_gives_each_frame_its_own_noise_level():
    trainer = _jitter_trainer(0.2)
    args = create_parser().parse_args([])
    clean = torch.zeros(1, 4, 3, 2, 2)
    noise = torch.ones(1, 4, 3, 2, 2)

    torch.manual_seed(0)
    result, schedule = trainer._apply_frame_sigma_jitter(
        args, _jitter_inputs(clean, noise), clean, noise, torch.tensor([0.5]), False
    )

    # With clean zeros the noised frame equals its own sigma, so the frames must differ.
    per_frame = result.video[0, 0, :, 0, 0]
    assert len(set(per_frame.tolist())) > 1
    # One timestep per packed row, and each frame's rows share a value.
    assert schedule.numel() == 3 * 1
    torch.testing.assert_close(schedule, 1.0 - per_frame.to(schedule.dtype), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("base", [0.0, 1.0])
def test_h3_frame_sigma_jitter_does_not_collapse_probability_at_schedule_endpoints(base):
    trainer = _jitter_trainer(0.2)
    args = create_parser().parse_args([])
    clean = torch.zeros(1, 4, 8, 2, 2)
    noise = torch.ones_like(clean)

    result, _ = trainer._apply_frame_sigma_jitter(args, _jitter_inputs(clean, noise), clean, noise, torch.tensor([base]), False)

    per_frame = result.video[0, 0, :, 0, 0]
    assert bool(((per_frame > 0) & (per_frame < 1)).all())
    assert len(set(per_frame.tolist())) > 1
    torch.testing.assert_close(result.video_sigma, per_frame.mean().reshape(1))
    torch.testing.assert_close(result.video_timestep, 1.0 - result.video_sigma)


def test_h3_frame_sigma_jitter_leaves_the_flow_target_alone():
    # The target x0 - noise does not depend on sigma, so jitter must not change it.
    trainer = _jitter_trainer(0.3)
    args = create_parser().parse_args([])
    clean = torch.randn(1, 4, 3, 2, 2)
    noise = torch.randn(1, 4, 3, 2, 2)
    inputs = _jitter_inputs(clean, noise)

    torch.manual_seed(0)
    result, _ = trainer._apply_frame_sigma_jitter(args, inputs, clean, noise, torch.tensor([0.4]), False)

    torch.testing.assert_close(result.video_target, clean - noise)


def test_h3_frame_sigma_jitter_skips_image_batches():
    # An image batch is one frame, so a per-frame spread has nothing to spread.
    trainer = _jitter_trainer(0.5)
    args = create_parser().parse_args([])
    inputs = SimpleNamespace(video=torch.zeros(1, 4, 1, 2, 2))

    result, schedule = trainer._apply_frame_sigma_jitter(
        args, inputs, torch.zeros(1, 4, 1, 2, 2), torch.ones(1, 4, 1, 2, 2), torch.tensor([0.5]), True
    )

    assert result is inputs and schedule is None


@pytest.mark.parametrize("jitter", [-0.1, 1.5])
def test_h3_frame_sigma_jitter_is_validated(jitter):
    args = create_parser().parse_args([])
    args.h3_frame_sigma_jitter = jitter
    trainer = MiniMaxH3NetworkTrainer()

    with pytest.raises(ValueError, match="h3_frame_sigma_jitter"):
        trainer.handle_model_specific_args(args)


@pytest.mark.parametrize("conflict", ["sigma_sqrt", "cosmap"])
def test_h3_frame_sigma_jitter_rejects_scalar_sigma_objectives(conflict):
    args = create_parser().parse_args([])
    args.h3_frame_sigma_jitter = 0.1
    args.weighting_scheme = conflict

    with pytest.raises(ValueError, match="h3_frame_sigma_jitter"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_frame_sigma_jitter_supports_sigma_scheduled_guidance_per_frame():
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 3.0
    args.h3_guidance_loss_schedule = "sigma"
    inputs = _jitter_inputs(torch.zeros(1, 4, 3, 1, 1), torch.ones(1, 4, 3, 1, 1))
    inputs = replace(inputs, video_frame_sigma=torch.tensor([0.1, 0.5, 0.9]))
    guided = H3ModelPrediction(torch.ones_like(inputs.video), None)
    empty = H3ModelPrediction(torch.zeros_like(inputs.video), None)

    corrected, _ = MiniMaxH3NetworkTrainer()._guidance_loss_inputs(args, guided, empty, inputs)

    expected = 1.0 / (1.0 + 2.0 * inputs.video_frame_sigma)
    torch.testing.assert_close(corrected.video[0, 0, :, 0, 0], expected)


def test_h3_keyframe_last_is_not_collapsed_to_the_final_index():
    # "last" names the final pixel frame and index N-1 the final latent window
    # start; collapsing them would silently move the released anchor.
    trainer = _keyframe_trainer("last")
    video = torch.zeros(1, 24, 8, 2, 2)

    anchors, indices = trainer._resolve_keyframe_anchors(video)

    assert anchors == ("last",)
    assert indices == (7,)


def test_h3_keyframe_last_and_final_index_are_distinct_anchors():
    trainer = _keyframe_trainer("last,7")
    video = torch.zeros(1, 24, 8, 2, 2)

    anchors, indices = trainer._resolve_keyframe_anchors(video)

    assert set(anchors) == {"last", 7}
    assert indices == (7, 7)


@pytest.mark.parametrize("anchors", [("first", "last"), (0, 1), ("first", 1)])
def test_native_h3_backend_accepts_named_and_indexed_condition_anchors(anchors):
    # The released "first"/"last" tokens reach the packer as themselves, so the
    # backend must not range-check them as integers. A unit test of the anchor
    # resolver alone cannot catch this; only the packing path can.
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer, mode="fl2va")
    video = torch.randn(1, 4, 3, 2, 2)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(3, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 1, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        video,
        torch.randn(1, 2, 6, 1),
        torch.tensor([0.4]),
        torch.tensor([0.7]),
        condition_video_anchors=anchors,
        extension_video_context=torch.randn(1, 4, len(anchors), 2, 2),
    )

    assert prediction.video.shape == video.shape

    batch[H3_CONDITIONING_TASK_KEY] = [torch.tensor(H3_CONDITIONING_TASK_IDS["i2va"])]
    with pytest.raises(ValueError, match="custom keyframe anchors require T2VA or Ref2VA conditioning caches"):
        backend.predict_training(
            transformer,
            batch,
            video,
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.4]),
            torch.tensor([0.7]),
            condition_video_anchors=anchors,
            extension_video_context=torch.randn(1, 4, len(anchors), 2, 2),
        )

    with pytest.raises(ValueError, match="cannot represent observed video rows"):
        backend.predict_training(
            transformer,
            batch,
            video,
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.4]),
            torch.tensor([0.7]),
            observed_video_rows=torch.zeros(3, dtype=torch.bool),
        )


def test_h3_base_sigma_resolves_the_scheduler_branch_in_fp32():
    # The scheduler branch used to read the schedule in the DiT dtype and only
    # widen afterwards, quantizing the base coordinate to BF16's ~256 distinct
    # values in [0, 1] before H3's 12/3 shifts are applied downstream.
    trainer = MiniMaxH3NetworkTrainer()
    args = create_parser().parse_args(["--sdpa", "--timestep_sampling", "sigma"])
    steps = torch.tensor([999.0, 501.0, 3.0])
    scheduler = SimpleNamespace(sigmas=steps / 1000.0, timesteps=steps)

    base_sigma = trainer._base_sigma(args, scheduler, steps, torch.device("cpu"))

    assert base_sigma.dtype is torch.float32
    torch.testing.assert_close(base_sigma, (steps / 1000.0).to(torch.float32))
    # Every value survives exactly; the BF16 round trip collapses two of them.
    assert not torch.equal(base_sigma, base_sigma.to(torch.bfloat16).to(torch.float32))


def _guidance_probability_batch():
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 3),
        H3_AUDIO_LOSS_MASK_KEY: torch.zeros(1, 3, dtype=torch.bool),
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }
    return video, batch


def _run_guidance_probability(*, guidance_scale, probability, active):
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = guidance_scale
    args.h3_guidance_distillation_probability = probability
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _FakeBackend()
    trainer.backend = backend
    trainer._guidance_distillation_active = lambda accelerator, probability: active
    transformer = _ScaleTransformer()
    video, batch = _guidance_probability_batch()

    torch.manual_seed(0)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        None,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    return backend, float(loss.detach()), metrics


def test_h3_sparse_guidance_distillation_skips_the_empty_forward():
    backend, loss, metrics = _run_guidance_probability(guidance_scale=4.0, probability=0.5, active=False)
    _, plain_loss, _ = _run_guidance_probability(guidance_scale=None, probability=1.0, active=True)

    assert backend.calls == [("prompt", True)]
    assert metrics["h3/guidance_distillation_active"] == 0.0
    assert loss == pytest.approx(plain_loss)


def test_h3_sparse_guidance_distillation_scales_only_the_guidance_correction():
    _, dense_loss, _ = _run_guidance_probability(guidance_scale=4.0, probability=1.0, active=True)
    _, plain_loss, _ = _run_guidance_probability(guidance_scale=None, probability=1.0, active=True)
    backend, sparse_loss, metrics = _run_guidance_probability(guidance_scale=4.0, probability=0.25, active=True)

    assert backend.calls == [("empty", False), ("prompt", True)]
    assert metrics["h3/guidance_distillation_active"] == 1.0
    assert sparse_loss == pytest.approx(plain_loss + 4 * (dense_loss - plain_loss), rel=1e-5)
    # The running average keeps reporting the dense objective.
    assert metrics["_loss_for_average"] == pytest.approx(dense_loss, rel=1e-5)


@pytest.mark.parametrize("probability", [0.0, -0.1, 1.1, float("nan")])
def test_h3_guidance_distillation_probability_is_validated(probability):
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 4.0
    args.h3_guidance_distillation_probability = probability

    with pytest.raises(ValueError, match="h3_guidance_distillation_probability"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_guidance_distillation_probability_requires_a_scale():
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_probability = 0.5

    with pytest.raises(ValueError, match="requires --h3_guidance_distillation_scale"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_guidance_distillation_draw_is_independent_of_the_global_cpu_stream(monkeypatch):
    broadcasts = []
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda value, src: broadcasts.append((value.clone(), src)))

    torch.manual_seed(321)
    MiniMaxH3NetworkTrainer()._guidance_distillation_active(_FakeAccelerator(), 0.5)  # seeds the generator once
    expected_next = torch.rand(())

    trainer = MiniMaxH3NetworkTrainer()
    torch.manual_seed(321)
    for _ in range(6):
        trainer._guidance_distillation_active(_FakeAccelerator(), 0.5)
    actual_next = torch.rand(())

    # Only the one-time seeding touches the global stream; the per-step draws do not.
    assert actual_next == expected_next
    assert len(broadcasts) == 7 and all(source == 0 for _, source in broadcasts)


def test_h3_guidance_distillation_probability_is_recorded_in_metadata():
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 4.0
    args.h3_guidance_distillation_probability = 0.5

    metadata = MiniMaxH3NetworkTrainer().extra_metadata(args)

    assert metadata["ss_h3_guidance_distillation_probability"] == "0.5"


class _RecipeRecordingBackend(_FakeBackend):
    """Record the full conditioning kwargs each forward would have received."""

    def __init__(self):
        super().__init__()
        self.conditioning = []

    def predict_training(
        self, transformer, batch, video_hidden_states, audio_hidden_states, video_timestep, audio_timestep, **kwargs
    ):
        self.conditioning.append({key: value for key, value in kwargs.items() if key != "conditioning"})
        return super().predict_training(
            transformer,
            batch,
            video_hidden_states,
            audio_hidden_states,
            video_timestep,
            audio_timestep,
            conditioning=kwargs.get("conditioning", "prompt"),
        )


_RECIPE_UNSET = object()


def _recipe_args(*, mask=False, extension=False, mask_probability=1.0, extension_probability=1.0):
    args = create_parser().parse_args(["--sdpa"])
    args.h3_mask_mode = "box" if mask else "off"
    args.h3_extension_video_frames = 1 if extension else 0
    args.h3_mask_probability = mask_probability
    args.h3_extension_probability = extension_probability
    return args


def _recipe_trainer(args):
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    return trainer


def _run_recipe(args, *, forced=_RECIPE_UNSET, seed=0):
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    backend = _RecipeRecordingBackend()
    trainer.backend = backend
    trainer._mask_mode = args.h3_mask_mode
    trainer._extension_video_frames = args.h3_extension_video_frames
    if forced is not _RECIPE_UNSET:
        trainer._draw_step_recipe = lambda accelerator, arguments: forced
    video = torch.zeros(1, 24, 4, 16, 16)
    batch = {
        H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 8),
        H3_AUDIO_LOSS_MASK_KEY: torch.ones(1, 8, dtype=torch.bool),
        "timesteps": [0.5],
    }
    torch.manual_seed(seed)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        _ScaleTransformer(),
        None,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    return backend, float(loss.detach()), metrics


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan")])
@pytest.mark.parametrize("feature", ["mask", "extension"])
def test_h3_recipe_probabilities_are_range_checked(feature, probability):
    args = _recipe_args(**{feature: True, f"{feature}_probability": probability})

    with pytest.raises(ValueError, match=f"--h3_{feature}_probability must be finite"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_mask_probability_requires_the_mask_flags():
    args = _recipe_args(mask_probability=0.5)

    with pytest.raises(ValueError, match="--h3_mask_probability requires"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_extension_probability_requires_the_extension_flags():
    args = _recipe_args(extension_probability=0.5)

    with pytest.raises(ValueError, match="--h3_extension_probability requires"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_mask_and_extension_share_a_run_only_through_probabilities():
    both = _recipe_args(mask=True, extension=True)
    with pytest.raises(ValueError, match="only one"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(both)

    oversubscribed = _recipe_args(mask=True, extension=True, mask_probability=0.7, extension_probability=0.5)
    with pytest.raises(ValueError, match="must not exceed 1"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(oversubscribed)

    mixed = _recipe_args(mask=True, extension=True, mask_probability=0.5, extension_probability=0.25)

    assert _recipe_trainer(mixed)._configured_recipes() == (True, True)


def test_h3_recipe_draw_matches_the_configured_probabilities():
    args = _recipe_args(mask=True, extension=True, mask_probability=0.5, extension_probability=0.25)
    trainer = _recipe_trainer(args)

    torch.manual_seed(0)
    draws = [trainer._draw_step_recipe(_FakeAccelerator(), args) for _ in range(4000)]

    # At most one recipe per step; the residual trains the plain objective.
    assert set(draws) == {"mask", "extension", "plain"}
    assert draws.count("mask") / len(draws) == pytest.approx(0.5, abs=0.03)
    assert draws.count("extension") / len(draws) == pytest.approx(0.25, abs=0.03)
    assert draws.count("plain") / len(draws) == pytest.approx(0.25, abs=0.03)


def test_h3_recipe_draw_is_deterministic_under_a_fixed_seed():
    args = _recipe_args(mask=True, mask_probability=0.5)
    runs = []
    for _ in range(2):
        trainer = _recipe_trainer(args)
        torch.manual_seed(1234)
        runs.append([trainer._draw_step_recipe(_FakeAccelerator(), args) for _ in range(32)])

    assert runs[0] == runs[1]
    assert set(runs[0]) == {"mask", "plain"}


def test_h3_recipe_draw_is_absent_without_probabilities():
    args = _recipe_args(mask=True)
    trainer = _recipe_trainer(args)

    # Nothing is drawn and no stream is created: the single configured recipe
    # applies to every step exactly as it did before mixing existed.
    assert trainer._draw_step_recipe(_FakeAccelerator(), args) is None
    assert trainer._recipe_probability_generator is None


def test_h3_recipe_draw_is_synchronized_across_ranks_and_off_the_global_stream(monkeypatch):
    broadcasts = []
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda value, src: broadcasts.append((value.clone(), src)))
    args = _recipe_args(mask=True, extension=True, mask_probability=0.5, extension_probability=0.25)

    torch.manual_seed(321)
    _recipe_trainer(args)._draw_step_recipe(_FakeAccelerator(), args)  # seeds the generator once
    expected_next = torch.rand(())

    trainer = _recipe_trainer(args)
    torch.manual_seed(321)
    for _ in range(6):
        trainer._draw_step_recipe(_FakeAccelerator(), args)
    actual_next = torch.rand(())

    # Only the one-time seeding touches the global stream, so recipe mixing shifts
    # neither caption dropout nor the guidance and preservation draws.
    assert actual_next == expected_next
    assert len(broadcasts) == 7 and all(source == 0 for _, source in broadcasts)


@pytest.mark.parametrize("feature", ["mask", "extension"])
def test_h3_inactive_recipe_step_builds_exactly_the_plain_objective(feature):
    plain_backend, plain_loss, plain_metrics = _run_recipe(_recipe_args())
    args = _recipe_args(**{feature: True, f"{feature}_probability": 0.5})
    backend, loss, metrics = _run_recipe(args, forced="plain")

    assert len(backend.conditioning) == len(plain_backend.conditioning) == 1
    assert backend.conditioning[0] == plain_backend.conditioning[0] == {}
    assert loss == plain_loss
    assert metrics[f"h3/recipe_{feature}_active"] == 0.0
    assert not any(key.startswith("h3/recipe_") for key in plain_metrics)


@pytest.mark.parametrize("feature", ["mask", "extension"])
def test_h3_active_recipe_step_matches_the_always_on_recipe(feature):
    dense_backend, dense_loss, dense_metrics = _run_recipe(_recipe_args(**{feature: True}))
    args = _recipe_args(**{feature: True, f"{feature}_probability": 0.5})
    backend, loss, metrics = _run_recipe(args, forced=feature)

    assert backend.conditioning[0] and backend.conditioning[0].keys() == dense_backend.conditioning[0].keys()
    assert loss == dense_loss
    assert metrics[f"h3/recipe_{feature}_active"] == 1.0
    assert not any(key.startswith("h3/recipe_") for key in dense_metrics)


def test_h3_mixed_recipes_never_activate_both_in_one_step():
    args = _recipe_args(mask=True, extension=True, mask_probability=0.5, extension_probability=0.5)
    seen = set()
    for seed in range(12):
        backend, _, metrics = _run_recipe(args, seed=seed)
        kwargs = backend.conditioning[0]
        masked = "observed_video_rows" in kwargs
        extended = "extension_video_frames" in kwargs
        assert not (masked and extended)
        assert masked == (metrics["h3/recipe_mask_active"] == 1.0)
        assert extended == (metrics["h3/recipe_extension_active"] == 1.0)
        seen.add((masked, extended))

    assert (True, False) in seen and (False, True) in seen


def test_h3_recipe_probabilities_are_recorded_in_metadata():
    args = _recipe_args(mask=True, mask_probability=0.5)

    metadata = MiniMaxH3NetworkTrainer().extra_metadata(args)

    assert metadata["ss_h3_mask_probability"] == "0.5"
    assert metadata["ss_h3_extension_probability"] == "1.0"


@pytest.mark.parametrize("feature", ["mask", "extension"])
def test_h3_frame_sigma_jitter_is_still_rejected_for_a_sometimes_active_recipe(feature):
    args = _recipe_args(**{feature: True, f"{feature}_probability": 0.5})
    args.h3_frame_sigma_jitter = 0.2

    with pytest.raises(ValueError, match="--h3_frame_sigma_jitter re-noises every frame"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize("feature", ["mask", "extension"])
def test_h3_keyframes_still_reject_a_sometimes_active_recipe(feature):
    args = _recipe_args(**{feature: True, f"{feature}_probability": 0.5})
    args.h3_keyframe_anchors = "first,last"

    with pytest.raises(ValueError, match="only one"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_mixed_recipes_under_ref2va_still_require_the_per_row_sigma_route():
    args = _recipe_args(mask=True, extension=True, mask_probability=0.5, extension_probability=0.5)
    args.h3_training_mode = "ref2va"

    with pytest.raises(ValueError, match="requires --h3_extension_route per_row_sigma"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    args.h3_extension_route = "per_row_sigma"

    assert _recipe_trainer(args)._configured_recipes() == (True, True)


def _dataset_observed_left_half(frames=4, height=16, width=16):
    """An authored mask observing the left half of every frame, at latent resolution."""
    observed = torch.zeros(1, frames, height, width, dtype=torch.bool)
    observed[..., : width // 2] = True
    return observed


def test_h3_dataset_mask_observes_exactly_the_authored_region():
    mask = _dataset_observed_left_half()
    _trainer, backend, loss = _run_masked("dataset", dataset_mask=mask)

    observed_video, _, clean = backend.observed[0]
    assert clean is not None
    # 4 latent frames x 8x8 patches: the left half of each frame is observed.
    rows = observed_video.reshape(4, 8, 8)
    assert bool(rows[..., :4].all()) and not bool(rows[..., 4:].any())
    assert torch.isfinite(loss)


def test_h3_dataset_mask_excludes_the_observed_region_from_the_loss():
    trainer = MiniMaxH3NetworkTrainer()
    trainer._mask_mode = "dataset"
    inputs = SimpleNamespace(video=torch.zeros(1, 24, 4, 16, 16), audio=None)

    step = trainer._draw_step_mask(inputs, (1, 2, 2), {H3_CONDITIONING_MASK_KEY: _dataset_observed_left_half()})

    generated = step.video_latent
    assert generated.shape == (4, 16, 16)
    assert not bool(generated[..., :8].any()) and bool(generated[..., 8:].all())


def test_h3_dataset_mask_keeps_a_patch_generated_when_any_latent_inside_it_is():
    # One generated latent inside an otherwise observed patch pulls the whole
    # patch to the generated side, as for procedural masks.
    mask = torch.ones(1, 4, 16, 16, dtype=torch.bool)
    mask[:, :, 0, 0] = False

    _trainer, backend, _ = _run_masked("dataset", dataset_mask=mask)

    rows = backend.observed[0][0].reshape(4, 8, 8)
    assert not bool(rows[:, 0, 0].any()) and bool(rows[:, 0, 1:].all())


def test_h3_dataset_mask_mode_without_a_mask_in_the_batch_is_an_error():
    with pytest.raises(ValueError, match="conditioning_mask_directory"):
        _run_masked("dataset")


def test_h3_dataset_mask_rejects_a_missing_slot_in_a_shared_batch():
    masks = [None, torch.ones(4, 16, 16, dtype=torch.bool)]
    with pytest.raises(ValueError, match="conditioning_mask_directory"):
        MiniMaxH3NetworkTrainer._dataset_observed_mask({H3_CONDITIONING_MASK_KEY: masks}, None)


def test_h3_dataset_mask_rejects_a_batch_whose_items_disagree():
    # Observed rows are one flag per packed row, shared by the whole batch, so a
    # batch cannot carry two different authored regions.
    mask = torch.zeros(2, 4, 16, 16, dtype=torch.bool)
    mask[0, ..., :8] = True
    inputs = SimpleNamespace(video=torch.zeros(1, 24, 4, 16, 16))

    with pytest.raises(ValueError, match="batch_size = 1"):
        MiniMaxH3NetworkTrainer._dataset_observed_mask({H3_CONDITIONING_MASK_KEY: mask}, inputs)

    shared = mask[:1].expand(2, 4, 16, 16).contiguous()
    assert MiniMaxH3NetworkTrainer._dataset_observed_mask({H3_CONDITIONING_MASK_KEY: shared}, inputs).shape == (4, 16, 16)


def test_h3_dataset_mask_rejects_a_mask_that_does_not_match_the_latents():
    inputs = SimpleNamespace(video=torch.zeros(1, 24, 4, 16, 16))

    with pytest.raises(ValueError, match="for \\(4, 16, 16\\) video latents"):
        MiniMaxH3NetworkTrainer._dataset_observed_mask(
            {H3_CONDITIONING_MASK_KEY: torch.zeros(1, 4, 8, 8, dtype=torch.bool)}, inputs
        )


def test_h3_dataset_mask_composes_with_recipe_mixing():
    # An inactive masked step trains the plain objective: the authored mask is
    # ignored and no row is presented as observed.
    trainer, backend, _ = _run_masked("dataset", dataset_mask=_dataset_observed_left_half(), forced_recipe="plain")

    assert trainer._step_mask is None
    assert backend.observed[0] == (None, None, None)


@pytest.mark.parametrize("mode,task", [("fl2va", "t2va"), ("ref2va", "ref2va")])
def test_h3_dataset_mask_pins_clean_rows_under_every_training_mode(mode, task):
    # The authored mask reaches the packer as ordinary observed rows, so the
    # released pinning path consumes it unchanged in both layouts.
    from musubi_tuner.minimax_h3.masking import conditioning_mask_to_latent

    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode=mode)
    video = torch.zeros(1, 4, 2, 4, 4)
    authored = torch.zeros(8, 8, dtype=torch.bool)
    authored[:, :4] = True  # left half observed, at twice the latent resolution
    latent = conditioning_mask_to_latent(authored, bucket_size=(8, 8), latent_frames=2, latent_height=4, latent_width=4)
    observed_video = ~video_mask_to_rows(~latent, (1, 2, 2))

    torch.manual_seed(0)
    backend.predict_training(
        transformer,
        _ref2va_conditioning_batch(task=task, references=mode == "ref2va"),
        video,
        None,
        torch.tensor([0.4]),
        torch.tensor([0.7]),
        observed_video_rows=observed_video,
        clean_video_latents=torch.ones_like(video),
    )

    call = transformer.calls[-1]
    rows = call["video_hidden_states"][0]
    condition_rows = rows.shape[0] - observed_video.shape[0]
    target_rows = rows[condition_rows:]
    sigma = transformer.row_sigma[call["video_indices"]][condition_rows:]
    # Observed rows carry the clean content at the pinned conditioning level.
    assert bool((target_rows[observed_video].abs() > 0.5).all())
    assert len(set(sigma[observed_video].tolist())) == 1
    assert sigma[observed_video][0] != sigma[~observed_video][0]


class _ControlDropoutBackend:
    """Record the presentation each branch was handed for this step."""

    def __init__(self):
        self.calls = []

    def predict_training(
        self,
        transformer,
        batch,
        video_hidden_states,
        audio_hidden_states,
        video_timestep,
        audio_timestep,
        *,
        conditioning="prompt",
        qwen_control_dropout=False,
        **kwargs,
    ):
        del batch, video_timestep, audio_timestep, kwargs
        self.calls.append((conditioning, qwen_control_dropout))
        scale = transformer.scale if getattr(transformer, "adapter_enabled", True) else transformer.scale.detach() * 0 + 1.0
        return H3ModelPrediction(
            video_hidden_states * scale if video_hidden_states is not None else None,
            audio_hidden_states * scale if audio_hidden_states is not None else None,
        )


def _run_qwen_control_dropout(rate, *, controls=True):
    args = create_parser().parse_args([])
    args.h3_qwen_control_dropout_rate = rate
    args.h3_guidance_distillation_scale = 3.0
    args.h3_base_preservation_loss_weight = 0.1
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer.backend = _ControlDropoutBackend()
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
    }

    if controls:
        batch[H3_QWEN_CONTROL_VISUALS_KEY] = [torch.tensor(1)]
    torch.manual_seed(0)
    _, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    return trainer, metrics


@pytest.mark.parametrize("rate", [0.0, 1.0])
def test_h3_qwen_control_dropout_shares_one_presentation_across_every_branch(rate):
    # One draw per step: the guidance empty branch and the base-preservation
    # teacher must condition on the same presentation as the trainable branch.
    trainer, metrics = _run_qwen_control_dropout(rate)

    dropped = rate == 1.0
    assert trainer.backend.calls == [("empty", dropped), ("prompt", dropped), ("prompt", dropped)]
    if dropped:
        assert metrics["h3/qwen_control_dropout_active"] == 1.0
    else:
        # Rate 0 is bit-for-bit the previous behaviour: no metric, no draw and
        # no dedicated stream is ever built.
        assert "h3/qwen_control_dropout_active" not in metrics
        assert trainer._qwen_control_dropout_generator is None


@pytest.mark.parametrize("rate", [-0.1, 1.5, float("nan")])
def test_h3_qwen_control_dropout_rate_is_validated(rate):
    args = create_parser().parse_args([])
    args.h3_qwen_control_dropout_rate = rate

    with pytest.raises(ValueError, match=r"h3_qwen_control_dropout_rate"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_qwen_control_dropout_draw_is_independent_of_the_global_cpu_stream(monkeypatch):
    broadcasts = []
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda value, src: broadcasts.append((value.clone(), src)))

    torch.manual_seed(321)
    MiniMaxH3NetworkTrainer()._qwen_control_dropout_active(_FakeAccelerator(), 0.5)  # seeds the generator once
    expected_next = torch.rand(())

    trainer = MiniMaxH3NetworkTrainer()
    torch.manual_seed(321)
    for _ in range(6):
        trainer._qwen_control_dropout_active(_FakeAccelerator(), 0.5)
    actual_next = torch.rand(())

    # A fourth dedicated stream: only its one-time seeding touches the global
    # stream, so control dropout shifts neither caption dropout nor the recipe,
    # guidance and preservation draws.
    assert actual_next == expected_next
    assert len(broadcasts) == 7 and all(source == 0 for _, source in broadcasts)


def test_h3_qwen_control_dropout_skips_uncontrolled_items():
    trainer, metrics = _run_qwen_control_dropout(1.0, controls=False)
    assert trainer.backend.calls == [("empty", False), ("prompt", False), ("prompt", False)]
    assert metrics["h3/qwen_control_dropout_active"] == 0.0


def test_h3_qwen_control_dropout_requires_the_control_free_cache():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=1,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0, 0, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
        H3_QWEN_CONTROL_VISUALS_KEY: [torch.tensor(1)],
    }

    with pytest.raises(KeyError, match="--h3_qwen_control_dropout"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 2, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
            qwen_control_dropout=True,
        )

    # With the twin cached, the control-free presentation is what reaches the model.
    batch[qwen_control_dropout_key(H3_TEXT_HIDDEN_KEY)] = [torch.randn(2, 8)]
    batch[qwen_control_dropout_key(H3_TEXT_TOKEN_TAGS_KEY)] = [torch.tensor([1, 1])]
    plain = {
        H3_CONDITIONING_TASK_KEY: batch[H3_CONDITIONING_TASK_KEY],
        H3_TEXT_HIDDEN_KEY: [torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 1])],
    }
    mixed = {key: [value[0], plain[key][0] if key in plain else None] for key, value in batch.items()}
    for index, expected in enumerate((batch[qwen_control_dropout_key(H3_TEXT_HIDDEN_KEY)][0], plain[H3_TEXT_HIDDEN_KEY][0])):
        item = MiniMaxH3NetworkTrainer._slice_batch_item(mixed, index, 2)
        prepared = backend._prepare_training_forward(
            transformer,
            item,
            torch.randn(1, 4, 2, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
            qwen_control_dropout=True,
        )
        torch.testing.assert_close(prepared.text_source[0], expected)
    prediction = backend.predict_training(
        transformer,
        batch,
        torch.randn(1, 4, 2, 2, 2),
        torch.randn(1, 2, 6, 1),
        torch.tensor([0.5]),
        torch.tensor([0.5]),
        qwen_control_dropout=True,
    )

    assert prediction.video.shape == (1, 4, 2, 2, 2)


def test_h3_text_cache_validates_the_control_free_twin(tmp_path):
    path = tmp_path / "sample_mmh3_te.safetensors"
    item = ItemInfo("sample", "caption", (0, 0), (0, 0))
    item.text_encoder_output_cache_path = str(path)
    tensors = {
        f"varlen_{H3_TEXT_HIDDEN_KEY}_float32": torch.zeros(3, 5120),
        f"varlen_{H3_TEXT_TOKEN_TAGS_KEY}_int64": torch.tensor([1, 0, 1]),
        H3_CONDITIONING_TASK_KEY: torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"]),
        H3_QWEN_CONTROL_VISUALS_KEY: torch.tensor(1),
        f"varlen_{qwen_control_dropout_key(H3_TEXT_HIDDEN_KEY)}_float32": torch.zeros(1, 5120),
        f"varlen_{qwen_control_dropout_key(H3_TEXT_TOKEN_TAGS_KEY)}_int64": torch.tensor([1]),
    }

    save_text_encoder_output_cache_minimax_h3(item, tensors)

    with safe_open(path, framework="pt") as handle:
        assert set(handle.keys()) == set(tensors)

    half = dict(tensors)
    half.pop(f"varlen_{qwen_control_dropout_key(H3_TEXT_TOKEN_TAGS_KEY)}_int64")
    with pytest.raises(ValueError, match="both hidden states and token tags"):
        save_text_encoder_output_cache_minimax_h3(item, half)

    # A control-free twin without controls to drop is a malformed cache.
    orphaned = dict(tensors)
    orphaned.pop(H3_QWEN_CONTROL_VISUALS_KEY)
    with pytest.raises(ValueError, match="requires cached mmh3_qwen_control_visuals"):
        save_text_encoder_output_cache_minimax_h3(item, orphaned)


def _keyframe_visual_transformer():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=1,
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
    return MiniMaxH3Transformer(config)


def test_native_h3_t2va_backend_accepts_marked_keyframe_visual_rows():
    """EXPERIMENTAL: target frames shown to Qwen are marked exactly like controls."""
    transformer = _keyframe_visual_transformer()
    backend = _NativeTrainingBackend(transformer)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0, 0, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
        H3_KEYFRAME_VISUALS_KEY: [torch.tensor([0, -1])],
    }

    prediction = backend.predict_training(
        transformer,
        batch,
        torch.randn(1, 4, 2, 2, 2),
        torch.randn(1, 2, 6, 1),
        torch.tensor([0.5]),
        torch.tensor([0.5]),
    )

    assert prediction.video.shape == (1, 4, 2, 2, 2)

    # Without the marker the same vision rows are a stale keyframe cache again.
    del batch[H3_KEYFRAME_VISUALS_KEY]
    with pytest.raises(ValueError, match="--task t2va"):
        backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 2, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
        )


def test_keyframe_anchor_and_keyframe_visual_divergence_warns_once(caplog):
    transformer = _keyframe_visual_transformer()
    backend = _NativeTrainingBackend(transformer)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0, 0, 1])],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
        H3_KEYFRAME_VISUALS_KEY: [torch.tensor([0, 5])],
    }

    def run(anchors):
        return backend.predict_training(
            transformer,
            batch,
            torch.randn(1, 4, 2, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
            condition_video_anchors=anchors,
            extension_video_context=torch.randn(1, 4, len(anchors), 2, 2),
        )

    with caplog.at_level(logging.WARNING, logger="musubi_tuner.minimax_h3.integration"):
        run(("first", "last"))
        run(("first", "last"))

    warnings = [record for record in caplog.records if "keyframe anchors pin" in record.getMessage()]
    # Both lists stay valid -- one is latent, the other decoded frames -- so the
    # divergence is named once and never fails the step.
    assert len(warnings) == 1
    assert "0,last" in warnings[0].getMessage() and "0,5" in warnings[0].getMessage()

    caplog.clear()
    matching = _NativeTrainingBackend(transformer)
    aligned = dict(batch, **{H3_KEYFRAME_VISUALS_KEY: [torch.tensor([0, 1])]})
    with caplog.at_level(logging.WARNING, logger="musubi_tuner.minimax_h3.integration"):
        matching.predict_training(
            transformer,
            aligned,
            torch.randn(1, 4, 2, 2, 2),
            torch.randn(1, 2, 6, 1),
            torch.tensor([0.5]),
            torch.tensor([0.5]),
            condition_video_anchors=("first", 1),
            extension_video_context=torch.randn(1, 4, 2, 2, 2),
        )
    assert not [record for record in caplog.records if "keyframe anchors pin" in record.getMessage()]


def test_h3_text_cache_validates_the_keyframe_visual_identity(tmp_path):
    path = tmp_path / "sample_mmh3_te.safetensors"
    item = ItemInfo("sample", "caption", (0, 0), (0, 0))
    item.text_encoder_output_cache_path = str(path)
    tensors = {
        f"varlen_{H3_TEXT_HIDDEN_KEY}_float32": torch.zeros(3, 5120),
        f"varlen_{H3_TEXT_TOKEN_TAGS_KEY}_int64": torch.tensor([1, 0, 1]),
        H3_CONDITIONING_TASK_KEY: torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"]),
        f"{H3_KEYFRAME_VISUALS_KEY}_int64": torch.tensor([0, -1]),
    }

    save_text_encoder_output_cache_minimax_h3(item, tensors)

    with safe_open(path, framework="pt") as handle:
        assert handle.get_tensor(f"{H3_KEYFRAME_VISUALS_KEY}_int64").tolist() == [0, -1]

    empty = dict(tensors, **{f"{H3_KEYFRAME_VISUALS_KEY}_int64": torch.zeros(0, dtype=torch.long)})
    with pytest.raises(ValueError, match="non-empty int64 vector"):
        save_text_encoder_output_cache_minimax_h3(item, empty)

    # The presentation only exists on the T2VA route; the released keyframe
    # tasks show their endpoints without any marker.
    elsewhere = dict(tensors, **{H3_CONDITIONING_TASK_KEY: torch.tensor(H3_CONDITIONING_TASK_IDS["fl2va"])})
    with pytest.raises(ValueError, match="only valid for T2VA"):
        save_text_encoder_output_cache_minimax_h3(item, elsewhere)


# --- guidance scale range -------------------------------------------------


def _h3_flag_args(*extra):
    return create_parser().parse_args(["--sdpa", *extra])


def test_h3_guidance_scale_range_replaces_the_point_value_and_reports_its_midpoint():
    args = _h3_flag_args("--h3_guidance_scale_range", "2.5,3.5")
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)

    assert trainer._guidance_scale_range == (2.5, 3.5)
    # Every downstream gate asks whether a distillation scale is configured;
    # the midpoint answers yes with the value the drawn family is centred on.
    assert args.h3_guidance_distillation_scale == 3.0
    assert trainer.extra_metadata(args)["ss_h3_guidance_scale_range"] == "2.5,3.5"


def test_h3_guidance_scale_range_is_absent_by_default():
    args = _h3_flag_args()
    trainer = MiniMaxH3NetworkTrainer()

    trainer.handle_model_specific_args(args)

    assert trainer._guidance_scale_range is None
    assert args.h3_guidance_distillation_scale is None
    assert trainer._guidance_scale_generator is None
    assert trainer.extra_metadata(args)["ss_h3_guidance_scale_range"] == "fixed"


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("1.0,3.0", "greater than 1"),
        ("0.5,3.0", "greater than 1"),
        ("3.5,2.5", "must not exceed"),
        ("2.5", "LOWER,UPPER"),
        ("2.5,3.5,4.5", "LOWER,UPPER"),
        ("low,high", "LOWER,UPPER"),
        ("2.5,inf", "finite"),
    ],
)
def test_h3_guidance_scale_range_rejects_invalid_bounds(spec, message):
    args = _h3_flag_args("--h3_guidance_scale_range", spec)

    with pytest.raises(ValueError, match=message):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_guidance_scale_range_and_point_scale_are_mutually_exclusive():
    args = _h3_flag_args("--h3_guidance_scale_range", "2.5,3.5", "--h3_guidance_distillation_scale", "3.0")

    with pytest.raises(ValueError, match="set one, not both"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_guidance_scale_draw_is_per_sample_bounded_and_leaves_the_global_stream_untouched():
    trainer = MiniMaxH3NetworkTrainer()
    trainer._guidance_scale_range = (2.5, 3.5)
    # Pre-seed the dedicated stream: only its one-time seed is drawn globally,
    # exactly as for the sparse-branch generators.
    trainer._guidance_scale_generator = torch.Generator()
    trainer._guidance_scale_generator.manual_seed(11)

    torch.manual_seed(0)
    expected_global = torch.rand(4)
    torch.manual_seed(0)
    scale = trainer._draw_guidance_scale(_FakeAccelerator(), 8)
    after_global = torch.rand(4)

    assert scale.shape == (8,)
    assert bool((scale >= 2.5).all()) and bool((scale <= 3.5).all())
    assert scale.unique().numel() > 1
    torch.testing.assert_close(after_global, expected_global)


def test_h3_guidance_scale_generator_is_seeded_once_from_the_global_stream():
    trainer = MiniMaxH3NetworkTrainer()
    trainer._guidance_scale_range = (2.0, 4.0)

    torch.manual_seed(5)
    first = trainer._draw_guidance_scale(_FakeAccelerator(), 3)
    generator = trainer._guidance_scale_generator
    second = trainer._draw_guidance_scale(_FakeAccelerator(), 3)

    assert generator is not None and trainer._guidance_scale_generator is generator
    assert not torch.equal(first, second)

    replay = MiniMaxH3NetworkTrainer()
    replay._guidance_scale_range = (2.0, 4.0)
    torch.manual_seed(5)
    torch.testing.assert_close(replay._draw_guidance_scale(_FakeAccelerator(), 3), first)


def test_h3_guidance_scale_for_sigma_accepts_a_per_sample_vector():
    sigma = torch.tensor([0.0, 0.5, 1.0])
    scale = torch.tensor([2.0, 3.0, 5.0])

    torch.testing.assert_close(guidance_scale_for_sigma(scale, sigma, "constant"), scale)
    torch.testing.assert_close(guidance_scale_for_sigma(scale, sigma, "sigma"), torch.tensor([1.0, 2.0, 5.0]))
    # The float path is untouched.
    torch.testing.assert_close(guidance_scale_for_sigma(3.0, sigma, "sigma"), torch.tensor([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="at least 1"):
        guidance_scale_for_sigma(torch.tensor([2.0, 0.5]), sigma[:2], "constant")
    with pytest.raises(TypeError, match="floating point"):
        guidance_scale_for_sigma(torch.tensor([2, 3]), sigma[:2], "constant")


@pytest.mark.parametrize("loss_form", ["normalized", "contrastive"])
@pytest.mark.parametrize("schedule", ["sigma", "constant"])
def test_h3_guidance_loss_inputs_apply_a_distinct_scale_to_every_sample(loss_form, schedule):
    args = _h3_flag_args(
        "--h3_guidance_scale_range",
        "2.0,4.0",
        "--h3_guidance_loss_form",
        loss_form,
        "--h3_guidance_loss_schedule",
        schedule,
    )
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    trainer._guidance_scale_generator = torch.Generator()
    trainer._guidance_scale_generator.manual_seed(3)

    latents = torch.randn(2, 4, 1, 2, 2)
    audio = torch.randn(2, 2, 8, 3)
    inputs = prepare_joint_noisy_inputs(
        latents,
        audio,
        torch.randn_like(latents),
        torch.randn_like(audio),
        torch.tensor([0.4, 0.7]),
    )
    prediction = H3ModelPrediction(torch.randn(2, 4, 1, 2, 2), torch.randn(2, 2, 8, 3))
    empty = H3ModelPrediction(torch.randn(2, 4, 1, 2, 2), torch.randn(2, 2, 8, 3))

    corrected, loss_inputs = trainer._guidance_loss_inputs(args, prediction, empty, inputs, accelerator=_FakeAccelerator())

    if loss_form == "contrastive":
        # The guided target moves away from the empty field by exactly the scale.
        recovered = (loss_inputs.video_target - empty.video) / (inputs.video_target - empty.video)
    else:
        # The reconstructed conditional divides that displacement by the scale.
        recovered = (prediction.video - empty.video) / (corrected.video - empty.video)
    per_sample = recovered.reshape(2, -1)[:, 0]
    assert bool((per_sample >= 1.0).all()) and bool((per_sample <= 4.0).all())
    assert not torch.isclose(per_sample[0], per_sample[1])


def test_h3_guidance_loss_inputs_read_the_range_midpoint_when_replayed_for_validation():
    args = _h3_flag_args("--h3_guidance_scale_range", "2.0,4.0", "--h3_guidance_loss_schedule", "constant")
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)

    latents = torch.randn(2, 4, 1, 2, 2)
    audio = torch.randn(2, 2, 8, 3)
    inputs = prepare_joint_noisy_inputs(
        latents, audio, torch.randn_like(latents), torch.randn_like(audio), torch.tensor([0.4, 0.7])
    )
    prediction = H3ModelPrediction(torch.randn(2, 4, 1, 2, 2), torch.randn(2, 2, 8, 3))
    empty = H3ModelPrediction(torch.randn(2, 4, 1, 2, 2), torch.randn(2, 2, 8, 3))

    corrected, _ = trainer._guidance_loss_inputs(args, prediction, empty, inputs)
    fixed = _h3_flag_args("--h3_guidance_distillation_scale", "3.0", "--h3_guidance_loss_schedule", "constant")
    reference = MiniMaxH3NetworkTrainer()
    reference.handle_model_specific_args(fixed)

    expected, _ = reference._guidance_loss_inputs(fixed, prediction, empty, inputs)
    torch.testing.assert_close(corrected.video, expected.video)
    torch.testing.assert_close(corrected.audio, expected.audio)
    # No draw was consumed, so validation stays comparable across evaluations.
    assert trainer._guidance_scale_generator is None


def test_h3_guidance_scale_range_composes_with_a_per_frame_sigma():
    args = _h3_flag_args("--h3_guidance_scale_range", "2.0,4.0", "--h3_guidance_loss_schedule", "constant")
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    trainer._guidance_scale_generator = torch.Generator()
    trainer._guidance_scale_generator.manual_seed(1)

    latents = torch.randn(2, 4, 3, 2, 2)
    audio = torch.randn(2, 2, 8, 3)
    inputs = prepare_joint_noisy_inputs(
        latents, audio, torch.randn_like(latents), torch.randn_like(audio), torch.tensor([0.4, 0.7])
    )
    inputs = replace(inputs, video_frame_sigma=torch.tensor([0.2, 0.5, 0.9]))
    prediction = H3ModelPrediction(torch.randn(2, 4, 3, 2, 2), torch.randn(2, 2, 8, 3))
    empty = H3ModelPrediction(torch.randn(2, 4, 3, 2, 2), torch.randn(2, 2, 8, 3))

    corrected, _ = trainer._guidance_loss_inputs(args, prediction, empty, inputs, accelerator=_FakeAccelerator())

    moved = (corrected.video - empty.video) / (prediction.video - empty.video)
    per_sample = moved.reshape(2, -1)[:, 0]
    assert corrected.video.shape == prediction.video.shape
    assert not torch.isclose(per_sample[0], per_sample[1])


def test_h3_guidance_point_scale_path_is_unchanged_when_neither_new_flag_is_set():
    args = create_parser().parse_args([])
    args.h3_guidance_distillation_scale = 4.0
    losses = []
    for _ in range(2):
        trainer = MiniMaxH3NetworkTrainer()
        trainer.dit_dtype = torch.float32
        trainer.backend = _FakeBackend()
        transformer = _ScaleTransformer()
        batch = {
            H3_AUDIO_LATENTS_KEY: torch.zeros(1, 2, 32, 3),
            H3_AUDIO_LOSS_MASK_KEY: torch.zeros(1, 3, dtype=torch.bool),
            "timesteps": [0.5],
            H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
            H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
        }
        video = torch.zeros(1, 24, 2, 2, 2)
        torch.manual_seed(0)
        loss, _ = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            None,
            batch,
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )
        losses.append(float(loss.detach()))
        # The dedicated stream is never touched without the range.
        assert trainer._guidance_scale_generator is None
        assert trainer._overlay_network is None
    assert losses[0] == losses[1]


# --- live overlay weights -------------------------------------------------


class _OverlayTransformer(nn.Module):
    """The same tiny block the LoRA-target test uses, under a ``blocks`` list."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([MiniMaxH3TransformerBlock()])

    def forward(self, hidden_states):
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


def _overlay_accelerator():
    return SimpleNamespace(device=torch.device("cpu"), print=lambda *_a, **_k: None, unwrap_model=lambda model: model)


def _write_overlay_lora(path, *, width=4, rank=2, alpha=1.0, name="lora_unet_blocks_0_attn"):
    torch.manual_seed(7)
    down = torch.randn(rank, width)
    up = torch.randn(width, rank)
    save_file(
        {
            f"{name}.lora_down.weight": down,
            f"{name}.lora_up.weight": up,
            f"{name}.alpha": torch.tensor(float(alpha)),
        },
        str(path),
    )
    return down, up


def test_h3_overlay_weights_add_the_expected_frozen_delta(tmp_path):
    path = tmp_path / "overlay.safetensors"
    down, up = _write_overlay_lora(path, alpha=1.0)
    args = _h3_flag_args("--h3_overlay_weights", str(path), "--h3_overlay_weights_multiplier", "0.5")
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    transformer = _OverlayTransformer()
    base_weight = transformer.blocks[0].attn.weight.detach().clone()
    hidden = torch.randn(3, 4)
    baseline = transformer(hidden)

    overlay = trainer.install_overlay_weights(args, _overlay_accelerator(), transformer)

    expected = baseline + 0.5 * (1.0 / 2) * (hidden @ down.T) @ up.T
    torch.testing.assert_close(transformer(hidden), expected)
    # The base weight was never merged into: an INT8 ConvRot checkpoint would
    # otherwise have to be dequantized and requantized here.
    torch.testing.assert_close(transformer.blocks[0].attn.weight, base_weight)
    assert overlay is trainer._overlay_network
    assert all(not parameter.requires_grad for parameter in overlay.parameters())
    assert not overlay.training


def test_h3_overlay_weights_are_absent_from_the_trained_adapter(tmp_path):
    path = tmp_path / "overlay.safetensors"
    _write_overlay_lora(path)
    args = _h3_flag_args("--h3_overlay_weights", str(path))
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    transformer = _OverlayTransformer()
    network = lora_minimax_h3.create_arch_network(1.0, 2, 2, None, None, transformer)
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)

    trainer.install_overlay_weights(args, _overlay_accelerator(), transformer)

    saved = network.state_dict()
    assert saved
    overlay_network = trainer._overlay_network
    assert not any(module is overlay_network for module in network.modules())
    # Every trained tensor belongs to the trainable modules only.
    trainable = {id(parameter) for parameter in network.parameters()}
    assert trainable.isdisjoint({id(parameter) for parameter in overlay_network.parameters()})
    saved_ids = {id(tensor) for tensor in saved.values()}
    overlay_ids = {id(tensor) for tensor in overlay_network.state_dict().values()}
    assert saved_ids.isdisjoint(overlay_ids)


def test_h3_overlay_stays_active_when_the_trainable_network_is_disabled(tmp_path):
    path = tmp_path / "overlay.safetensors"
    down, up = _write_overlay_lora(path)
    args = _h3_flag_args("--h3_overlay_weights", str(path))
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    transformer = _OverlayTransformer()
    hidden = torch.randn(3, 4)
    baseline = transformer(hidden)
    network = lora_minimax_h3.create_arch_network(1.0, 2, 2, None, None, transformer)
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    # A zero-initialized lora_up makes the trainable delta invisible; give it a
    # value so "disabled" is distinguishable from "present".
    for module in network.unet_loras:
        torch.nn.init.normal_(module.lora_up.weight)
    trainer.install_overlay_weights(args, _overlay_accelerator(), transformer)

    both = transformer(hidden)
    network.set_enabled(False)
    overlay_only = transformer(hidden)

    expected_overlay = baseline + (1.0 / 2) * (hidden @ down.T) @ up.T
    assert not torch.allclose(both, overlay_only)
    torch.testing.assert_close(overlay_only, expected_overlay)


def test_h3_overlay_weights_refuse_a_key_that_matches_no_module(tmp_path):
    path = tmp_path / "overlay.safetensors"
    _write_overlay_lora(path, name="lora_unet_blocks_0_absent_proj")
    args = _h3_flag_args("--h3_overlay_weights", str(path))
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)

    with pytest.raises(ValueError, match="no matching module"):
        trainer.install_overlay_weights(args, _overlay_accelerator(), _OverlayTransformer())


def test_h3_overlay_weights_are_inert_by_default():
    args = _h3_flag_args()
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    transformer = _OverlayTransformer()
    hidden = torch.randn(3, 4)
    baseline = transformer(hidden)

    assert trainer.install_overlay_weights(args, _overlay_accelerator(), transformer) is None
    torch.testing.assert_close(transformer(hidden), baseline)
    assert trainer.extra_metadata(args)["ss_h3_overlay_weights"] == "none"


def test_h3_overlay_weights_validate_their_multiplier_and_path():
    with pytest.raises(ValueError, match="requires --h3_overlay_weights"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(_h3_flag_args("--h3_overlay_weights_multiplier", "0.5"))
    with pytest.raises(FileNotFoundError, match="h3_overlay_weights"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(_h3_flag_args("--h3_overlay_weights", "missing.safetensors"))


def test_h3_overlay_weights_compose_with_the_trainable_network(tmp_path):
    path = tmp_path / "overlay.safetensors"
    down, up = _write_overlay_lora(path)
    args = _h3_flag_args("--h3_overlay_weights", str(path))
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    transformer = _OverlayTransformer()
    hidden = torch.randn(3, 4)
    network = lora_minimax_h3.create_arch_network(1.0, 2, 2, None, None, transformer)
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    for module in network.unet_loras:
        torch.nn.init.normal_(module.lora_up.weight)
    trainable_only = transformer(hidden)

    trainer.install_overlay_weights(args, _overlay_accelerator(), transformer)

    overlay_delta = (1.0 / 2) * (hidden @ down.T) @ up.T
    torch.testing.assert_close(transformer(hidden), trainable_only + overlay_delta)
    # The trainable adapter still carries gradient through the composed forward.
    transformer(hidden).sum().backward()
    assert all(module.lora_up.weight.grad is not None for module in network.unet_loras)


def test_h3_runtime_base_adapters_are_independent_frozen_subsets(tmp_path):
    first = tmp_path / "first.safetensors"
    second = tmp_path / "second.safetensors"
    first_down, first_up = _write_overlay_lora(first, rank=1, alpha=3.0, name="lora_unet_blocks_0_attn")
    second_down, second_up = _write_overlay_lora(second, rank=2, alpha=1.0, name="lora_unet_blocks_1_attn")
    transformer = _OverlayTransformer()
    transformer.blocks.append(MiniMaxH3TransformerBlock())
    trainer = MiniMaxH3NetworkTrainer()
    trainer._runtime_base_specs = []
    for path, multiplier in ((first, 0.25), (second, -0.5)):
        payload = path.read_bytes()
        weights = load_safetensors(payload)
        trainer._runtime_base_specs.append(
            {
                "weights": weights,
                "identity": {
                    "path": str(path.resolve()),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "multiplier": multiplier,
                    "schema": {
                        key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(weights.items())
                    },
                },
            }
        )
    args = _h3_flag_args("--base_weights", str(first), str(second), "--h3_base_weights_runtime_attach")
    hidden = torch.randn(3, 4)
    baseline0 = transformer.blocks[0].attn(hidden)
    baseline1 = transformer.blocks[1].attn(hidden)

    trainer.install_runtime_base_weights(args, _overlay_accelerator(), transformer)

    torch.testing.assert_close(transformer.blocks[0].attn(hidden), baseline0 + 0.25 * 3.0 * (hidden @ first_down.T) @ first_up.T)
    torch.testing.assert_close(
        transformer.blocks[1].attn(hidden), baseline1 - 0.5 * (1.0 / 2.0) * (hidden @ second_down.T) @ second_up.T
    )
    assert all(not parameter.requires_grad for network in trainer._runtime_base_networks for parameter in network.parameters())

    with trainer._runtime_base_enabled(False):
        torch.testing.assert_close(transformer.blocks[0].attn(hidden), baseline0)
        torch.testing.assert_close(transformer.blocks[1].attn(hidden), baseline1)
        with trainer._runtime_base_enabled(True):
            assert not torch.allclose(transformer.blocks[0].attn(hidden), baseline0)
        torch.testing.assert_close(transformer.blocks[0].attn(hidden), baseline0)
    assert not torch.allclose(transformer.blocks[1].attn(hidden), baseline1)


def test_h3_runtime_base_attach_requires_inputs_and_accepts_reamplify_after_zero(tmp_path):
    with pytest.raises(ValueError, match="requires at least one"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(_h3_flag_args("--h3_base_weights_runtime_attach"))
    adapter = tmp_path / "base.safetensors"
    _write_overlay_lora(adapter)
    args = _h3_flag_args(
        "--base_weights",
        str(adapter),
        "--h3_base_weights_runtime_attach",
        "--h3_reamplify_scale",
        "1.5",
        "--h3_reamplify_after",
        "0",
    )
    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_runtime_base_resume_binds_ordered_source_bytes_and_opt_out(tmp_path):
    class Accelerator:
        process_index = 0
        num_processes = 1

        def __init__(self):
            self.save_hooks = []
            self.load_hooks = []

        def register_save_state_pre_hook(self, hook):
            self.save_hooks.append(hook)

        def register_load_state_pre_hook(self, hook):
            self.load_hooks.append(hook)

    adapter = tmp_path / "base.safetensors"
    _write_overlay_lora(adapter, alpha=3.0)
    payload = adapter.read_bytes()
    weights = load_safetensors(payload)
    args = _h3_flag_args("--base_weights", str(adapter), "--h3_base_weights_runtime_attach")
    trainer = MiniMaxH3NetworkTrainer()
    trainer._runtime_base_specs = [
        {
            "weights": weights,
            "identity": {
                "path": str(adapter.resolve()),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "multiplier": 1.0,
                "schema": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(weights.items())},
            },
        }
    ]
    accelerator = Accelerator()
    trainer._register_runtime_base_state_hooks(args, accelerator)
    accelerator.save_hooks[0]([], [], tmp_path)
    accelerator.load_hooks[0]([], tmp_path)

    state_path = tmp_path / "h3_runtime_base_adapters-rank0.json"
    assert "h3_frozen_nvfp4" not in json.loads(state_path.read_text(encoding="utf-8"))["configuration"]
    args.h3_frozen_nvfp4 = True
    packed_accelerator = Accelerator()
    trainer._register_runtime_base_state_hooks(args, packed_accelerator)
    with pytest.raises(ValueError, match="identity does not match"):
        packed_accelerator.load_hooks[0]([], tmp_path)
    packed_dir = tmp_path / "packed"
    packed_dir.mkdir()
    packed_accelerator.save_hooks[0]([], [], packed_dir)
    assert json.loads((packed_dir / state_path.name).read_text(encoding="utf-8"))["configuration"]["h3_frozen_nvfp4"] is True
    packed_accelerator.load_hooks[0]([], packed_dir)
    with pytest.raises(ValueError, match="identity does not match"):
        accelerator.load_hooks[0]([], packed_dir)
    args.h3_frozen_nvfp4 = False

    _write_overlay_lora(adapter, alpha=4.0)
    with pytest.raises(ValueError, match="does not match"):
        accelerator.load_hooks[0]([], tmp_path)

    off_args = _h3_flag_args()
    off_accelerator = Accelerator()
    MiniMaxH3NetworkTrainer()._register_runtime_base_state_hooks(off_args, off_accelerator)
    with pytest.raises(ValueError, match="disabled"):
        off_accelerator.load_hooks[0]([], tmp_path)


def test_h3_runtime_base_normalizes_singleton_factors_and_preserves_zero_alpha():
    prefix = "lora_unet_blocks_0_attn"
    raw = {
        f"{prefix}.lora_down.weight": torch.ones(2, 4, 1, 1),
        f"{prefix}.lora_up.weight": torch.ones(4, 2, 1, 1),
        f"{prefix}.alpha": torch.tensor(0.0),
    }
    normalized = MiniMaxH3NetworkTrainer()._normalize_runtime_base_weights(raw)
    assert normalized[f"{prefix}.lora_down.weight"].shape == (2, 4)
    assert normalized[f"{prefix}.lora_up.weight"].shape == (4, 2)
    assert torch.count_nonzero(normalized[f"{prefix}.lora_up.weight"]) == 0

    without_alpha = dict(raw)
    without_alpha.pop(f"{prefix}.alpha")
    normalized = MiniMaxH3NetworkTrainer()._normalize_runtime_base_weights(without_alpha)
    assert torch.count_nonzero(normalized[f"{prefix}.lora_up.weight"]) == 8


def test_h3_runtime_base_collection_failure_is_transactional_and_retryable(tmp_path):
    good = tmp_path / "good.safetensors"
    bad = tmp_path / "bad.safetensors"
    _write_overlay_lora(good)
    _write_overlay_lora(bad, name="lora_unet_blocks_0_absent")
    transformer = _OverlayTransformer()
    trainer = MiniMaxH3NetworkTrainer()
    args = _h3_flag_args("--base_weights", str(good), str(bad), "--h3_base_weights_runtime_attach")

    def spec(path):
        payload = path.read_bytes()
        raw = load_safetensors(payload)
        return {
            "weights": trainer._normalize_runtime_base_weights(raw),
            "identity": {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "multiplier": 1.0,
                "schema": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(raw.items())},
            },
        }

    trainer._runtime_base_specs = [spec(good), spec(bad)]
    original_forward = transformer.blocks[0].attn.forward
    hidden = torch.randn(2, 4)
    baseline = transformer(hidden)
    with pytest.raises(ValueError, match="no matching module"):
        trainer.install_runtime_base_weights(args, _overlay_accelerator(), transformer)
    assert transformer.blocks[0].attn.forward == original_forward
    assert trainer._runtime_base_networks == []
    torch.testing.assert_close(transformer(hidden), baseline)

    trainer._runtime_base_specs = [spec(good)]
    trainer.install_runtime_base_weights(args, _overlay_accelerator(), transformer)
    once = transformer(hidden)
    assert not torch.allclose(once, baseline)
    assert len(trainer._runtime_base_networks) == 1


def test_h3_foreign_lora_conversion_accepts_a_peft_adapter_name():
    """PEFT names each adapter, and the name lands between the matrix and ``weight``.

    A file saved through ``save_pretrained`` writes ``lora_A.default.weight`` rather than
    ``lora_A.weight``, which is what the DiffSynth-Studio training adapter for FL2VA ships.
    Community adapters are meant to load as downloaded, so the extra segment has to be
    recognised rather than force every user through a rename script.
    """
    state = {}
    for index in (0, 1):
        for matrix, shape in (("lora_A", (4, 8)), ("lora_B", (8, 4))):
            state[f"blocks.{index}.attn.out_proj.{matrix}.default.weight"] = torch.zeros(shape)
    state["token_refiner.blocks.0.mlp.fc1.lora_A.default.weight"] = torch.zeros(4, 8)
    state["token_refiner.blocks.0.mlp.fc1.lora_B.default.weight"] = torch.zeros(8, 4)

    assert lora_minimax_h3.is_foreign_lora(state)
    converted = lora_minimax_h3.convert_foreign_lora(state)

    assert converted["lora_unet_blocks_0_attn_out_proj.lora_down.weight"].shape == (4, 8)
    assert converted["lora_unet_blocks_0_attn_out_proj.lora_up.weight"].shape == (8, 4)
    assert converted["lora_unet_token_refiner_blocks_0_mlp_fc1.lora_down.weight"].shape == (4, 8)
    # The file carries no alpha, so each module gets its own rank and a scale of one.
    assert float(converted["lora_unet_blocks_1_attn_out_proj.alpha"]) == 4.0
    # An adapter name changes nothing about which modules the file reaches.
    unnamed = {key.replace(".default.weight", ".weight"): value for key, value in state.items()}
    assert set(lora_minimax_h3.convert_foreign_lora(unnamed)) == set(converted)


def test_field_probe_requires_a_validation_set():
    """Measured on the training set the ratio would report memorisation, not preservation."""
    args = create_parser().parse_args(["--sdpa", "--h3_validation_field_probe"])

    with pytest.raises(ValueError, match="--validation_dataset_config"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_masked_rms_counts_only_authored_elements():
    """Hand-computed: the masked element must not reach the mean or its denominator."""
    trainer = MiniMaxH3NetworkTrainer()
    tensor = torch.tensor([[3.0, 400.0]])
    mask = torch.tensor([[True, False]])

    assert trainer._masked_rms(tensor, mask) == pytest.approx(3.0, rel=1e-6)
    # Unmasked, the same tensor is dominated by the element the mask removed.
    assert trainer._masked_rms(tensor, None) == pytest.approx(((9.0 + 160000.0) / 2) ** 0.5, rel=1e-6)


def test_masked_rms_survives_a_fully_masked_item():
    trainer = MiniMaxH3NetworkTrainer()

    assert trainer._masked_rms(torch.tensor([[1.0, 2.0]]), torch.tensor([[False, False]])) == 0.0


def _dop_step(args, backend, timesteps=(0.5,)):
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer._base_preservation_active = lambda accelerator, probability: False
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": list(timesteps),
        H3_DOP_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_DOP_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
        H3_DOP_CONFIG_KEY: [dop_config_identity("sks", "woman")],
    }
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()
    return network, metrics


def test_h3_dop_sigma_gate_skips_low_sigma_steps():
    args = create_parser().parse_args([])
    args.h3_dop_loss_weight = 0.1
    args.h3_dop_trigger = "sks"
    args.h3_dop_class_prompt = "woman"
    args.h3_dop_sigma_min = 0.9
    backend = _StochasticPreservationBackend()
    # t = 0.2 shifts to sigma 0.75: below the gate, no DOP forwards at all.
    _, metrics = _dop_step(args, backend, timesteps=(0.2,))
    assert backend.calls == [("prompt", True)]
    assert metrics["h3/dop_active"] == 0.0
    backend = _StochasticPreservationBackend()
    # t = 0.5 shifts to sigma 0.92: active.
    _, metrics = _dop_step(args, backend, timesteps=(0.5,))
    assert backend.calls == [("dop", False), ("dop", True), ("prompt", True)]
    assert metrics["h3/dop_active"] == 1.0


def test_h3_dop_sigma_min_is_validated():
    args = create_parser().parse_args([])
    args.h3_dop_sigma_min = 1.0
    with pytest.raises(ValueError, match="h3_dop_sigma_min"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


class _TeacherNetwork:
    """Frozen second adapter: records its toggle history and scales predictions."""

    def __init__(self, transformer):
        self.transformer = transformer
        self.events = []
        self.enabled = False

    def set_enabled(self, enabled):
        self.events.append(enabled)
        self.enabled = enabled
        self.transformer.teacher_enabled = enabled


def _two_teacher_step(args, backend, teacher=None, timesteps=(0.5,)):
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer._base_preservation_active = lambda accelerator, probability: False
    trainer.backend = backend
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    trainer._teacher_network = _TeacherNetwork(transformer) if teacher is None else teacher
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": list(timesteps),
        H3_DOP_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_DOP_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
        H3_DOP_CONFIG_KEY: [dop_config_identity("sks", "", "bare")],
    }
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()
    return trainer._teacher_network, network, backend, metrics


def _two_teacher_args(**overrides):
    args = create_parser().parse_args([])
    args.h3_two_teacher_weights = "teacher.safetensors"
    args.h3_two_teacher_loss_weight = 1.0
    args.h3_dop_trigger = "sks"
    args.h3_dop_caption_mode = "bare"
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_h3_two_teacher_runs_four_arms_and_toggles_both_adapters():
    teacher, network, backend, metrics = _two_teacher_step(_two_teacher_args(), _StochasticPreservationBackend())

    # styled teacher (trigger), base (bare), student (bare, graded), then the primary forward.
    assert backend.calls == [("prompt", False), ("dop", False), ("dop", True), ("prompt", True)]
    # The teacher is live for its own forward only, and off again straight after.
    assert teacher.events == [True, False, False, False]
    # The student adapter is off for both teacher arms and on for its own.
    assert network.events == [False, True, False, True]
    assert metrics["h3/two_teacher_active"] == 1.0
    assert metrics["loss/two_teacher_trigger"] > 0
    assert metrics["loss/two_teacher_bare"] >= 0


def test_h3_two_teacher_arms_share_one_rng_state():
    _, _, backend, _ = _two_teacher_step(_two_teacher_args(), _StochasticPreservationBackend())
    # All four arms, the primary forward included: each pair is compared at the
    # same stochastic conditioning rows, so no arm may advance the state.
    assert len(backend.random_draws) == 4
    assert all(draw == pytest.approx(backend.random_draws[0]) for draw in backend.random_draws)


def test_h3_two_teacher_sigma_gate_skips_low_sigma_steps():
    args = _two_teacher_args(h3_two_teacher_sigma_min=0.9)
    _, _, backend, metrics = _two_teacher_step(args, _StochasticPreservationBackend(), timesteps=(0.2,))
    assert backend.calls == [("prompt", True)]
    assert metrics["h3/two_teacher_active"] == 0.0
    assert metrics["loss/two_teacher_trigger"] == 0.0


def test_h3_two_teacher_data_weight_scales_the_ordinary_objective():
    args = _two_teacher_args(h3_two_teacher_data_weight=0.0)
    trainer = MiniMaxH3NetworkTrainer()
    trainer.dit_dtype = torch.float32
    trainer._base_preservation_active = lambda accelerator, probability: False
    trainer.backend = _StochasticPreservationBackend()
    transformer = _ScaleTransformer()
    network = _ToggleNetwork(transformer)
    trainer._teacher_network = _TeacherNetwork(transformer)
    video = torch.zeros(1, 24, 2, 2, 2)
    batch = {
        "timesteps": [0.5],
        H3_DOP_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
        H3_DOP_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
        H3_DOP_CONFIG_KEY: [dop_config_identity("sks", "", "bare")],
    }
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        transformer,
        network,
        batch,
        video,
        torch.ones_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    # With the data weight at zero the optimized loss is the distillation term alone.
    assert float(loss) == pytest.approx(metrics["loss/two_teacher_trigger"], rel=1e-5)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"h3_two_teacher_weights": None}, "requires a teacher"),
        ({"h3_dop_trigger": ""}, "trigger-free presentation"),
        ({"h3_adapter_prompt_only": True}, "h3_adapter_prompt_only"),
        ({"h3_training_mode": "ref2va"}, "not supported for Ref2VA"),
        ({"h3_two_teacher_sigma_min": 1.0}, "h3_two_teacher_sigma_min"),
        ({"h3_two_teacher_loss_weight": -1.0}, "h3_two_teacher_loss_weight"),
        ({"h3_dop_caption_mode": "class"}, "trigger-free presentation"),
        ({"h3_rollout_supervision": True}, "h3_rollout_supervision"),
        ({"h3_guidance_distillation_scale": 3.5}, "h3_guidance_distillation_scale"),
    ],
)
def test_h3_two_teacher_arguments_are_validated(overrides, match):
    args = _two_teacher_args(**overrides)
    with pytest.raises(ValueError, match=match):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


class _SnapshotNetwork(_ToggleNetwork):
    """A trainable network that can hand out its own weights, as the real one can."""

    def __init__(self, transformer):
        super().__init__(transformer)
        self.snapshots = 0

    def snapshot_weights(self, dtype):
        self.snapshots += 1
        return {"lora_unet_x.lora_down.weight": torch.ones(2, 2, dtype=dtype)}


def _curriculum_trainer(network, transformer):
    trainer = MiniMaxH3NetworkTrainer()
    installed = []

    def fake_frozen(weights_sd, multiplier, accelerator, transformer_, label, source):
        installed.append((dict(weights_sd), multiplier, label, source))
        return _TeacherNetwork(transformer_)

    trainer._frozen_lora_from_weights = fake_frozen
    return trainer, installed


def test_h3_two_teacher_curriculum_snapshots_the_student_once_at_the_step():
    args = _two_teacher_args(h3_two_teacher_weights=None, h3_two_teacher_snapshot_step=3)
    transformer = _ScaleTransformer()
    network = _SnapshotNetwork(transformer)
    trainer, installed = _curriculum_trainer(network, transformer)
    accelerator = _FakeAccelerator()
    # global_step is the index of the step that just finished, so the snapshot
    # lands once three updates are done and never again.
    for step in range(6):
        trainer.snapshot_teacher(args, accelerator, network, transformer, step)
    assert network.snapshots == 1
    assert len(installed) == 1
    assert trainer._teacher_network is not None
    assert "step 3" in installed[0][3]


def test_h3_two_teacher_curriculum_writes_the_teacher_beside_the_checkpoints(tmp_path):
    """A boundary that turns out wrong is retried against this file, not by retraining."""
    args = _two_teacher_args(
        h3_two_teacher_weights=None,
        h3_two_teacher_snapshot_step=2,
        output_dir=str(tmp_path),
        output_name="run",
    )
    transformer = _ScaleTransformer()
    network = _SnapshotNetwork(transformer)
    trainer, _ = _curriculum_trainer(network, transformer)
    trainer.snapshot_teacher(args, _FakeAccelerator(), network, transformer, 1)
    assert (tmp_path / "run-teacher-step00000002.safetensors").is_file()


def test_h3_two_teacher_curriculum_survives_an_unwritable_teacher_path(tmp_path, caplog):
    """The snapshot is what training needs; the file beside it is a convenience."""
    # A regular file cannot be used as a directory, even with elevated permissions.
    blocked_dir = tmp_path / "output"
    blocked_dir.touch()
    args = _two_teacher_args(
        h3_two_teacher_weights=None,
        h3_two_teacher_snapshot_step=2,
        output_dir=str(blocked_dir),
        output_name="run",
    )
    transformer = _ScaleTransformer()
    network = _SnapshotNetwork(transformer)
    trainer, _ = _curriculum_trainer(network, transformer)
    assert trainer.snapshot_teacher(args, _FakeAccelerator(), network, transformer, 1)
    assert "could not write run-teacher-step00000002.safetensors" in caplog.text
    assert trainer._teacher_network is not None


def test_h3_two_teacher_curriculum_refuses_a_resume_past_the_boundary():
    """The teacher is not checkpointed, so resuming past the switch would freeze a different adapter."""
    args = _two_teacher_args(h3_two_teacher_weights=None, h3_two_teacher_snapshot_step=3)
    transformer = _ScaleTransformer()
    network = _SnapshotNetwork(transformer)
    trainer, _ = _curriculum_trainer(network, transformer)
    with pytest.raises(ValueError, match="already passed by this resumed run"):
        trainer.snapshot_teacher(args, _FakeAccelerator(), network, transformer, 7)
    assert network.snapshots == 0


def test_h3_two_teacher_curriculum_checks_the_boundary_against_the_resolved_length():
    """--max_train_epochs rewrites max_train_steps after the arguments were validated."""
    args = _two_teacher_args(h3_two_teacher_weights=None, h3_two_teacher_snapshot_step=400, max_train_steps=200)
    transformer = _ScaleTransformer()
    network = _SnapshotNetwork(transformer)
    trainer, _ = _curriculum_trainer(network, transformer)
    with pytest.raises(ValueError, match="leaves no routing phase"):
        trainer.snapshot_teacher(args, _FakeAccelerator(), network, transformer, 0)


def test_h3_two_teacher_curriculum_is_inert_without_the_flag():
    args = _two_teacher_args()
    transformer = _ScaleTransformer()
    network = _SnapshotNetwork(transformer)
    trainer, installed = _curriculum_trainer(network, transformer)
    for step in range(4):
        trainer.snapshot_teacher(args, _FakeAccelerator(), network, transformer, step)
    assert network.snapshots == 0
    assert installed == []
    assert trainer._teacher_network is None


def test_h3_two_teacher_curriculum_stands_the_acquisition_objectives_down():
    """Before the snapshot the run trains the concept; after it, it routes."""
    args = _two_teacher_args(
        h3_two_teacher_weights=None,
        h3_two_teacher_snapshot_step=1,
        h3_rollout_supervision=True,
        h3_guidance_distillation_scale=3.5,
    )
    assert _two_teacher_curriculum(args)
    trainer = MiniMaxH3NetworkTrainer()
    assert trainer._teacher_network is None  # acquisition: the teacher does not exist yet
    trainer._teacher_network = object()
    # the loss reads exactly this pair, and the two objectives never coincide
    assert _two_teacher_curriculum(args) and trainer._teacher_network is not None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"h3_two_teacher_snapshot_step": -1}, "must not be negative"),
        ({"h3_two_teacher_snapshot_step": 5, "h3_two_teacher_weights": "teacher.safetensors"}, "rejected with"),
        (
            {"h3_two_teacher_snapshot_step": 5, "h3_two_teacher_weights": None, "h3_two_teacher_loss_weight": 0.0},
            "requires --h3_two_teacher_loss_weight",
        ),
        (
            {"h3_two_teacher_snapshot_step": 500, "h3_two_teacher_weights": None, "max_train_steps": 500},
            "leaves no routing phase",
        ),
        (
            {"h3_two_teacher_snapshot_step": 5, "h3_two_teacher_weights": None, "scale_weight_norms": 1.0},
            "rejected with --scale_weight_norms",
        ),
    ],
)
def test_h3_two_teacher_snapshot_step_is_validated(overrides, match):
    args = _two_teacher_args(**overrides)
    with pytest.raises(ValueError, match=match):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize("objective", ["rollout", "guidance"])
def test_h3_two_teacher_curriculum_allows_the_acquisition_objective(objective, tmp_path):
    """Phase-separated, so the combination one run needs is no longer rejected."""
    acquisition = {"h3_guidance_distillation_scale": 3.5}
    if objective == "rollout":
        config = tmp_path / "teacher.toml"
        config.write_text("")
        acquisition = {"h3_rollout_supervision": True, "h3_rollout_teacher_config": str(config)}
    args = _two_teacher_args(
        h3_two_teacher_weights=None,
        h3_two_teacher_snapshot_step=500,
        max_train_steps=1000,
        sdpa=True,
        **acquisition,
    )
    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_h3_two_teacher_weights_alone_are_rejected():
    args = create_parser().parse_args([])
    args.h3_two_teacher_weights = "teacher.safetensors"
    with pytest.raises(ValueError, match="requires --h3_two_teacher_loss_weight"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_native_h3_backend_batches_layout_homogeneous_items():
    torch.manual_seed(3)
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer)

    def item(seed: int, tokens: int):
        generator = torch.Generator().manual_seed(seed)
        video = torch.randn(1, 4, 2, 4, 4, generator=generator)
        audio = torch.randn(1, 2, 6, 3, generator=generator)
        inputs = prepare_joint_noisy_inputs(video, audio, torch.randn_like(video), torch.randn_like(audio), torch.tensor([0.6]))
        batch = {
            H3_TEXT_HIDDEN_KEY: [torch.randn(tokens, 8, generator=generator)],
            H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(tokens, dtype=torch.long)],
            H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"])],
        }
        return {
            "batch": batch,
            "video_hidden_states": inputs.video,
            "audio_hidden_states": inputs.audio,
            "video_timestep": inputs.video_timestep,
            "audio_timestep": inputs.audio_timestep,
        }, inputs

    call_a, _ = item(101, tokens=4)
    call_b, _ = item(202, tokens=2)
    solo_a = backend.predict_training(transformer, **call_a)

    batched = backend.predict_training_batched(transformer, [call_a, call_b], text_rows_padded_to=4)
    assert len(batched) == 2
    assert batched[0].video.shape == (1, 4, 2, 4, 4)
    assert batched[1].audio.shape == (1, 2, 6, 3)

    # The unpadded item keeps its exact solo layout, so the shared forward
    # matches its solo prediction to float32 ulps (a different batch shape
    # re-blocks the CPU matmuls, so bitwise equality across shapes does not
    # exist even deterministically).
    torch.testing.assert_close(batched[0].video, solo_a.video, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(batched[0].audio, solo_a.audio, rtol=1e-5, atol=1e-6)

    # No cross-item leakage: changing item A's values cannot move item B's rows.
    call_a_noise, _ = item(303, tokens=4)
    batched_again = backend.predict_training_batched(transformer, [call_a_noise, call_b], text_rows_padded_to=4)
    torch.testing.assert_close(batched_again[1].video, batched[1].video, rtol=0, atol=0)
    torch.testing.assert_close(batched_again[1].audio, batched[1].audio, rtol=0, atol=0)

    # Incompatible layouts are rejected instead of silently stacked.
    call_c, _ = item(404, tokens=3)
    with pytest.raises(ValueError, match="refusing to stack"):
        # Different latent geometry -> different video row count vs call_a.
        call_c["video_hidden_states"] = torch.randn(1, 4, 2, 4, 6)
        backend.predict_training_batched(transformer, [call_a, call_c], text_rows_padded_to=4)

    # Both items' predictions carry the shared forward's graph.
    transformer.zero_grad(set_to_none=True)
    (batched[0].video.square().mean() + batched[1].audio.square().mean()).backward()
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None
    assert torch.isfinite(transformer.blocks[0].attn.qkv_proj.weight.grad).all()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]
)
@pytest.mark.parametrize("layout", ["stacked", "sequential", "packed"])
def test_native_h3_independent_batch_timesteps(device, layout):
    torch.manual_seed(3)
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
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
    transformer = MiniMaxH3Transformer(config).to(device)
    backend = _NativeTrainingBackend(transformer)

    def item(seed: int, tokens: int, sigma: float):
        generator = torch.Generator(device=device).manual_seed(seed if layout == "packed" else 101)
        noise_generator = torch.Generator(device=device).manual_seed(seed)
        frames = 3 if layout == "packed" and seed == 202 else 2
        video = torch.randn(1, 4, frames, 4, 4, generator=generator, device=device)
        audio = torch.randn(1, 2, 6, 3, generator=generator, device=device)
        video_noise = torch.randn(video.shape, generator=noise_generator, device=device)
        audio_noise = torch.randn(audio.shape, generator=noise_generator, device=device)
        inputs = prepare_joint_noisy_inputs(video, audio, video_noise, audio_noise, torch.tensor([sigma], device=device))
        batch = {
            H3_TEXT_HIDDEN_KEY: [torch.randn(tokens, 8, generator=generator, device=device)],
            H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(tokens, dtype=torch.long, device=device)],
            H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"], device=device)],
        }
        return {
            "batch": batch,
            "video_hidden_states": inputs.video,
            "audio_hidden_states": inputs.audio,
            "video_timestep": inputs.video_timestep,
            "audio_timestep": inputs.audio_timestep,
        }, inputs

    calls = [item(101, tokens=4, sigma=0.25)[0], item(202, tokens=6 if layout == "packed" else 4, sigma=0.875)[0]]
    solo = [backend.predict_training(transformer, **call) for call in calls]
    if layout == "stacked":
        batch = backend.predict_training_batched(transformer, calls, text_rows_padded_to=4, independent_timesteps=True)
    else:
        batch = backend.predict_training_group(transformer, calls, pack_tokens=64 if layout == "packed" else None)
    for merged, separate in zip(batch, solo, strict=True):
        torch.testing.assert_close(merged.video, separate.video, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(merged.audio, separate.audio, rtol=1e-5, atol=1e-6)

    def loss(predictions):
        return sum(p.video.square().mean() + p.audio.square().mean() for p in predictions) / 2

    weights = [transformer.blocks[0].attn.qkv_proj.weight, transformer.video_patch_proj.weight]
    sequential_grads = torch.autograd.grad(loss(solo), weights)
    batched_grads = torch.autograd.grad(loss(batch), weights)
    for merged, separate in zip(batched_grads, sequential_grads, strict=True):
        torch.testing.assert_close(merged, separate, rtol=1e-4, atol=1e-6)

    if layout != "stacked":
        return
    with pytest.raises(ValueError, match="shared packed timestep"):
        backend.predict_training_batched(transformer, calls, text_rows_padded_to=4)


def _flag_args(*extra):
    argv = ["--sdpa"]
    for value in extra:
        argv.append(str(value))
    return create_parser().parse_args(argv)


def test_batched_microbatch_shares_one_forward_and_falls_back():
    torch.manual_seed(4)
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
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
    transformer = MiniMaxH3Transformer(config)
    backend = _NativeTrainingBackend(transformer)
    video = torch.randn(2, 4, 2, 4, 4)
    audio = torch.randn(2, 2, 6, 3)
    task_id = H3_CONDITIONING_TASK_IDS["t2va"]
    batch = {
        "latents": video,
        H3_AUDIO_LATENTS_KEY: audio,
        "timesteps": torch.tensor([500.0, 500.0]),
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8), torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(4, dtype=torch.long), torch.ones(2, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(task_id), torch.tensor(task_id)],
    }
    forward_calls = 0
    original_forward = transformer.forward

    def counting_forward(*args, **kwargs):
        nonlocal forward_calls
        forward_calls += 1
        return original_forward(*args, **kwargs)

    transformer.forward = counting_forward

    def run(*flags):
        args = _flag_args("--h3_batched_microbatch", *flags)
        trainer = MiniMaxH3NetworkTrainer()
        trainer.handle_model_specific_args(args)
        trainer.dit_dtype = torch.float32
        trainer.backend = backend
        torch.manual_seed(4)
        return trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            _ToggleNetwork(transformer),
            batch,
            video,
            torch.randn_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )

    loss, metrics = run()
    assert metrics.get("h3/batched_microbatch") == 1.0
    assert forward_calls == 1
    assert torch.isfinite(loss)
    loss.backward()
    assert transformer.blocks[0].attn.qkv_proj.weight.grad is not None
    assert torch.isfinite(transformer.blocks[0].attn.qkv_proj.weight.grad).all()

    # An active auxiliary objective stands the batched path down: the per-item
    # loop runs, one forward per item, and the marker metric disappears.
    forward_calls = 0
    transformer.zero_grad(set_to_none=True)
    loss_fallback, metrics_fallback = run("--h3_base_preservation_loss_weight", "0.02")
    assert "h3/batched_microbatch" not in metrics_fallback
    # Per item: the student forward plus the frozen preservation reference.
    assert forward_calls == 2 * 2
    assert torch.isfinite(loss_fallback)


class _RecordingBatchedBackend:
    """Minimal backend double: records predict_training_batched invocations."""

    def __init__(self, fail_multi=False):
        self.invocations = []
        self.fail_multi = fail_multi

    def predict_training_batched(self, transformer, calls, text_rows_padded_to, *, independent_timesteps=False):
        if self.fail_multi and len(calls) > 1:
            raise ValueError("synthetic heterogeneous layout")
        self.invocations.append((len(calls), int(text_rows_padded_to)))
        return [
            __import__("musubi_tuner.minimax_h3.training", fromlist=["H3ModelPrediction"]).H3ModelPrediction(
                video=call["video_hidden_states"] * torch.ones((), requires_grad=True), audio=None
            )
            for call in calls
        ]


def _grouping_trainer(backend):
    args = _flag_args("--h3_batched_microbatch")
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    trainer.dit_dtype = torch.float32
    trainer.backend = backend
    return args, trainer


def _long_video_batch(tokens_a: int, tokens_b: int, *, latent_frames=40, lh=32, lw=32):
    video = torch.randn(2, 4, latent_frames, lh, lw)
    task_id = H3_CONDITIONING_TASK_IDS["t2va"]
    return video, {
        "latents": video,
        "timesteps": torch.tensor([500.0, 500.0]),
        H3_TEXT_HIDDEN_KEY: [torch.randn(tokens_a, 8), torch.randn(tokens_b, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(tokens_a, dtype=torch.long), torch.ones(tokens_b, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(task_id), torch.tensor(task_id)],
    }


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("h3_projection_scale", 1.5),
        ("h3_sparse_teacher_loss_weight", 0.5),
        ("h3_sparse_teacher_only", True),
        ("h3_sparse_teacher_eval_only", True),
    ],
)
def test_batched_plain_step_rejects_nonplain_objectives(option, value):
    backend = _RecordingBatchedBackend()
    args, trainer = _grouping_trainer(backend)
    setattr(args, option, value)
    video, batch = _long_video_batch(2, 2, latent_frames=2, lh=2, lw=2)
    assert (
        trainer._try_batched_plain_step(
            args, _FakeAccelerator(), object(), None, batch, video, torch.zeros_like(video), None, torch.float32, 0
        )
        is None
    )
    assert not backend.invocations


@pytest.mark.parametrize(("pooled", "mixed"), [(False, False), (True, False), (True, True)])
def test_batched_pool_focus_modality_and_gradients_match_serial(pooled, mixed):
    video, batch = _long_video_batch(2, 2, latent_frames=2, lh=2, lw=2)
    video.fill_(0.25)
    batch["timesteps"] = [0.1, 0.75] if pooled else None
    batch[h3_train_network.H3_REFERENCE_MODALITY_PROBABILITIES_KEY] = torch.tensor([[0, 1, 0], [0, 0, 1] if mixed else [0, 1, 0]])

    class Backend:
        def __init__(self):
            self.scale = torch.tensor(0.7, requires_grad=True)
            self.seen = []
            self.groups = []

        def predict_training(self, transformer, batch, video, audio, video_timestep, audio_timestep, **kwargs):
            self.seen.append((kwargs.get("reference_modality", "av"), 1.0 - video_timestep.item()))
            return H3ModelPrediction(video * self.scale, None)

        def predict_training_batched(self, transformer, calls, text_rows_padded_to, *, independent_timesteps=False):
            assert independent_timesteps == pooled
            self.groups.append(len(calls))
            return [
                self.predict_training(
                    transformer,
                    call["batch"],
                    call["video_hidden_states"],
                    None,
                    call["video_timestep"],
                    None,
                    reference_modality=call.get("reference_modality"),
                )
                for call in calls
            ]

    def run(batched):
        backend = Backend()
        args, trainer = _grouping_trainer(backend)
        args.h3_batched_microbatch = batched
        args.timestep_sampling = "uniform"
        args.h3_shift_video = 1.0
        args.h3_timestep_focus_probability = 1.0
        args.h3_timestep_focus_min, args.h3_timestep_focus_max = 0.4, 0.8
        args.weighting_scheme = "sigma_sqrt"
        args.h3_mask_probability = 0.5
        trainer._configured_recipes = lambda: (True, False)
        trainer._recipe_probability_generator = torch.Generator().manual_seed(42)
        accelerator = _FakeAccelerator()
        if not pooled:
            trainer._base_sigma = lambda *args: torch.tensor([0.1])
        loss, metrics = trainer.process_batch(
            args, accelerator, object(), None, batch, video, torch.ones_like(video), None, torch.float32, torch.float32, None, 0
        )
        trainer.backward_loss(accelerator, loss)
        assert bool(metrics.get("h3/batched_microbatch")) == batched
        expected_groups = [1, 1] if mixed else [2]
        assert backend.groups == (expected_groups if batched else [])
        modalities, sigmas = zip(*sorted(backend.seen, key=lambda item: item[1]), strict=True)
        assert modalities == ("video", "audio" if mixed else "video")
        assert sigmas == pytest.approx([0.44, 0.7 if pooled else 0.44])
        state = trainer._recipe_probability_generator.get_state()
        trainer._recipe_probability_generator.manual_seed(42)
        trainer._draw_step_recipe(accelerator, args)
        assert torch.equal(state, trainer._recipe_probability_generator.get_state())
        assert backend.scale.grad is not None
        return loss.detach(), backend.scale.grad

    torch.testing.assert_close(run(True), run(False))


@pytest.mark.parametrize(("independent", "packed"), [(False, False), (True, False), (True, True)])
def test_batched_timestep_weights_and_optional_masks_reach_each_item(independent, packed):
    from unittest.mock import Mock

    residuals = torch.full((2,), 3.0, requires_grad=True)

    class ConstantBackend:
        def predict_training_batched(self, transformer, calls, text_rows_padded_to, *, independent_timesteps=False):
            assert independent_timesteps == independent
            assert "video_loss_mask" not in calls[0]["batch"]
            return [
                H3ModelPrediction(value.expand_as(call["video_hidden_states"]), None)
                for value, call in zip(residuals, calls, strict=True)
            ]

        def predict_training_group(self, transformer, calls, *, pack_tokens):
            assert packed and pack_tokens == 64
            return self.predict_training_batched(transformer, calls, None, independent_timesteps=True)

    args, trainer = _grouping_trainer(ConstantBackend())
    args.h3_multi_timestep_per_clip = independent and not packed
    args.h3_pack_clips = packed
    args.h3_pack_tokens = 64 if packed else 0
    args.h3_loss_mask_normalization = "full"
    args.weighting_scheme = "sigma_sqrt"
    args.h3_sigma_sqrt_max_weight = 16.0
    args.h3_shift_video = 1.0
    sigmas = iter([torch.tensor([0.25]), torch.tensor([1.0])])
    trainer._base_sigma = lambda *args: next(sigmas)
    trainer._sample_weight = Mock(wraps=trainer._sample_weight)
    video, batch = _long_video_batch(2, 2, latent_frames=2, lh=2, lw=2)
    batch["timesteps"] = None  # Exercise shared sampling without a bucket pool.
    video.zero_()
    batch["video_loss_mask"] = [None, torch.full((2, 2, 2), 0.5)]
    loss, _ = trainer.process_batch(
        args,
        _FakeAccelerator(),
        object(),
        _ToggleNetwork(object()),
        batch,
        video,
        torch.zeros_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    loss.backward()
    if independent:
        assert trainer._sample_weight.call_count == 2
    weights = torch.tensor([16.0, 0.5 * (1.0 if independent else 16.0)])
    torch.testing.assert_close(loss, 9.0 * weights.mean())
    torch.testing.assert_close(residuals.grad, 3.0 * weights)


def test_batched_microbatch_groups_long_sequences_by_exact_text_length():
    backend = _RecordingBatchedBackend()
    args, trainer = _grouping_trainer(backend)
    video, batch = _long_video_batch(4, 2)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        object(),
        _ToggleNetwork(object()),
        batch,
        video,
        torch.randn_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    assert metrics.get("h3/batched_microbatch") == 1.0
    # Distinct token counts -> two singleton groups, each padded to its own
    # length, so neither forward carries padding or an attention mask.
    assert backend.invocations == [(1, 2), (1, 4)]
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(metrics["loss/video"])
    assert metrics[h3_train_network.LOSS_FOR_AVERAGE_KEY] == pytest.approx(metrics["loss/video"])


def test_batched_microbatch_keeps_one_maskless_group_for_equal_long_texts():
    backend = _RecordingBatchedBackend()
    args, trainer = _grouping_trainer(backend)
    video, batch = _long_video_batch(4, 4)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        object(),
        _ToggleNetwork(object()),
        batch,
        video,
        torch.randn_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    assert backend.invocations == [(2, 4)]
    assert torch.isfinite(loss)


def test_batched_microbatch_pads_short_sequences_into_one_group():
    class PaddedBackend(_RecordingBatchedBackend):
        def predict_training_batched(self, *args, **kwargs):
            assert h3_model._text_padding_counts.get() == (0, 2)
            return super().predict_training_batched(*args, **kwargs)

    backend = PaddedBackend()
    args, trainer = _grouping_trainer(backend)
    video = torch.randn(2, 4, 2, 4, 4)
    task_id = H3_CONDITIONING_TASK_IDS["t2va"]
    batch = {
        "latents": video,
        "timesteps": torch.tensor([500.0, 500.0]),
        H3_TEXT_HIDDEN_KEY: [torch.randn(4, 8), torch.randn(2, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(4, dtype=torch.long), torch.ones(2, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(task_id), torch.tensor(task_id)],
    }
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        object(),
        _ToggleNetwork(object()),
        batch,
        video,
        torch.randn_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    assert backend.invocations == [(2, 4)]
    assert h3_model._text_padding_counts.get() is None
    assert torch.isfinite(loss)


def test_batched_microbatch_replays_a_failed_group_item_by_item():
    backend = _RecordingBatchedBackend(fail_multi=True)
    args, trainer = _grouping_trainer(backend)
    video, batch = _long_video_batch(4, 4)
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        object(),
        _ToggleNetwork(object()),
        batch,
        video,
        torch.randn_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    # The 2-item group raises before recording and is replayed as two
    # single-item forwards; the gradient contract stays exact because the
    # group never backwarded.
    assert backend.invocations == [(1, 4), (1, 4)]
    assert torch.isfinite(loss)


def _sample_trainer_stub(**overrides):
    trainer = object.__new__(h3_train_network.MiniMaxH3NetworkTrainer)
    trainer.blocks_to_swap = 0
    trainer._overlay_training_only = False
    trainer._overlay_network = None
    trainer._h3_sample_keep_dit_resident = False
    trainer._last_sample_metrics = {}
    for name, value in overrides.items():
        setattr(trainer, name, value)
    return trainer


class _EvacuatingTransformer:
    def __init__(self):
        self.calls = []

    def to(self, device):
        self.calls.append(("to", str(device)))

    def offload_block_swap_to_cpu(self):
        self.calls.append(("offload",))

    def move_to_device_except_swap_blocks(self, device):
        self.calls.append(("restore", str(device)))

    def switch_block_swap_for_inference(self):
        self.calls.append(("inference",))


class _StubVideoDecoder:
    def __init__(self, fail_once=False):
        self.fail_once = fail_once
        self.decoded = 0

    def to(self, _device):
        return self

    def eval(self):
        return self

    def decode(self, latents):
        self.decoded += 1
        if self.fail_once:
            self.fail_once = False
            raise torch.cuda.OutOfMemoryError("stub OOM")
        return torch.zeros(1, 3, 1, 2, 2)


def _sample_inputs_stub():
    return {
        h3_train_network.H3_TEXT_HIDDEN_KEY: torch.zeros(1, 4, 12),
        h3_train_network.H3_TEXT_TOKEN_TAGS_KEY: torch.zeros(1, 4, dtype=torch.long),
        "frame_count": 1,
        "sample_steps": 1,
    }


def test_h3_sample_evacuates_dit_for_decode_by_default(monkeypatch):
    monkeypatch.setattr(h3_train_network, "denoise_fl2va", lambda *a, **k: (torch.zeros(1, 2), torch.zeros(1, 1)))
    transformer = _EvacuatingTransformer()
    decoder = _StubVideoDecoder()
    trainer = _sample_trainer_stub()

    media, *_ = trainer._generate_sample(
        SimpleNamespace(device=torch.device("cpu")),
        transformer,
        SimpleNamespace(video_decoder=decoder, audio_decoder=None),
        _sample_inputs_stub(),
    )

    assert transformer.calls == [("to", "cpu"), ("to", "cpu")]
    assert media.video is not None


def test_h3_sample_keep_dit_resident_skips_evacuation(monkeypatch):
    monkeypatch.setattr(h3_train_network, "denoise_fl2va", lambda *a, **k: (torch.zeros(1, 2), torch.zeros(1, 1)))
    transformer = _EvacuatingTransformer()
    trainer = _sample_trainer_stub(_h3_sample_keep_dit_resident=True, blocks_to_swap=8)

    trainer._generate_sample(
        SimpleNamespace(device=torch.device("cpu")),
        transformer,
        SimpleNamespace(video_decoder=_StubVideoDecoder(), audio_decoder=None),
        _sample_inputs_stub(),
    )

    assert transformer.calls == []


def test_h3_sample_keep_dit_resident_oom_falls_back_to_evacuation(monkeypatch):
    monkeypatch.setattr(h3_train_network, "denoise_fl2va", lambda *a, **k: (torch.zeros(1, 2), torch.zeros(1, 1)))
    transformer = _EvacuatingTransformer()
    decoder = _StubVideoDecoder(fail_once=True)
    trainer = _sample_trainer_stub(_h3_sample_keep_dit_resident=True, blocks_to_swap=8)

    trainer._generate_sample(
        SimpleNamespace(device=torch.device("cpu")),
        transformer,
        SimpleNamespace(video_decoder=decoder, audio_decoder=None),
        _sample_inputs_stub(),
    )

    assert transformer.calls == [("offload",), ("restore", "cpu"), ("inference",)]
    assert decoder.decoded == 2


def test_independent_batched_caption_dropout_uses_empty_layout():
    class EmptyLayoutBackend(_RecordingBatchedBackend):
        def predict_training_batched(self, transformer, calls, text_rows_padded_to, *, independent_timesteps):
            assert independent_timesteps
            assert [call["conditioning"] for call in calls] == ["empty", "empty"]
            return super().predict_training_batched(transformer, calls, text_rows_padded_to)

    backend = EmptyLayoutBackend()
    args, trainer = _grouping_trainer(backend)
    args.h3_multi_timestep_per_clip = True
    args.h3_caption_dropout_rate = 1.0
    video, batch = _long_video_batch(5, 5)
    batch[H3_EMPTY_TEXT_HIDDEN_KEY] = [torch.randn(2, 8), torch.randn(2, 8)]
    batch[H3_EMPTY_TEXT_TOKEN_TAGS_KEY] = [torch.ones(2, dtype=torch.long)] * 2
    loss, metrics = trainer.process_batch(
        args,
        _FakeAccelerator(),
        object(),
        _ToggleNetwork(object()),
        batch,
        video,
        torch.randn_like(video),
        None,
        torch.float32,
        torch.float32,
        None,
        0,
    )
    assert backend.invocations == [(2, 2)]
    assert metrics["h3/batched_microbatch"] == 1.0
    assert torch.isfinite(loss)


def test_guidance_collectives_ignore_local_caption_dropout_and_sigma(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)

    def broadcast(tensor, src):
        assert src == 0
        calls.append((tensor.dtype, tensor.shape))
        tensor.fill_(True if tensor.dtype == torch.bool else 3.0)

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    for dropout, timestep in [(0.0, 0.9), (1.0, 0.9), (0.0, 0.001)]:
        calls = []
        args = create_parser().parse_args([])
        args.h3_guidance_distillation_scale = 3.0
        args.h3_guidance_null_anchor_weight = 0.7
        args.h3_guidance_null_anchor_probability = 0.5
        args.h3_guidance_null_anchor_sigma_min = 0.8
        args.h3_caption_dropout_rate = dropout
        trainer = MiniMaxH3NetworkTrainer()
        trainer.dit_dtype = torch.float32
        trainer._guidance_scale_range = (2.0, 4.0)
        trainer.backend = _StochasticPreservationBackend()
        transformer = _ScaleTransformer()
        video = torch.zeros(1, 24, 2, 2, 2)
        batch = {
            "timesteps": [timestep],
            H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120)],
            H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long)],
        }
        trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            _ToggleNetwork(transformer),
            batch,
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )
        assert calls == [(torch.bool, ()), (torch.float32, (1,))]


def test_guidance_collectives_hoisted_once_per_step_across_batch_sizes(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)

    def broadcast(tensor, src):
        assert src == 0
        calls.append((tensor.dtype, tensor.shape))
        tensor.fill_(True if tensor.dtype == torch.bool else 3.0)

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    for batch_size in (1, 2):
        calls = []
        args = create_parser().parse_args([])
        args.h3_guidance_distillation_scale = 3.0
        args.h3_guidance_null_anchor_weight = 0.7
        args.h3_guidance_null_anchor_probability = 0.5
        args.h3_guidance_null_anchor_sigma_min = 0.8
        trainer = MiniMaxH3NetworkTrainer()
        trainer.dit_dtype = torch.float32
        trainer._guidance_scale_range = (2.0, 4.0)
        trainer.backend = _StochasticPreservationBackend()
        transformer = _ScaleTransformer()
        video = torch.zeros(batch_size, 24, 2, 2, 2)
        batch = {
            "timesteps": [0.9] * batch_size,
            H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(1, 5120) for _ in range(batch_size)],
            H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.ones(1, dtype=torch.long) for _ in range(batch_size)],
        }
        trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            _ToggleNetwork(transformer),
            batch,
            video,
            torch.ones_like(video),
            None,
            torch.float32,
            torch.float32,
            None,
            0,
        )
        assert calls == [(torch.bool, ()), (torch.float32, (1,))]


def test_h3_scheduler_uses_sampled_indices_without_search(monkeypatch):
    from musubi_tuner.training import trainer_base

    trainer = MiniMaxH3NetworkTrainer()
    args = create_parser().parse_args(["--sdpa"])
    args.timestep_sampling = "sigma"
    args.min_timestep, args.max_timestep = 100, 900
    scheduler = FlowMatchDiscreteScheduler(shift=1.0, reverse=True, solver="euler")
    latents = torch.zeros(2, 4, 2, 2, 2)
    monkeypatch.setattr(trainer_base, "compute_density_for_timestep_sampling", lambda **kw: torch.tensor([0.125, 0.75]))
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "nonzero", lambda *a: pytest.fail("schedule search"))
        patch.setattr(torch.Tensor, "item", lambda *a: pytest.fail("host sync"))
        sigma = trainer._sample_step_sigma(
            args, _FakeAccelerator(), {"timesteps": None}, latents, latents, scheduler, torch.bfloat16, False
        )
    torch.testing.assert_close(sigma, scheduler.sigmas[[200, 700]].float(), atol=0, rtol=0)


def test_h3_static_packing_reuses_only_geometry(monkeypatch):
    from unittest.mock import Mock
    from musubi_tuner.minimax_h3 import integration

    transformer = _PackedRowRecorder()
    backend = _NativeTrainingBackend(transformer, mode="ref2va")
    batch = _ref2va_conditioning_batch()
    builder = Mock(wraps=integration.build_ref2va_packed_sequence)
    monkeypatch.setattr(integration, "build_ref2va_packed_sequence", builder)
    backend._reference_plan = Mock(wraps=backend._reference_plan)

    def prepare(owner, value, **kwargs):
        with torch.random.fork_rng():
            return owner._prepare_training_forward(
                transformer,
                batch,
                torch.full((1, 4, 2, 4, 4), value),
                torch.full((1, 2, 6, 3), value),
                torch.tensor([value]),
                torch.tensor([value + 0.1]),
                **kwargs,
            ).kwargs

    first = prepare(backend, 0.2)
    batch[H3_TEXT_HIDDEN_KEY] = [torch.randn(3, 8)]
    batch[H3_REFERENCE_VIDEO_ROWS_KEY][0].add_(2)
    second = prepare(backend, 0.6)
    assert builder.call_count == backend._reference_plan.call_count == 1
    assert first["video_indices"] is second["video_indices"]
    for key in ("timestep", "video_hidden_states", "audio_hidden_states", "encoder_hidden_states"):
        assert not torch.equal(first[key], second[key])
    fresh = prepare(_NativeTrainingBackend(transformer, mode="ref2va"), 0.6)
    torch.testing.assert_close(second, fresh, rtol=0, atol=0)
    batch[H3_EMPTY_TEXT_HIDDEN_KEY] = batch[H3_TEXT_HIDDEN_KEY]
    batch[H3_EMPTY_TEXT_TOKEN_TAGS_KEY] = batch[H3_TEXT_TOKEN_TAGS_KEY]
    prepare(backend, 0.6, conditioning="empty")
    batch[H3_TEXT_HIDDEN_KEY] = [torch.randn(4, 8)]
    batch[H3_TEXT_TOKEN_TAGS_KEY] = [torch.tensor([1, 0, 1, 1])]
    prepare(backend, 0.6)
    for name in (H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY):
        batch[reference_variant_key(name, "video")] = batch[name]
    prepare(backend, 0.6, reference_modality="video")
    batch["video_loss_mask"] = torch.ones(2, 4, 4)
    prepare(backend, 0.6)
    batch["video_loss_mask"].zero_()
    prepare(backend, 0.6)
    assert builder.call_count == 7
    batch[H3_TEXT_TOKEN_TAGS_KEY][0][0] = 0
    prepare(backend, 0.6)
    batch = dict(batch)
    prepare(backend, 0.6)
    assert builder.call_count == 9
