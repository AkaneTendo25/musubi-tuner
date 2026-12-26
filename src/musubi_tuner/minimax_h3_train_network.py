from __future__ import annotations

import argparse
import bisect
import contextlib
import copy
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
from multiprocessing import Value
from pathlib import Path
from types import SimpleNamespace

import toml
import torch
from accelerate import Accelerator
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load as load_safetensors, load_file, save as save_safetensors, save_file

from musubi_tuner import convert_lora
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.architectures import ARCHITECTURE_MINIMAX_H3, ARCHITECTURE_MINIMAX_H3_FULL
from musubi_tuner.hv_train_network import NetworkTrainer, setup_parser_common
from musubi_tuner.minimax_h3.architecture import (
    AUDIO_FLOW_SHIFT,
    AUDIO_LATENT_FPS,
    VIDEO_DIT_PATCH_SIZE,
    VIDEO_FLOW_SHIFT,
    VIDEO_FPS,
    VIDEO_LATENT_CHANNELS,
    align_frame_count,
    is_valid_frame_count,
    temporal_shape,
)
from musubi_tuner.minimax_h3.assets import default_text_encoder_assets
from musubi_tuner.minimax_h3.backend import (
    H3PairedConditioningUnsupportedError,
    H3TrainingBackend,
    create_conditioning_encoder,
    create_training_backend,
)
from musubi_tuner.minimax_h3.block_sparse_attention import DEFAULT_BLOCK
from musubi_tuner.minimax_h3.cache import (
    H3_AUDIO_LATENTS_KEY,
    H3_CONDITIONING_TASK_IDS,
    H3_CONDITIONING_TASK_KEY,
    H3_DOP_CONFIG_KEY,
    H3_DOP_TEXT_HIDDEN_KEY,
    H3_DOP_TEXT_TOKEN_TAGS_KEY,
    H3_EMPTY_TEXT_HIDDEN_KEY,
    H3_EMPTY_TEXT_TOKEN_TAGS_KEY,
    H3_MAX_CAPTION_TOKENS_KEY,
    H3_QWEN_CONTROL_VISUALS_KEY,
    H3_REFERENCE_KINDS_KEY,
    H3_REFERENCE_MODALITY_PROBABILITIES_KEY,
    H3_TEACHER_CONDITION_IDS as _TEACHER_CONDITION_IDS,
    H3_TEACHER_CONDITIONS_KEY as _TEACHER_ID_KEY,
    H3_TEACHER_HIDDEN_KEY as _TEACHER_HIDDEN_KEY,
    H3_TEACHER_TOKEN_TAGS_KEY as _TEACHER_TAGS_KEY,
    H3_TEXT_HIDDEN_KEY,
    H3_TEXT_TOKEN_TAGS_KEY,
    H3_TEXT_VISUAL_MAX_PIXELS_KEY,
    H3_VIDEO_GEOMETRY_KEY,
)
from musubi_tuner.minimax_h3.attn_vid_iso import (
    H3AttnVidIsoCollector,
    H3AttnVidIsoConfig,
    parse_attn_vid_iso_weights,
)
from musubi_tuner.minimax_h3.component_loader import load_audio_vae_decoder, load_video_vae_decoder
from musubi_tuner.minimax_h3.crepa import H3CREPA, H3CREPAConfig, parse_crepa_config
from musubi_tuner.minimax_h3.dataset import _modality_for_path, create_h3_dataset_group
from musubi_tuner.minimax_h3.image_training import H3_ONE_FRAME_TARGET_INDICES_KEY
from musubi_tuner.minimax_h3.one_frame import (
    H3_REFERENCE_ROUTES,
    H3_TARGET_NOISE_COUPLINGS,
    couple_target_slot_noise,
    parse_one_frame_options,
    route_keeps_dit_rows,
    route_presents_qwen_images,
    target_slot_output_paths,
    validate_reference_route,
    validate_target_noise_coupling,
)
from musubi_tuner.training.resume_utils import recover_global_step
from musubi_tuner.minimax_h3.dop import dop_config_identity
from musubi_tuner.minimax_h3.inference import (
    H3EncodedReferences,
    decode_latents_sequentially,
    denoise_fl2va,
    denoise_ref2va,
    encode_keyframe_images,
    encode_reference_media,
    prepare_keyframe_image,
    save_av_mp4,
)
from musubi_tuner.minimax_h3.masking import (
    CONDITIONING_MASK_BATCH_KEY as H3_CONDITIONING_MASK_KEY,
)
from musubi_tuner.minimax_h3.masking import (
    audio_mask_to_rows,
    rows_to_latent_video_mask,
    sample_audio_mask,
    sample_video_mask,
    video_mask_to_rows,
)
from musubi_tuner.minimax_h3.media import MediaAsset, MediaModality
from musubi_tuner.minimax_h3.model import MiniMaxH3TokenTag, batched_text_padding, h3_profile_scope
from musubi_tuner.minimax_h3.packing import AUDIO_CHANNELS, MiniMaxH3GuideGeometry
from musubi_tuner.minimax_h3.references import (
    REFERENCE_IMAGE_SHORT_EDGE,
    REFERENCE_IMAGE_SIZE_MODES,
    REFERENCE_VIDEO_FPS,
    REFERENCE_VIDEO_MAX_PIXELS,
    REFERENCE_VIDEO_SHORT_EDGE,
    prepare_references,
    validate_reference_video_fps,
    validate_reference_video_sizing,
)
from musubi_tuner.minimax_h3.sparse_attention import H3ReferenceSparseConfig, H3UniversalSparseRouter
from musubi_tuner.minimax_h3.rollout import (
    MAX_ROLLOUT_WINDOW,
    TEACHER_PRIVILEGE_CHANNELS,
    H3RolloutTeacherCache,
    batch_item_key,
    enable_item_keys,
    euler_advance,
    item_key_latent_caches,
    item_key_text_caches,
    rollout_base_sigmas,
    teacher_batch,
    preservation_density_compensation,
    teacher_match_diagnostics,
)
from musubi_tuner.minimax_h3.reamplify import (
    REAMPLIFY_AUTO,
    parse_reamplify_schedule,
    reamplify_target,
    resolve_reamplify_schedule,
)
from musubi_tuner.minimax_h3.rollout import (
    SIGMA_FLOOR as ROLLOUT_SIGMA_FLOOR,
)
from musubi_tuner.minimax_h3.marginal_repair import (
    H3CaptionAnchorPool,
    align_anchor_tags,
    anchor_hidden_states,
    caption_marginal_reference,
    guidance_recovered_target,
    interpolate_schedule,
    max_reference_fraction,
    parse_scale_schedule,
    scale_at,
    substituted_caption_batch,
    unbiased_caption_repair_loss,
)
from musubi_tuner.minimax_h3.training import (
    H3FusedArm,
    H3JointNoisyInputs,
    H3ModelPrediction,
    _broadcast_mask,
    cfg_zero_rescaled_empty,
    contrastive_guidance_target,
    guidance_consistent_prediction,
    guidance_scale_for_sigma,
    joint_prediction_loss,
    joint_teacher_match_loss,
    joint_velocity_loss,
    projection_guidance_target,
    prepare_joint_noisy_inputs,
    prepare_soar_auxiliary_inputs,
    shift_sigma,
    target_slot_losses,
    unshift_sigma,
)
from musubi_tuner.minimax_h3.validation import (
    H3ValidationAccumulator,
    image_validation_sigma,
    masked_squared_error_sum,
    preserve_rng_state,
    seed_validation_forward,
    validation_sigma_bins,
)
from musubi_tuner.training.accelerator_setup import collator_class
from musubi_tuner.training.sampling_prompts import load_prompts, should_sample_images
from musubi_tuner.training.timesteps import get_sigmas
from musubi_tuner.training.trainer_base import LOSS_FOR_AVERAGE_KEY
from musubi_tuner.training.validation import derive_validation_seed
from musubi_tuner.utils import model_utils, train_utils
from musubi_tuner.utils.device_utils import clean_memory_on_device

logger = logging.getLogger(__name__)


def guidance_field_preservation_loss(
    adapted_prompt: H3ModelPrediction,
    adapted_empty: H3ModelPrediction,
    base_prompt: H3ModelPrediction,
    base_empty: H3ModelPrediction,
    *,
    video_mask=None,
    audio_mask=None,
    video_sample_weight=None,
    audio_sample_weight=None,
    balance="token",
    mask_normalization="weighted",
    video_weight=1.0,
    audio_weight=1.0,
):
    """Measure drift of the adapted prompt-to-empty field from the frozen base field."""

    def difference(left, right, *, frozen=False):
        if left is None or right is None:
            return None
        value = left.float() - right.float()
        return value.detach() if frozen else value

    adapted_field = H3ModelPrediction(
        video=difference(adapted_prompt.video, adapted_empty.video),
        audio=difference(adapted_prompt.audio, adapted_empty.audio),
    )
    base_field = H3ModelPrediction(
        video=difference(base_prompt.video, base_empty.video, frozen=True),
        audio=difference(base_prompt.audio, base_empty.audio, frozen=True),
    )
    return joint_prediction_loss(
        adapted_field,
        base_field,
        video_mask=video_mask,
        audio_mask=audio_mask,
        video_sample_weight=video_sample_weight,
        audio_sample_weight=audio_sample_weight,
        balance=balance,
        mask_normalization=mask_normalization,
        video_weight=video_weight,
        audio_weight=audio_weight,
    )


def _field_preservation_active(args, conditioning: str, global_step: int) -> bool:
    steps = int(getattr(args, "h3_field_preservation_steps", 0) or 0)
    return (
        float(getattr(args, "h3_field_preservation_weight", 0.0) or 0.0) > 0
        and conditioning == "prompt"
        and (steps == 0 or global_step < steps)
    )


def _parse_cfg_consistency_scales(spec: str, flag_name: str) -> tuple[float, ...]:
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError(f"{flag_name} must be a comma-separated list of finite scales >= 1.0")
    try:
        values = tuple(float(piece.strip()) for piece in raw.split(",") if piece.strip())
    except ValueError as error:
        raise ValueError(f"{flag_name} must contain numeric scales >= 1.0; got {spec!r}") from error
    if not values or any(not math.isfinite(v) or v < 1.0 for v in values):
        raise ValueError(f"{flag_name} scales must be finite and >= 1.0; got {spec!r}")
    return values


def _eval_cfg_consistency_scale(
    base_sigma: torch.Tensor,
    schedule: tuple[float, ...],
    target: torch.Tensor,
) -> torch.Tensor:
    sigma = base_sigma.to(device=target.device, dtype=torch.float32).reshape(-1)
    n_bins = len(schedule)
    if n_bins == 1:
        scale = torch.full_like(sigma, float(schedule[0]))
    else:
        vals = torch.tensor(schedule, device=target.device, dtype=torch.float32)
        # Equal-width bin centers at (idx + 0.5) / n_bins, clamped without host sync.
        pos = (sigma * float(n_bins) - 0.5).clamp(0.0, float(n_bins - 1))
        lo = pos.floor().long().clamp(0, n_bins - 2)
        frac = (pos - lo.to(torch.float32)).clamp(0.0, 1.0)
        scale = ((1.0 - frac) * vals[lo] + frac * vals[lo + 1]).clamp_min(1.0)
    return scale.reshape(-1, *([1] * (target.ndim - 1)))


def _split_lora_lr_multiplier_entries(spec: str) -> list[str]:
    """Split a comma- or semicolon-delimited regex=mult spec outside brackets/braces/parens."""
    entries: list[str] = []
    buf: list[str] = []
    char_class_stage = 0  # 0=outside, 1=just saw '[', 2=just saw '[^', 3=inside body
    brace_depth = 0
    paren_depth = 0
    escaped = False
    for ch in spec:
        if escaped:
            buf.append(ch)
            escaped = False
            if char_class_stage in (1, 2):
                char_class_stage = 3
            continue
        if ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if char_class_stage > 0:
            buf.append(ch)
            if char_class_stage == 1:
                char_class_stage = 2 if ch == "^" else 3
            elif char_class_stage == 2:
                char_class_stage = 3
            elif ch == "]":
                char_class_stage = 0
            continue
        if ch == "[":
            char_class_stage = 1
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
            buf.append(ch)
        elif ch == "(":
            paren_depth += 1
            buf.append(ch)
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
            buf.append(ch)
        elif ch in (",", ";") and brace_depth == 0 and paren_depth == 0:
            item = "".join(buf).strip()
            if not item:
                raise ValueError(f"--h3_lora_lr_multipliers contains an empty entry in {spec!r}")
            entries.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if not tail:
        raise ValueError(f"--h3_lora_lr_multipliers contains an empty trailing entry in {spec!r}")
    entries.append(tail)
    return entries


def _parse_lora_lr_multipliers(spec: str | None) -> list[tuple[str, re.Pattern[str], float]]:
    """Parse --h3_lora_lr_multipliers into validated (pattern_str, regex, mult) rules."""
    raw = str(spec or "").strip()
    if not raw:
        return []
    rules: list[tuple[str, re.Pattern[str], float]] = []
    seen_patterns: set[str] = set()
    for entry in _split_lora_lr_multiplier_entries(raw):
        if "=" not in entry:
            raise ValueError(f"--h3_lora_lr_multipliers entry {entry!r} must have 'PATTERN=MULTIPLIER' syntax")
        pattern_str, mult_str = entry.rsplit("=", 1)
        pattern_str = pattern_str.strip()
        mult_str = mult_str.strip()
        if not pattern_str:
            raise ValueError(f"--h3_lora_lr_multipliers entry {entry!r} has an empty pattern")
        if pattern_str in seen_patterns:
            raise ValueError(f"--h3_lora_lr_multipliers contains duplicate pattern {pattern_str!r}")
        try:
            compiled = re.compile(pattern_str)
        except re.error as exc:
            raise ValueError(f"--h3_lora_lr_multipliers invalid regex {pattern_str!r}: {exc}") from exc
        try:
            mult = float(mult_str)
        except ValueError as exc:
            raise ValueError(f"--h3_lora_lr_multipliers invalid multiplier {mult_str!r} for pattern {pattern_str!r}") from exc
        if not math.isfinite(mult) or mult <= 0.0:
            raise ValueError(f"--h3_lora_lr_multipliers multiplier must be finite and > 0; got {mult!r} for {pattern_str!r}")
        seen_patterns.add(pattern_str)
        rules.append((pattern_str, compiled, mult))
    return rules


def _apply_lora_lr_multipliers(
    trainable_params,
    network,
    spec: str | None,
    default_lr: float,
):
    """Split optimizer parameter groups by non-overlapping regex LR multipliers on LoRA module names."""
    rules = _parse_lora_lr_multipliers(spec)
    if not rules:
        return trainable_params
    if network is None:
        raise ValueError("--h3_lora_lr_multipliers requires a trainable adapter network")
    if not trainable_params:
        raise ValueError("--h3_lora_lr_multipliers received empty trainable_params")

    param_to_rule: dict[int, int] = {}
    rule_module_counts = [0] * len(rules)
    unmatched_modules = 0

    unet_loras = getattr(network, "unet_loras", None)
    if unet_loras is not None:
        named_items = [
            (str(getattr(module, "lora_name", "") or getattr(module, "org_module_name", "")), list(module.parameters()))
            for module in unet_loras
        ]
    else:
        named_items = [(name, [param]) for name, param in network.named_parameters()]

    for name, params in named_items:
        matched_indices = [idx for idx, (_, regex, _) in enumerate(rules) if regex.search(name) is not None]
        if len(matched_indices) > 1:
            conflict = ", ".join(repr(rules[idx][0]) for idx in matched_indices)
            raise ValueError(f"--h3_lora_lr_multipliers module {name!r} matched multiple patterns: {conflict}")
        if len(matched_indices) == 1:
            rule_idx = matched_indices[0]
            rule_module_counts[rule_idx] += 1
            for param in params:
                param_to_rule[id(param)] = rule_idx
        else:
            unmatched_modules += 1

    unused_module_rules = [rules[idx][0] for idx, count in enumerate(rule_module_counts) if count == 0]
    if unused_module_rules:
        raise ValueError(
            "--h3_lora_lr_multipliers pattern(s) matched 0 adapter modules: " + ", ".join(repr(p) for p in unused_module_rules)
        )

    if not isinstance(trainable_params[0], dict):
        input_groups = [{"params": list(trainable_params), "lr": float(default_lr)}]
    else:
        input_groups = trainable_params

    groups: list[dict] = []
    rule_param_counts = [0] * len(rules)
    unmatched_param_count = 0
    seen_param_ids: set[int] = set()
    for group in input_groups:
        buckets: dict[int | None, list[torch.nn.Parameter]] = {}
        for param in group["params"]:
            pid = id(param)
            if pid in seen_param_ids:
                raise ValueError("--h3_lora_lr_multipliers received duplicate parameter across trainable_params")
            seen_param_ids.add(pid)
            ridx = param_to_rule.get(pid)
            buckets.setdefault(ridx, []).append(param)
        base_lr = float(group["lr"]) if "lr" in group and group["lr"] is not None else float(default_lr)
        ordered_keys: list[int | None] = ([None] if None in buckets else []) + [idx for idx in range(len(rules)) if idx in buckets]
        for ridx in ordered_keys:
            bucket_params = buckets[ridx]
            new_group = dict(group)
            new_group["params"] = bucket_params
            if ridx is None:
                unmatched_param_count += len(bucket_params)
                if "lr" not in new_group or new_group["lr"] is None:
                    new_group["lr"] = base_lr
            else:
                rule_param_counts[ridx] += len(bucket_params)
                new_group["lr"] = base_lr * float(rules[ridx][2])
            groups.append(new_group)

    unused_param_rules = [rules[idx][0] for idx, count in enumerate(rule_param_counts) if count == 0]
    if unused_param_rules:
        raise ValueError(
            "--h3_lora_lr_multipliers pattern(s) matched 0 trainable parameters: " + ", ".join(repr(p) for p in unused_param_rules)
        )

    summary_parts = [
        f"{rules[idx][0]}={rules[idx][2]:g} ({rule_module_counts[idx]} mods/{rule_param_counts[idx]} params)"
        for idx in range(len(rules))
    ]
    logger.info(
        "Applied --h3_lora_lr_multipliers (%d rules, %d unmatched default-1.0 modules / %d params, %d optimizer groups): %s",
        len(rules),
        unmatched_modules,
        unmatched_param_count,
        len(groups),
        "; ".join(summary_parts),
    )
    return groups


def _apply_token_refiner_lr_scale(
    trainable_params,
    network,
    scale: float,
    default_lr: float,
):
    """Split optimizer parameter groups so token_refiner adapter parameters use scaled LR."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"--h3_token_refiner_lr_scale must be finite and > 0; got {scale!r}")
    if scale == 1.0:
        return trainable_params
    if network is None:
        raise ValueError("--h3_token_refiner_lr_scale != 1.0 requires a trainable adapter network")

    refiner_param_ids: set[int] = set()
    unet_loras = getattr(network, "unet_loras", None)
    if unet_loras is not None:
        for module in unet_loras:
            name = str(getattr(module, "lora_name", "") or getattr(module, "org_module_name", ""))
            if "token_refiner" in name:
                for param in module.parameters():
                    refiner_param_ids.add(id(param))
    else:
        for name, param in network.named_parameters():
            if "token_refiner" in name:
                refiner_param_ids.add(id(param))

    if not refiner_param_ids:
        raise ValueError(
            "--h3_token_refiner_lr_scale != 1.0 requires trainable token_refiner adapter parameters "
            "(enable --h3_lora_token_refiner)"
        )

    if not trainable_params:
        raise ValueError("--h3_token_refiner_lr_scale != 1.0 received empty trainable_params")

    # Handle flat parameter list as a single implicit group.
    if not isinstance(trainable_params[0], dict):
        params = list(trainable_params)
        ordinary = [p for p in params if id(p) not in refiner_param_ids]
        refiner = [p for p in params if id(p) in refiner_param_ids]
        if not refiner:
            raise ValueError("--h3_token_refiner_lr_scale != 1.0 found no token_refiner parameters in trainable_params")
        groups = []
        if ordinary:
            groups.append({"params": ordinary, "lr": float(default_lr)})
        groups.append({"params": refiner, "lr": float(default_lr) * float(scale)})
        return groups

    groups = []
    matched_refiner = 0
    for group in trainable_params:
        params = list(group["params"])
        ordinary = [p for p in params if id(p) not in refiner_param_ids]
        refiner = [p for p in params if id(p) in refiner_param_ids]
        if ordinary:
            ordinary_group = dict(group)
            ordinary_group["params"] = ordinary
            groups.append(ordinary_group)
        if refiner:
            matched_refiner += len(refiner)
            refiner_group = dict(group)
            refiner_group["params"] = refiner
            base_lr = float(group["lr"]) if "lr" in group and group["lr"] is not None else float(default_lr)
            refiner_group["lr"] = base_lr * float(scale)
            groups.append(refiner_group)

    if matched_refiner == 0:
        raise ValueError("--h3_token_refiner_lr_scale != 1.0 found no token_refiner parameters in trainable_params")
    return groups


def cfg_consistency_loss(
    adapted_prompt: H3ModelPrediction,
    adapted_empty: H3ModelPrediction,
    base_prompt: H3ModelPrediction,
    base_sigma: torch.Tensor,
    *,
    video_scales: tuple[float, ...],
    audio_scales: tuple[float, ...],
    normalize: str = "inv_s",
    empty_fm_weight: float = 0.0,
    video_mask: torch.Tensor | None = None,
    audio_mask: torch.Tensor | None = None,
    video_sample_weight: torch.Tensor | None = None,
    audio_sample_weight: torch.Tensor | None = None,
    balance: str = "token",
    mask_normalization: str = "weighted",
    video_weight: float = 1.0,
    audio_weight: float = 1.0,
):
    """Reverse-distillation CFG-consistency / Inverted-CFG FM loss.

    With ``normalize="inv_s"`` (default), minimizes
    ``||(A(empty) + s(sigma) * (A(prompt) - A(empty)) - target) / s(sigma)||^2``
    keeping the gradient scale wrt ``A(prompt)`` at 1x across all sigma bins.
    With ``normalize="none"``, minimizes
    ``||A(empty) + s(sigma) * (A(prompt) - A(empty)) - target||^2``.
    When ``empty_fm_weight > 0``, adds ``empty_fm_weight * ||(A(empty) - target) / denom||^2``
    using the same normalization ``denom`` (``s(sigma)`` or ``1``) on the already-computed
    ``adapted_empty`` branch.
    """
    if normalize not in ("inv_s", "none"):
        raise ValueError(f"Unsupported cfg_consistency normalize mode: {normalize!r}")
    if not math.isfinite(empty_fm_weight) or empty_fm_weight < 0.0:
        raise ValueError(f"empty_fm_weight must be finite and non-negative, got {empty_fm_weight!r}")

    def combine(
        prompt_val: torch.Tensor | None,
        empty_val: torch.Tensor | None,
        base_val: torch.Tensor | None,
        scales: tuple[float, ...],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if prompt_val is None or empty_val is None or base_val is None:
            return None, None, None, None
        s = _eval_cfg_consistency_scale(base_sigma, scales, prompt_val)
        prompt_f = prompt_val.float()
        empty_f = empty_val.float()
        target_f = base_val.detach().float()
        if normalize == "inv_s":
            inv_s = 1.0 / s
            # (u + s * (c - u)) / s == c + ((1 - s) / s) * u; target == target_f / s
            pred = prompt_f + (inv_s - 1.0) * empty_f
            target = target_f * inv_s
            empty_pred = empty_f * inv_s if empty_fm_weight > 0.0 else None
            empty_target = target if empty_fm_weight > 0.0 else None
        else:
            pred = prompt_f + (s - 1.0) * (prompt_f - empty_f)
            target = target_f
            empty_pred = empty_f if empty_fm_weight > 0.0 else None
            empty_target = target_f if empty_fm_weight > 0.0 else None
        return pred, target, empty_pred, empty_target

    pred_v, tgt_v, empty_v, empty_tgt_v = combine(adapted_prompt.video, adapted_empty.video, base_prompt.video, video_scales)
    pred_a, tgt_a, empty_a, empty_tgt_a = combine(adapted_prompt.audio, adapted_empty.audio, base_prompt.audio, audio_scales)
    loss_kwargs = dict(
        video_mask=video_mask,
        audio_mask=audio_mask,
        video_sample_weight=video_sample_weight,
        audio_sample_weight=audio_sample_weight,
        balance=balance,
        mask_normalization=mask_normalization,
        video_weight=video_weight,
        audio_weight=audio_weight,
    )
    cfg_res = joint_prediction_loss(
        H3ModelPrediction(video=pred_v, audio=pred_a),
        H3ModelPrediction(video=tgt_v, audio=tgt_a),
        **loss_kwargs,
    )
    if empty_fm_weight > 0.0:
        empty_res = joint_prediction_loss(
            H3ModelPrediction(video=empty_v, audio=empty_a),
            H3ModelPrediction(video=empty_tgt_v, audio=empty_tgt_a),
            **loss_kwargs,
        )
        w = float(empty_fm_weight)
        return type(cfg_res)(
            loss=cfg_res.loss + w * empty_res.loss,
            video_loss=(
                cfg_res.video_loss + w * empty_res.video_loss
                if cfg_res.video_loss is not None and empty_res.video_loss is not None
                else cfg_res.video_loss
            ),
            audio_loss=(
                cfg_res.audio_loss + w * empty_res.audio_loss
                if cfg_res.audio_loss is not None and empty_res.audio_loss is not None
                else cfg_res.audio_loss
            ),
            video_elements=cfg_res.video_elements,
            audio_elements=cfg_res.audio_elements,
        )
    return cfg_res


def _parse_h3_sparse_teacher_budgets(spec: str) -> tuple[int, ...]:
    if not spec.strip():
        return ()
    budgets = tuple(int(piece.strip()) for piece in spec.split(",") if piece.strip())
    if not budgets or any(budget <= 0 for budget in budgets):
        raise ValueError("H3 sparse teacher budgets must be positive comma-separated integers")
    return budgets


def _h3_reference_count(batch: dict[str, object]) -> int:
    value = batch.get(H3_REFERENCE_KINDS_KEY)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("H3 sparse teacher requires one reference-kind tensor per batch")
        value = value[0]
    if not isinstance(value, torch.Tensor) or value.numel() <= 0:
        raise ValueError("H3 sparse teacher requires non-empty reference-kind metadata")
    return int(value.numel())


def _teacher_conditioned(args, base_sigma: float) -> bool:
    return float(args.h3_teacher_condition_sigma_min) <= base_sigma <= float(args.h3_teacher_condition_sigma_max)


def _teacher_anchor_compensation(args) -> float:
    """Keep the anchor's expected share when the base-sigma sampler favors a focus band."""
    probability = float(args.h3_timestep_focus_probability)
    if probability <= 0:
        return 1.0
    minimum = float(args.h3_teacher_condition_sigma_min)
    maximum = float(args.h3_teacher_condition_sigma_max)
    anchor_width = minimum + 1.0 - maximum
    if anchor_width <= 0:
        return 1.0
    low = float(args.h3_timestep_focus_min)
    high = float(args.h3_timestep_focus_max)
    focused_width = max(0.0, min(minimum, high) - low) + max(0.0, high - max(maximum, low))
    focused_share = (1.0 - probability) * anchor_width + probability * focused_width / (high - low)
    return anchor_width / focused_share if focused_share > 0 else 1.0


def _teacher_flow_parts(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    mag_weight: float,
    dc_weight: float = 1.0,
    mask=None,
    sample_weight=None,
    mask_normalization: str = "weighted",
):
    """Return decomposed modality mean, numerator, active count, and mean denominator."""
    if pred.shape != target.shape:
        raise ValueError("H3 teacher prediction and target shapes differ")
    if mask_normalization not in ("weighted", "active", "full"):
        raise ValueError("unsupported H3 loss mask normalization")
    pred = pred.float()
    target = target.float()
    if mask is not None:
        mask = _broadcast_mask(mask, target).to(dtype=pred.dtype)
    elements = pred.numel() if mask is None else int((mask > 0).sum())
    denominator = float(pred.numel()) if mask is None or mask_normalization == "full" else mask.sum()
    if sample_weight is not None:
        if sample_weight.shape != (pred.shape[0],):
            raise ValueError("H3 teacher sample weighting must contain one value per batch item")
        sample = sample_weight.to(device=pred.device, dtype=pred.dtype).view(-1, *([1] * (pred.ndim - 1)))
    else:
        sample = None
    if dc_weight != 1.0:
        residual = pred - target
        axes = tuple(range(2, pred.ndim))
        residual_dc = (
            residual.mean(dim=axes, keepdim=True)
            if mask is None
            else (residual * mask).sum(dim=axes, keepdim=True) / mask.sum(dim=axes, keepdim=True).clamp_min(1)
        )
        pred = pred - (1.0 - math.sqrt(dc_weight)) * residual_dc
    if mask is not None:
        root_mask = mask.sqrt()
        pred = pred * root_mask
        target = target * root_mask
    if sample is not None:
        pred = pred * sample.sqrt()
        target = target * sample.sqrt()
    pred_norm = pred.flatten().norm()
    target_norm = target.flatten().norm()
    cosine = (torch.dot(pred.flatten(), target.flatten()) / (pred_norm * target_norm + 1e-12)).clamp(-1.0, 1.0)
    total = mag_weight * (pred_norm - target_norm).square() + 2 * pred_norm.detach() * target_norm * (1 - cosine)
    mean = (
        total / denominator.clamp_min(torch.finfo(torch.float32).tiny)
        if isinstance(denominator, torch.Tensor)
        else total / max(denominator, torch.finfo(torch.float32).tiny)
    )
    return mean, total, elements, denominator


def _teacher_flow_loss(
    pred: torch.Tensor, target: torch.Tensor, *, mag_weight: float, dc_weight: float = 1.0, mask=None
) -> torch.Tensor:
    return _teacher_flow_parts(pred, target, mag_weight=mag_weight, dc_weight=dc_weight, mask=mask)[0]


def _teacher_joint_loss(
    prediction,
    teacher,
    *,
    video_mask=None,
    audio_mask=None,
    video_sample_weight=None,
    audio_sample_weight=None,
    balance="modality",
    mask_normalization="weighted",
    video_weight=1.0,
    audio_weight=1.0,
    mag_weight=1.0,
    dc_weight=1.0,
):
    """Mirror H3 joint reduction while using the decoupled per-modality numerator."""
    zero = (prediction.video if prediction.video is not None else prediction.audio).sum() * 0.0

    def part(pred, target, mask, sample_weight, weight, *, dc):
        if pred is None or target is None or weight == 0:
            return zero, zero, 0, 0.0
        return _teacher_flow_parts(
            pred,
            target,
            mag_weight=mag_weight,
            dc_weight=dc,
            mask=mask,
            sample_weight=sample_weight,
            mask_normalization=mask_normalization,
        )

    vmean, vtotal, vcount, vdenom = part(
        prediction.video, teacher.video, video_mask, video_sample_weight, video_weight, dc=dc_weight
    )
    amean, atotal, acount, adenom = part(prediction.audio, teacher.audio, audio_mask, audio_sample_weight, audio_weight, dc=1.0)
    vw = video_weight if vcount else 0.0
    aw = audio_weight if acount else 0.0
    if vw + aw == 0:
        return zero, vmean, amean
    if balance == "modality":
        return (vw * vmean + aw * amean) / (vw + aw), vmean, amean
    if balance != "token":
        raise ValueError("unsupported H3 loss balance")
    denominator = vw * vdenom + aw * adenom
    return (
        (vw * vtotal + aw * atotal) / denominator.clamp_min(torch.finfo(torch.float32).tiny)
        if isinstance(denominator, torch.Tensor)
        else (vw * vtotal + aw * atotal) / max(denominator, torch.finfo(torch.float32).tiny),
        vmean,
        amean,
    )


_SAMPLE_KEYFRAME_ROWS = "_h3_keyframe_rows"
_SAMPLE_KEYFRAME_ANCHORS = "_h3_keyframe_anchors"


def _parse_one_frame_sample_options(value: str | None) -> tuple[int | tuple[int, ...], tuple[int, ...] | None]:
    try:
        return parse_one_frame_options(value)
    except ValueError as error:
        raise ValueError(f"MiniMax H3 sample --of: {error}") from error


def _one_frame_sample_inputs(parameter: dict) -> tuple[int, tuple[int, ...] | None, list[str]]:
    """Resolve ordered controls while keeping --i/--ei as aliases for the first two slots."""
    target_index, control_indices = _parse_one_frame_sample_options(parameter.get("one_frame"))
    controls = parameter.get("control_image_path")
    alias_controls = [path for path in (parameter.get("image_path"), parameter.get("end_image_path")) if path]
    if controls is not None and alias_controls:
        raise ValueError("MiniMax H3 one-frame sample cannot combine --ci with --i/--ei")
    if controls is None:
        controls = alias_controls
    if not controls and control_indices is None:
        return target_index, None, []
    if not isinstance(controls, list) or not controls or not all(isinstance(path, str) and path.strip() for path in controls):
        raise ValueError("MiniMax H3 one-frame FL2VA sample requires one or more control images (--ci, or --i/--ei)")
    if control_indices is None or len(control_indices) != len(controls):
        raise ValueError("MiniMax H3 one-frame sample requires one control_index per condition image")
    return target_index, control_indices, controls


def _require_one_frame_opt_in(args: argparse.Namespace, batch: dict, video_latents: torch.Tensor | None) -> None:
    slots = _one_frame_target_slot_count(batch)
    if "one_frame_target_index" not in batch and not slots:
        return
    if slots:
        if video_latents is None or video_latents.ndim != 5 or video_latents.shape[2] != slots:
            raise ValueError("MiniMax H3 one-frame target slots require one target latent frame per slot")
    elif video_latents is None or video_latents.ndim != 5 or video_latents.shape[2] != 1:
        raise ValueError("MiniMax H3 one-frame index metadata requires a single-frame target latent")
    if not getattr(args, "one_frame", False):
        raise ValueError("MiniMax H3 one-frame cache requires --one_frame")


def _one_frame_target_slot_count(batch: dict) -> int:
    """Number of one-frame target slots a batch carries; 0 for every other cache."""
    slots = batch.get(H3_ONE_FRAME_TARGET_INDICES_KEY)
    if slots is None:
        return 0
    if isinstance(slots, (list, tuple)):
        slots = slots[0]
    return int(slots.shape[-1])


def _require_slot_layouts_for_coupling(args: argparse.Namespace, layouts: tuple[tuple[int, ...], ...]) -> None:
    """Refuse a non-independent coupling when the training config declares no target slots."""
    coupling = getattr(args, "h3_target_noise_coupling", "independent")
    if coupling != "independent" and not layouts:
        raise ValueError(
            f"--h3_target_noise_coupling {coupling} applies to one-frame target slots, "
            "but no training dataset declares fp_1f_target_indices"
        )


def _target_slot_metrics(
    prediction: torch.Tensor | None,
    target: torch.Tensor | None,
    mask: torch.Tensor | None,
    slot_count: int,
    mask_normalization: str,
) -> dict[str, torch.Tensor]:
    """Per-slot velocity loss, ``loss/target_slot{k}``, for batches with two or more slots."""
    if slot_count < 2 or prediction is None or target is None:
        return {}
    return {
        f"loss/target_slot{slot}": value
        for slot, value in enumerate(target_slot_losses(prediction, target, mask, mask_normalization=mask_normalization))
    }


_DIRECT_SIGMA_SAMPLING = {
    "uniform",
    "sigmoid",
    "shift",
    "flux_shift",
    "qwen_shift",
    "krea2_shift",
    "ideogram4_shift",
    "logsnr",
    "qinglong_flux",
    "qinglong_qwen",
    "flux2_shift",
}

_H3_BASE_TIMESTEP_SAMPLING = {"sigma", "uniform", "sigmoid", "shift", "logsnr"}
_H3_IMAGE_TIMESTEP_SAMPLING = (
    "auto",
    "inherit",
    "sigma",
    "uniform",
    "sigmoid",
    "shift",
    "logsnr",
    "krea2_shift",
)


def _effective_image_timestep_sampling(args: argparse.Namespace) -> str:
    mode = getattr(args, "h3_image_timestep_sampling", "auto")
    if mode == "auto":
        explicit = getattr(args, "_h3_timestep_sampling_explicit", None)
        if explicit is None:
            explicit = args.timestep_sampling != "uniform"
        return args.timestep_sampling if explicit else "krea2_shift"
    return args.timestep_sampling if mode == "inherit" else mode


def _image_scheduler_args(args: argparse.Namespace) -> argparse.Namespace:
    scheduler_args = copy.copy(args)
    mode = _effective_image_timestep_sampling(args)
    # Preserve the historical fixed-shift route, including its ordering relative
    # to common timestep bounds and distribution-shape validation.
    if args.h3_image_flow_shift is not None and mode == "krea2_shift":
        mode = "shift"
        scheduler_args.discrete_flow_shift = args.h3_image_flow_shift
    else:
        scheduler_args.discrete_flow_shift = 1.0
    scheduler_args.timestep_sampling = mode
    return scheduler_args


def _image_needs_post_sampling_shift(args: argparse.Namespace) -> bool:
    return args.h3_image_flow_shift is not None and _effective_image_timestep_sampling(args) != "krea2_shift"


def read_config_from_file(
    args: argparse.Namespace, parser: argparse.ArgumentParser, argv: Sequence[str] | None = None
) -> argparse.Namespace:
    """Load common config while retaining whether H3's global sampler was explicitly selected."""
    command_line = tuple(sys.argv[1:] if argv is None else argv)
    explicit = any(
        action is not None and action.dest == "timestep_sampling"
        for value in command_line
        if value.startswith("-")
        for parsed in (parser._parse_optional(value),)
        if parsed is not None
        for action, *_ in (parsed if isinstance(parsed, list) else (parsed,))
    )
    if not args.config_file:
        args._h3_timestep_sampling_explicit = explicit
        return args

    config_path = args.config_file if args.config_file.endswith(".toml") else args.config_file + ".toml"
    if not os.path.exists(config_path):
        logger.info("%s not found.", config_path)
        raise SystemExit(1)
    logger.info("Loading settings from %s...", config_path)
    with open(config_path, "r", encoding="utf-8") as file:
        config = toml.load(file)
    flattened = {}
    for key, value in config.items():
        if isinstance(value, dict):
            flattened.update(value)
        else:
            flattened[key] = value
    explicit = explicit or "timestep_sampling" in flattened
    args = parser.parse_args(command_line, namespace=argparse.Namespace(**flattened))
    args.config_file = os.path.splitext(args.config_file)[0]
    logger.info(args.config_file)
    args._h3_timestep_sampling_explicit = explicit
    return args


_H3_LORA_TARGETS = ("attention", "mlp", "audio", "video", "token_refiner")
_H3_TRANSFORMER_BLOCKS = 50

# Kernel-name patterns that sort profiler rows into the categories of the ``--h3_profile_steps``
# table. Attention is matched first: cutlass-built fused attention kernels ("fmha_cutlassF...")
# also match the GEMM pattern and belong to attention, not to the projections around it. GEMM
# covers cuBLAS on Hopper ("nvjet_tst_...", "sm90_xmma_gemm_..."), Ampere ("ampere_bf16_...gemm",
# "gemmSN_..."), cutlass, gemv and hipBLASLt ("Cijk_..."); attention covers FA2/FA3 ("flash_fwd_kernel",
# "flash::...", "flash_bwd..."), cutlass/cuDNN fused attention and this repo's int8 and block-sparse
# kernels. The profile file lists the top kernels by name so a miss can be fixed from the artifact.
H3_PROFILE_CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "attention",
        re.compile(r"flash|fmha|fwd_kernel|bwd_kernel|cudnn.*attn|sdp|attention|block_sparse", re.IGNORECASE),
    ),
    ("gemm", re.compile(r"gemm|xmma|cutlass|matmul|nvjet|gemv|Cijk_", re.IGNORECASE)),
    ("swap", re.compile(r"Memcpy HtoD|Memcpy DtoH")),
)
H3_PROFILE_OTHER = "elementwise/other"
H3_PROFILE_IDLE = "idle"
H3_PROFILE_TOP_KERNELS = 30
H3_PROFILE_WAIT_STEPS = 2
H3_PROFILE_WARMUP_STEPS = 1


def h3_profile_category(name: str) -> str:
    for candidate, pattern in H3_PROFILE_CATEGORIES:
        if pattern.search(name):
            return candidate
    return H3_PROFILE_OTHER


def categorize_h3_profile_rows(rows) -> dict[str, tuple[float, int]]:
    """Aggregate ``(kernel_name, device_time_us[, launches])`` rows into ``{category: (time_us, kernels)}``.

    Every category of ``H3_PROFILE_CATEGORIES`` plus ``H3_PROFILE_OTHER`` is present in the
    result, in that order, even when it received nothing. The kernel count is of distinct rows."""
    totals: dict[str, list] = {name: [0.0, 0] for name, _ in H3_PROFILE_CATEGORIES}
    totals[H3_PROFILE_OTHER] = [0.0, 0]
    for row in rows:
        name, time_us = row[0], row[1]
        category = h3_profile_category(name)
        totals[category][0] += float(time_us)
        totals[category][1] += 1
    return {name: (time_us, count) for name, (time_us, count) in totals.items()}


def collect_h3_profile_rows(events, device_type: str) -> tuple[list[tuple[str, float, int]], float]:
    """Reduce a profiler's ``events()`` to ``(name, time_us, launches)`` kernel rows and the busy time.

    Only leaf device kernels count. ``record_function`` labels and the ``ProfilerStep#`` markers
    show up on the device timeline as *user annotations* spanning every kernel beneath them, and
    CPU-side ops (``aten::mm``, autograd nodes) carry the device time of the kernels they launch:
    either would count each kernel several times over, which is why ``key_averages()`` is not
    used here. Rows come back sorted by time, descending; the busy time is the union of the
    kernel intervals (``device_busy_us``). Without a device the ops' self CPU time stands in."""
    cuda_type = getattr(torch.autograd.DeviceType, "CUDA", None)
    totals: dict[str, list] = {}
    intervals = []
    for event in events:
        if getattr(event, "is_user_annotation", False) or getattr(event, "is_async", False):
            continue
        name = str(event.name)
        if name.startswith("ProfilerStep#"):
            continue
        time_range = getattr(event, "time_range", None)
        if device_type == "cuda":
            if getattr(event, "device_type", None) != cuda_type or time_range is None:
                continue
            time_us = float(time_range.end) - float(time_range.start)
        else:
            time_us = float(event.self_cpu_time_total)
        if time_range is not None:
            intervals.append((time_range.start, time_range.end))
        entry = totals.setdefault(name, [0.0, 0])
        entry[0] += time_us
        entry[1] += 1
    rows = sorted(((name, time_us, count) for name, (time_us, count) in totals.items()), key=lambda row: -row[1])
    return rows, device_busy_us(intervals)


def format_h3_profile_top_kernels(rows, limit: int = H3_PROFILE_TOP_KERNELS) -> str:
    """List the heaviest kernels with the category each was filed under, for fixing a miss offline."""
    ordered = sorted(rows, key=lambda row: -float(row[1]))[:limit]
    lines = [
        f"top {len(ordered)} kernels by device time (of {len(rows)} distinct)",
        f"{'total ms':>10} {'launches':>8}  {'category':<18} name",
    ]
    for row in ordered:
        name, time_us = row[0], float(row[1])
        count = int(row[2]) if len(row) > 2 else 1
        lines.append(f"{time_us / 1000.0:>10.1f} {count:>8d}  {h3_profile_category(name):<18} {name}")
    return "\n".join(lines)


def device_busy_us(intervals) -> float:
    """Length of the union of ``(start_us, end_us)`` intervals.

    Kernels and host<->device copies run concurrently on different streams, so their
    durations sum to more than the time the device was busy; the union is the busy time."""
    busy = 0.0
    current_start = current_end = None
    for start, end in sorted((float(start), float(end)) for start, end in intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                busy += current_end - current_start
            current_start, current_end = start, end
        elif end > current_end:
            current_end = end
    if current_end is not None:
        busy += current_end - current_start
    return busy


H3_PROFILE_SCOPE_PREFIX = "h3."
H3_PROFILE_ROLE_PREFIX = "h3.forward."
H3_PROFILE_NO_SCOPE = "(no h3 scope)"
H3_PROFILE_PHASE_RECOMPUTE = "recompute"
H3_PROFILE_PHASE_BACKWARD = "backward"
H3_PROFILE_PHASE_BACKWARD_UNATTRIBUTED = "backward (unattributed)"
H3_PROFILE_PHASE_FORWARD_UNROLED = "forward (unroled)"
H3_PROFILE_PHASE_OTHER = "other"
H3_PROFILE_STEP_PREFIX = "ProfilerStep#"
H3_PROFILE_OPTIMIZER_PREFIX = "Optimizer.step"
_H3_PROFILE_BACKWARD_SCOPE = 1  # torch RecordScope.BACKWARD_FUNCTION, ``FunctionEvent.scope``


def _enclosing_annotations(annotations, intervals):
    """For every ``(start, end)`` in ``intervals`` the indices of the ``annotations`` enclosing it, outermost first.

    ``annotations`` are ``(start, end, name)``. One sweep in start order keeps a stack of the labels
    still open; a label is pushed once and popped once, and every interval filters the open stack
    for the labels that also end after it (a label that only partially overlaps an interval is not
    an enclosing one). Cost: the sort, O((n + m) log(n + m)) for n labels and m intervals, plus
    O(m * depth) for the per-interval filter, where depth is the label nesting (about six here)."""
    items = [(start, 0, -end, index) for index, (start, end, _) in enumerate(annotations)]
    items.extend((start, 1, -end, index) for index, (start, end) in enumerate(intervals))
    items.sort()
    stack: list[int] = []
    result: list[list[int]] = [[] for _ in intervals]
    for start, kind, negative_end, index in items:
        while stack and annotations[stack[-1]][1] <= start:
            stack.pop()
        if kind == 0:
            stack.append(index)
        else:
            end = -negative_end
            result[index] = [candidate for candidate in stack if annotations[candidate][1] >= end]
    return result


def _scope_and_role(annotations, enclosing) -> tuple[str | None, str | None]:
    """The innermost non-role ``h3.*`` label and the outermost ``h3.forward.<role>`` label."""
    scope = None
    role = None
    for index in enclosing:
        name = annotations[index][2]
        if name.startswith(H3_PROFILE_ROLE_PREFIX):
            if role is None:
                role = name[len(H3_PROFILE_ROLE_PREFIX) :]
        else:
            scope = name
    return scope, role


def _backward_node(event):
    """The autograd node (``scope == BACKWARD_FUNCTION``) a CPU op runs under, or ``None``."""
    seen = 0
    while event is not None and seen < 64:
        if getattr(event, "scope", 0) == _H3_PROFILE_BACKWARD_SCOPE:
            return event
        event = getattr(event, "cpu_parent", None)
        seen += 1
    return None


def attribute_h3_profile_scopes(events, device_type: str) -> dict:
    """Attribute every leaf kernel to the innermost ``h3.*`` label enclosing it, per phase.

    ``record_function`` labels show up on the device timeline as user annotations spanning the
    kernels launched under them; a kernel belongs to the innermost such label. The enclosing
    ``h3.forward.<role>`` label names the phase (``student``, ``teacher``, ``rollout``, ...).

    Everything outside a role is placed by the *backward window* of its step: from the end of the
    step's last role label to the start of its optimizer label (``Optimizer.step#...``) or, failing
    that, the end of the ``ProfilerStep#`` label (the whole trace when there is none). A labelled
    kernel inside the window ran in a checkpoint recompute, which re-enters the labels from inside
    backward; a labelled kernel outside every role and every window is ``forward (unroled)``. Both
    are time-window heuristics.

    An unlabelled kernel is a backward kernel when its launching CPU op runs under an autograd
    node, and is then charged to the label of the forward op that node differentiates (the node's
    ``(sequence_nr, fwd_thread)`` names that op). The launch link is the kernel's
    ``linked_correlation_id`` (torch >= 2.10) or the CPU runtime record sharing the kernel's
    correlation ``id`` (whose parent is the op); when no kernel of the trace links at all, the
    per-scope backward attribution is reported unavailable and the unlabelled kernels of every
    backward window go to one ``backward (unattributed)`` row instead of being guessed. What is
    left -- loss, optimizer, data movement -- is ``(no h3 scope)`` / ``other``.

    Returns ``{"rows": {(scope, phase): (time_us, launches, {category: time_us})}, "forwards":
    {role: count}, "labels": {(scope, phase): count}, "linked": bool}``; ``labels`` counts the
    annotations themselves, so ``launches / labels`` is the launch count per labelled region.
    Without a device the CPU ops stand in for kernels and the CPU-side labels for the device ones."""
    cuda_type = getattr(torch.autograd.DeviceType, "CUDA", None)
    on_device = device_type == "cuda"
    annotations: list[tuple[float, float, str]] = []
    cpu_annotations: dict[int, list[tuple[float, float, str]]] = {}
    step_spans: list[tuple[float, float]] = []
    optimizer_starts: list[float] = []
    kernels = []
    cpu_events: dict[int, object] = {}
    forward_ops: dict[tuple[int, int], object] = {}
    forwards: dict[str, int] = {}
    for event in events:
        name = str(event.name)
        time_range = getattr(event, "time_range", None)
        if time_range is None:
            continue
        span = (float(time_range.start), float(time_range.end))
        is_device = getattr(event, "device_type", None) == cuda_type
        if getattr(event, "is_user_annotation", False) or name.startswith(H3_PROFILE_STEP_PREFIX):
            if is_device != on_device:
                if not is_device and name.startswith(H3_PROFILE_SCOPE_PREFIX):
                    cpu_annotations.setdefault(int(getattr(event, "thread", 0) or 0), []).append((*span, name))
                continue
            if name.startswith(H3_PROFILE_STEP_PREFIX):
                step_spans.append(span)
            elif name.startswith(H3_PROFILE_OPTIMIZER_PREFIX):
                optimizer_starts.append(span[0])
            elif name.startswith(H3_PROFILE_SCOPE_PREFIX):
                annotations.append((*span, name))
                if name.startswith(H3_PROFILE_ROLE_PREFIX):
                    role = name[len(H3_PROFILE_ROLE_PREFIX) :]
                    forwards[role] = forwards.get(role, 0) + 1
                if not is_device:
                    cpu_annotations.setdefault(int(getattr(event, "thread", 0) or 0), []).append((*span, name))
            continue
        if not is_device:
            identifier = getattr(event, "id", None)
            if identifier is not None:
                cpu_events[int(identifier)] = event
        if getattr(event, "is_async", False):
            continue
        if not is_device:
            sequence_nr = int(getattr(event, "sequence_nr", -1) or -1)
            if sequence_nr >= 0 and getattr(event, "scope", 0) != _H3_PROFILE_BACKWARD_SCOPE:
                forward_ops.setdefault((sequence_nr, int(getattr(event, "thread", 0) or 0)), event)
        if on_device:
            if not is_device:
                continue
            time_us = span[1] - span[0]
        else:
            time_us = float(event.self_cpu_time_total)
        kernels.append((span, name, time_us, event))

    windows = _backward_windows(
        step_spans, [span for *span, name in annotations if name.startswith(H3_PROFILE_ROLE_PREFIX)], optimizer_starts
    )
    window_starts = [start for start, _ in windows]

    def in_backward_window(time_us: float) -> bool:
        index = bisect.bisect_right(window_starts, time_us) - 1
        return index >= 0 and time_us < windows[index][1]

    # Phase of every label: the role enclosing it, else recompute inside a backward window (a label
    # re-entered from inside backward), else forward (unroled). Counted per (scope, phase).
    labels: dict[tuple[str, str], int] = {}
    label_spans = [(start, end) for start, end, _ in annotations]
    for index, enclosed in enumerate(_enclosing_annotations(annotations, label_spans)):
        start, _, name = annotations[index]
        if name.startswith(H3_PROFILE_ROLE_PREFIX):
            continue
        _, role = _scope_and_role(annotations, [candidate for candidate in enclosed if candidate != index])
        if role is not None:
            phase = role
        else:
            phase = H3_PROFILE_PHASE_RECOMPUTE if in_backward_window(start) else H3_PROFILE_PHASE_FORWARD_UNROLED
        labels[(name, phase)] = labels.get((name, phase), 0) + 1

    enclosing = _enclosing_annotations(annotations, [span for span, *_ in kernels])
    # Forward ops referenced by backward nodes, labelled by their CPU-side annotations per thread.
    referenced: dict[int, list] = {}
    pending = []
    linked = not on_device and bool(kernels)
    for (span, name, time_us, event), enclosed in zip(kernels, enclosing):
        scope, role = _scope_and_role(annotations, enclosed)
        launcher = _kernel_launcher(event, cpu_events) if on_device else event
        linked = linked or launcher is not None
        node = _backward_node(launcher) if role is None and launcher is not None else None
        forward_op = None
        if node is not None and scope is None:
            key = (int(getattr(node, "sequence_nr", -1) or -1), int(getattr(node, "fwd_thread", 0) or 0))
            forward_op = forward_ops.get(key)
            if forward_op is not None:
                referenced.setdefault(int(getattr(forward_op, "thread", 0) or 0), []).append(forward_op)
        pending.append(
            (name, time_us, scope, role, launcher is not None, node is not None, in_backward_window(span[0]), forward_op)
        )
    forward_scopes: dict[int, str | None] = {}
    for thread, ops in referenced.items():
        thread_annotations = cpu_annotations.get(thread, [])
        spans = [(float(op.time_range.start), float(op.time_range.end)) for op in ops]
        for op, enclosed in zip(ops, _enclosing_annotations(thread_annotations, spans)):
            forward_scopes[id(op)] = _scope_and_role(thread_annotations, enclosed)[0]

    rows: dict[tuple[str, str], list] = {}
    for name, time_us, scope, role, has_launcher, under_node, in_window, forward_op in pending:
        if role is not None:
            phase = role
        elif scope is not None:
            phase = H3_PROFILE_PHASE_RECOMPUTE if (under_node or in_window) else H3_PROFILE_PHASE_FORWARD_UNROLED
        elif under_node:
            phase = H3_PROFILE_PHASE_BACKWARD
            if forward_op is not None:
                scope = forward_scopes.get(id(forward_op))
        elif in_window and not has_launcher:
            phase = H3_PROFILE_PHASE_BACKWARD_UNATTRIBUTED
        else:
            phase = H3_PROFILE_PHASE_OTHER
        entry = rows.setdefault((scope or H3_PROFILE_NO_SCOPE, phase), [0.0, 0, {}])
        entry[0] += time_us
        entry[1] += 1
        category = h3_profile_category(name)
        entry[2][category] = entry[2].get(category, 0.0) + time_us
    return {
        "rows": {key: (time_us, launches, categories) for key, (time_us, launches, categories) in rows.items()},
        "forwards": forwards,
        "labels": labels,
        "linked": linked,
        "optimizer_labelled": bool(optimizer_starts),
    }


def _kernel_launcher(kernel, cpu_events: dict[int, object]):
    """The CPU-side event a device kernel was launched from, or ``None`` when the trace has no link.

    torch >= 2.10 stamps ``linked_correlation_id`` (the launching op's ``id``) on the kernel event;
    older releases only give the kernel the CUPTI correlation ``id`` it shares with the CPU runtime
    record (``cudaLaunchKernel``), which the profiler nests under the op, so that record's parent
    chain leads to the op. Either way the caller walks ``cpu_parent`` upwards from here."""
    linked = getattr(kernel, "linked_correlation_id", 0) or 0
    if linked:
        launcher = cpu_events.get(int(linked))
        if launcher is not None:
            return launcher
    identifier = getattr(kernel, "id", None)
    if identifier is None:
        return None
    runtime = cpu_events.get(int(identifier))
    if runtime is None or runtime is kernel:
        return None
    # A CPU event sharing the kernel's correlation id is its CUDA runtime launch
    # record only if it looks like one and is nested under a launching op; an id
    # that merely collides with an unrelated CPU op must not name a launcher.
    if not _LAUNCH_RECORD.search(str(getattr(runtime, "name", ""))):
        return None
    if getattr(runtime, "cpu_parent", None) is None:
        return None
    return runtime


_LAUNCH_RECORD = re.compile(r"LaunchKernel|LaunchCooperativeKernel|cuLaunch|launch_kernel", re.IGNORECASE)


def _backward_windows(step_spans, role_spans, optimizer_starts) -> list[tuple[float, float]]:
    """Per step, the window after its last forward role and before its optimizer label (else its end).

    Steps are the ``ProfilerStep#`` spans, or one span over everything when the trace has none; a
    step with no role label has no backward window."""
    if not role_spans:
        return []
    if not step_spans:
        step_spans = [(float("-inf"), float("inf"))]
    role_ends = sorted(end for _, end in role_spans)
    optimizer_starts = sorted(optimizer_starts)
    windows = []
    for step_start, step_end in sorted(step_spans):
        index = bisect.bisect_right(role_ends, step_end) - 1
        if index < 0 or role_ends[index] < step_start:
            continue
        start = role_ends[index]
        optimizer_index = bisect.bisect_right(optimizer_starts, start)
        end = step_end
        if optimizer_index < len(optimizer_starts) and optimizer_starts[optimizer_index] < step_end:
            end = optimizer_starts[optimizer_index]
        if end > start:
            windows.append((start, end))
    return windows


def format_h3_profile_scopes(scopes: dict, wall_us: float, steps: int) -> str:
    """Render the per-scope table of :func:`attribute_h3_profile_scopes`."""
    steps = max(int(steps), 1)
    rows = sorted(scopes["rows"].items(), key=lambda item: -item[1][0])
    forwards = ", ".join(f"{role} {count}" for role, count in sorted(scopes["forwards"].items())) or "none labelled"
    header = (
        f"{'scope':<16} {'phase':<10} {'total ms':>10} {'ms/step':>9} {'share':>7} {'launches':>9} {'labels':>7} "
        f"{'gemm ms':>9} {'attn ms':>9} {'elem ms':>9} {'swap ms':>8}"
    )
    if scopes.get("linked", True):
        backward_note = "backward = charged to the label of the forward op its autograd node differentiates"
    else:
        backward_note = (
            "per-scope backward attribution is UNAVAILABLE on this torch (kernel events carry no launch link), so "
            "unlabelled kernels of each backward window are one 'backward (unattributed)' row"
        )
        if not scopes.get("optimizer_labelled", True):
            backward_note += (
                "; no Optimizer.step label was found, so each window runs to the end of its step and that row "
                "INCLUDES the optimizer's kernels"
            )
    lines = [
        (
            "device time by innermost h3.* scope and phase (a kernel belongs to the innermost label enclosing it on the "
            "device timeline; the phase is the enclosing h3.forward.<role> label; recompute detection is time-window "
            "based: a label re-entered after a step's last forward role and before its optimizer label is a recompute, "
            "one outside every role and window is 'forward (unroled)'; "
            f"{backward_note}; labels = entries of the label in that phase, so launches/labels is the launch count per "
            "labelled region)"
        ),
        f"forwards in the window: {forwards}",
        header,
    ]
    for (scope, phase), (time_us, launches, categories) in rows:
        share = time_us / wall_us if wall_us > 0 else 0.0
        label_count = scopes["labels"].get((scope, phase), 0)
        lines.append(
            f"{scope:<16} {phase:<10} {time_us / 1000.0:>10.1f} {time_us / 1000.0 / steps:>9.1f} {share:>6.1%} {launches:>9d} "
            f"{label_count:>7d} {categories.get('gemm', 0.0) / 1000.0:>9.1f} {categories.get('attention', 0.0) / 1000.0:>9.1f} "
            f"{categories.get(H3_PROFILE_OTHER, 0.0) / 1000.0:>9.1f} {categories.get('swap', 0.0) / 1000.0:>8.1f}"
        )
    return "\n".join(lines)


def format_h3_profile_table(
    categories: dict[str, tuple[float, int]], wall_us: float, steps: int, busy_us: float | None = None, note: str = ""
) -> str:
    """Render the per-category table.

    ``busy_us`` is the union of the kernel intervals (``device_busy_us``); idle is the wall time
    outside it. Category shares are of the wall time and can sum to more than the busy share,
    because kernels overlap across streams. Without ``busy_us`` the plain kernel-time sum stands
    in, which overstates busy time wherever streams overlap."""
    kernel_us = sum(time_us for time_us, _ in categories.values())
    if busy_us is None:
        busy_us = kernel_us
    rows = list(categories.items()) + [(H3_PROFILE_IDLE, (max(wall_us - busy_us, 0.0), 0))]
    steps = max(int(steps), 1)
    header = (
        f"profile of {steps} optimizer step(s){note}, wall {wall_us / 1000.0:.1f} ms ({wall_us / 1000.0 / steps:.1f} ms/step), "
        f"device busy {busy_us / 1000.0:.1f} ms as the union of kernel intervals, kernel durations sum to "
        f"{kernel_us / 1000.0:.1f} ms (the excess is cross-stream overlap)"
    )
    lines = [header, f"{'category':<18} {'total ms':>10} {'ms/step':>10} {'share':>7} {'kernels':>8}"]
    for name, (time_us, count) in rows:
        share = time_us / wall_us if wall_us > 0 else 0.0
        lines.append(f"{name:<18} {time_us / 1000.0:>10.1f} {time_us / 1000.0 / steps:>10.1f} {share:>6.1%} {count:>8d}")
    return "\n".join(lines)


class H3StepProfiler:
    """Profile ``active_steps`` optimizer steps with ``torch.profiler`` and report one table.

    ``step()`` is called once per optimizer step. The first ``H3_PROFILE_WAIT_STEPS`` steps are
    skipped (the first one carries lazy initialisation and compilation), the next
    ``H3_PROFILE_WARMUP_STEPS`` run the profiler with the trace discarded, and the following
    ``active_steps`` are recorded. The wall time of the recorded window is measured between
    device synchronisations at its two ends, and the idle row is the wall time outside the
    union of the kernel intervals. Once the table has been written the profiler is stopped and
    ``finished`` is set; ``abort()`` writes whatever the window holds when training ends first."""

    def __init__(self, active_steps: int, device: torch.device, output_path: Path) -> None:
        if active_steps <= 0:
            raise ValueError("H3StepProfiler needs a positive number of steps")
        self.active_steps = int(active_steps)
        self.device = device
        self.output_path = Path(output_path)
        self.finished = False
        self.table: str | None = None
        self._steps = 0
        self._window_start: float | None = None
        self._window_end: float | None = None
        self._rows: list[tuple[str, float, int]] | None = None
        self._scopes: dict | None = None
        self._busy_us: float = 0.0
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self._profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=H3_PROFILE_WAIT_STEPS, warmup=H3_PROFILE_WARMUP_STEPS, active=self.active_steps, repeat=1
            ),
            on_trace_ready=self._on_trace_ready,
            record_shapes=False,
        )

    @property
    def _first_active_step(self) -> int:
        return H3_PROFILE_WAIT_STEPS + H3_PROFILE_WARMUP_STEPS

    def start(self) -> None:
        self._profiler.start()

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def active_steps_done(self) -> int:
        return min(max(self._steps - self._first_active_step, 0), self.active_steps)

    def _on_trace_ready(self, profiler) -> None:
        events = profiler.events()
        self._rows, self._busy_us = collect_h3_profile_rows(events, self.device.type)
        self._scopes = attribute_h3_profile_scopes(events, self.device.type)

    def step(self) -> None:
        self._steps += 1
        if self._steps == self._first_active_step + self.active_steps:
            self._synchronize()
            self._window_end = time.perf_counter()
        self._profiler.step()
        if self._steps == self._first_active_step:
            self._synchronize()
            self._window_start = time.perf_counter()
        if self._rows is None:
            return
        self._finish("")

    def _wall_us(self) -> float:
        if self._window_start is None or self._window_end is None:
            return 0.0
        return max(self._window_end - self._window_start, 0.0) * 1e6

    def _finish(self, note: str, *, profiler_stopped: bool = False) -> None:
        steps = self.active_steps_done if note else self.active_steps
        self.table = format_h3_profile_table(categorize_h3_profile_rows(self._rows), self._wall_us(), steps, self._busy_us, note)
        if not profiler_stopped:
            self._profiler.stop()
        sections = [self.table]
        if self._scopes is not None:
            sections.append(format_h3_profile_scopes(self._scopes, self._wall_us(), steps))
        sections.append(format_h3_profile_top_kernels(self._rows))
        self._write("\n\n".join(sections))
        logger.info("--h3_profile_steps table (also written to %s):\n%s", self.output_path, self.table)

    def _write(self, text: str) -> None:
        self.finished = True
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(text + "\n", encoding="utf-8")

    def abort(self) -> None:
        """Training ended before the window completed: report what the window holds."""
        if self.finished:
            return
        if self._window_start is not None and self._window_end is None:
            self._synchronize()
            self._window_end = time.perf_counter()
        # Stopping inside the active phase delivers the partial trace to _on_trace_ready.
        self._profiler.stop()
        if self._rows is not None and self.active_steps_done > 0:
            self._finish(f" of the {self.active_steps} requested, INCOMPLETE", profiler_stopped=True)
            return
        message = (
            f"--h3_profile_steps {self.active_steps}: the profiling window never opened; training ended after "
            f"{self._steps} optimizer step(s) and the window starts after {self._first_active_step}"
        )
        self._write(message)
        logger.warning(message)


def _parse_block_sparse_block_shape(spec: str | None) -> tuple[int, int, int] | None:
    """Parse a frames,height,width tile whose product is the sparse block size."""
    if spec is None or not spec.strip():
        return None
    parts = spec.replace(" ", "").split(",")
    if len(parts) != 3:
        raise ValueError(f"--h3_block_sparse_block_shape must be frames,height,width, got {spec!r}")
    try:
        extents = tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError(f"--h3_block_sparse_block_shape must be three integers, got {spec!r}") from error
    if any(extent < 1 for extent in extents):
        raise ValueError(f"--h3_block_sparse_block_shape extents must be positive, got {spec!r}")
    if extents[0] * extents[1] * extents[2] != DEFAULT_BLOCK:
        raise ValueError(f"--h3_block_sparse_block_shape must multiply to the block size ({DEFAULT_BLOCK}), got {spec!r}")
    return extents


def _parse_h3_block_ranges(spec: str) -> tuple[int, ...]:
    """Parse a compact block selection such as ``0-7,16,24-31``."""
    selected: set[int] = set()
    for raw_piece in spec.split(","):
        piece = raw_piece.strip()
        if not piece:
            raise ValueError("H3 LoRA target contains an empty block selection")
        if "-" in piece:
            endpoints = piece.split("-", 1)
            if len(endpoints) != 2 or not all(endpoint.isdigit() for endpoint in endpoints):
                raise ValueError(f"invalid H3 LoRA block range {piece!r}")
            first, last = (int(endpoint) for endpoint in endpoints)
            if first > last:
                raise ValueError(f"H3 LoRA block range {piece!r} is descending")
            selected.update(range(first, last + 1))
        elif piece.isdigit():
            selected.add(int(piece))
        else:
            raise ValueError(f"invalid H3 LoRA block entry {piece!r}")
    if not selected:
        raise ValueError("H3 LoRA target must select at least one block")
    if max(selected) >= _H3_TRANSFORMER_BLOCKS:
        raise ValueError(f"H3 LoRA block indices must be between 0 and {_H3_TRANSFORMER_BLOCKS - 1}")
    return tuple(sorted(selected))


def _finish_previous_backward(transformer, defer_ring_writeback: bool) -> None:
    offloader = getattr(transformer, "offloader", None)
    finish = getattr(offloader, "finish_truncated_backward", None)
    if not callable(finish):
        return
    # Rank zero completed the reverse traversal. Only that slot may wait until
    # _begin_backward_arms, before the next block access. Truncated traversals,
    # classic swaps and accumulation policy changes still flush immediately.
    if defer_ring_writeback and getattr(offloader, "_pending_backward_rank", None) == 0:
        return
    finish(transformer.blocks)


def _parse_h3_lora_targets(spec: str | None) -> dict[str, tuple[int, ...] | None]:
    """Parse ``attention:0-13;mlp:3-5;audio`` into named target groups."""
    if spec is None:
        return {}
    selected: dict[str, tuple[int, ...] | None] = {}
    for raw_entry in spec.split(";"):
        entry = raw_entry.strip()
        if not entry:
            raise ValueError("--h3_lora_targets contains an empty target")
        name, separator, ranges = entry.partition(":")
        name = name.strip()
        if name not in _H3_LORA_TARGETS:
            raise ValueError(f"unknown H3 LoRA target {name!r}; choose from {', '.join(_H3_LORA_TARGETS)}")
        if name in selected:
            raise ValueError(f"--h3_lora_targets repeats {name!r}")
        if separator and name not in {"attention", "mlp"}:
            raise ValueError(f"H3 LoRA target {name!r} does not have numbered main blocks")
        if separator and not ranges.strip():
            raise ValueError(f"H3 LoRA target {name!r} has an empty block range")
        selected[name] = _parse_h3_block_ranges(ranges.strip()) if separator else None
    return selected


def load_measured_variance_curve(path: str, weight_max: float) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Per-modality loss weights from the target dispersion a ``probe_g_curve`` report measured.

    The report holds, per sigma bucket and modality, ``g`` = ||mean over noise
    draws of the residual|| / ||target|| and ``raw`` = mean over draws of
    ||residual|| / ||target||. ``raw^2 - g^2`` is a dimensionless DISPERSION
    PROXY for the target at that noise level -- not its variance: ``raw`` is a
    mean of norms rather than a root mean square (Jensen makes the difference
    an underestimate), and the target-norm scaling is divided out. It orders the
    buckets by how noisy the one-draw target is there, which is all the
    weighting uses it for.

    Weighting samples by the inverse of that proxy is a HEURISTIC sigma
    reweighting: the per-sigma gradients estimate different conditional
    updates, so this changes the objective (noisy noise levels count for less)
    rather than reducing the variance of one fixed estimator. Weights are
    normalised to mean 1 over the buckets -- not over the sigma distribution
    actually sampled, so the effective step scale is only approximately
    preserved -- then capped at ``weight_max`` so a nearly noise-free bucket
    cannot dominate the step (a binding cap leaves the mean slightly below 1).
    """
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = report.get("summary") if isinstance(report, dict) else None
    if not rows:
        raise ValueError(f"--h3_measured_variance_weighting: {path} has no 'summary' rows")
    curves: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for modality in ("video", "audio"):
        subset = sorted((r for r in rows if r.get("modality") == modality), key=lambda r: float(r["sigma"]))
        if not subset:
            continue
        sigmas = torch.tensor([float(r["sigma"]) for r in subset], dtype=torch.float32)
        variance = torch.tensor(
            [max(float(r["raw_mean"]) ** 2 - float(r["g_mean"]) ** 2, 1e-8) for r in subset], dtype=torch.float32
        )
        weights = 1.0 / variance
        weights = weights / weights.mean()
        # The cap is final: renormalising after it would lift the capped bucket
        # straight back over the line. A binding cap therefore lowers the mean
        # a little below 1, which is a slightly smaller effective step, never a
        # larger one.
        weights = weights.clamp_max(float(weight_max))
        curves[modality] = (sigmas, weights)
        if not sigmas.is_inference():
            _curve_bounds(sigmas, sigmas._version)
    if "video" not in curves:
        raise ValueError(f"--h3_measured_variance_weighting: {path} carries no video rows")
    return curves


@lru_cache(maxsize=16)
def _curve_bounds(grid: torch.Tensor, version: int) -> tuple[float, float]:
    return float(grid[0]), float(grid[-1])


@lru_cache(maxsize=32)
def _device_curve(sigmas, weights, device, grid_version, weights_version):
    return sigmas.to(device=device, dtype=torch.float32), weights.to(device=device, dtype=torch.float32)


def interpolate_curve(sigmas: torch.Tensor, weights: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear lookup of ``weights`` at ``query``, flat beyond the ends."""
    # Only immutable training data may outlive this call. Inference tensors
    # lack mutation counters, and differentiable curves need a fresh graph.
    if sigmas.is_inference() or weights.is_inference() or sigmas.requires_grad or weights.requires_grad:
        grid = sigmas.to(device=query.device, dtype=torch.float32)
        values = weights.to(device=query.device, dtype=torch.float32)
        grid_min, grid_max = grid[0].detach(), grid[-1].detach()
    else:
        grid_min, grid_max = _curve_bounds(sigmas, sigmas._version)
        grid, values = _device_curve(sigmas, weights, query.device, sigmas._version, weights._version)
    q = query.float().clamp(min=grid_min, max=grid_max)
    upper = torch.searchsorted(grid, q).clamp(1, grid.numel() - 1)
    lower = upper - 1
    span = (grid[upper] - grid[lower]).clamp_min(1e-8)
    t = (q - grid[lower]) / span
    return values[lower] + t * (values[upper] - values[lower])


def _anchor_probability(args) -> float:
    """--h3_guidance_null_anchor_probability with an absent value meaning 1, not a zero."""
    value = getattr(args, "h3_guidance_null_anchor_probability", None)
    return 1.0 if value is None else float(value)


def _step_video_sigma(inputs) -> float:
    """The step's shifted video sigma as one number: the mean over frames and samples
    of the per-frame sigma when jitter is on, else of the per-sample one."""
    sigma = inputs.video_frame_sigma if getattr(inputs, "video_frame_sigma", None) is not None else inputs.video_sigma
    return sigma.detach().float().reshape(-1).mean().item()


def _null_anchor_sigma_active(args, step_sigma: float) -> bool:
    """--h3_guidance_null_anchor_sigma_min: the anchor holds the empty branch only on
    steps at or above this shifted sigma. The base's field is a high-sigma object
    (nearly all of its length sits above sigma 0.8); below that the prompted and
    empty predictions coincide, so anchoring the empty branch there pins the
    prompted one as well, where the data term is teaching texture."""
    sigma_min = float(getattr(args, "h3_guidance_null_anchor_sigma_min", 0.0) or 0.0)
    return sigma_min <= 0.0 or step_sigma >= sigma_min


def _dop_sigma_active(args, step_sigma: float) -> bool:
    """--h3_dop_sigma_min: DOP runs only on steps at or above this shifted video
    sigma. The trigger's update lands at high sigma (the base's field lives there);
    below it the bare and triggered predictions coincide and DOP pins texture."""
    sigma_min = float(getattr(args, "h3_dop_sigma_min", 0.0) or 0.0)
    return sigma_min <= 0.0 or step_sigma >= sigma_min


def _two_teacher_sigma_active(args, step_sigma: float) -> bool:
    """--h3_two_teacher_sigma_min: distil only on steps at or above this shifted
    video sigma."""
    sigma_min = float(getattr(args, "h3_two_teacher_sigma_min", 0.0) or 0.0)
    return sigma_min <= 0.0 or step_sigma >= sigma_min


def _two_teacher_curriculum(args) -> bool:
    """True when --h3_two_teacher_snapshot_step folds the two-run recipe into one.

    The two-run form trains the concept, saves it, and distils from that file. The
    dependency between the two is an ordering one, so one process can serve it: up
    to the snapshot step the run trains the concept with its ordinary objective, at
    that step the adapter is copied in memory as the frozen teacher, and after it
    the objective is the two-teacher one. The student carries its own weights across
    the switch, which is the warm start the second run of the two-command form does
    not get.
    """
    return int(getattr(args, "h3_two_teacher_snapshot_step", 0) or 0) > 0


def _null_anchor_weight_at(args, global_step: int) -> float:
    """The data-step null anchor's weight at this step: the configured weight, or a
    linear ramp from it to --h3_guidance_null_anchor_weight_end over --max_train_steps
    when an end value is given. The ramp reaches its end at the last step and stays
    there past it."""
    start = float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0)
    end = getattr(args, "h3_guidance_null_anchor_weight_end", None)
    if end is None:
        return start
    total = max(1, int(getattr(args, "max_train_steps", 0) or 0))
    fraction = min(1.0, max(0.0, float(global_step) / float(total)))
    return start + (float(end) - start) * fraction


@dataclass(frozen=True)
class _H3Objective:
    projection_scale: float | None
    sparse_teacher_weight: float
    teacher_only: bool
    eval_only: bool

    @classmethod
    def from_args(cls, args):
        return cls(
            getattr(args, "h3_projection_scale", None),
            float(getattr(args, "h3_sparse_teacher_loss_weight", 0.0) or 0.0),
            bool(getattr(args, "h3_sparse_teacher_only", False)),
            bool(getattr(args, "h3_sparse_teacher_eval_only", False)),
        )

    @property
    def plain(self) -> bool:
        return self.projection_scale is None and not (self.sparse_teacher_weight or self.teacher_only or self.eval_only)


def _apply_timestep_focus(base: torch.Tensor, low: float, high: float, probability: float) -> torch.Tensor:
    """Map one uniform draw to a uniform/background mixture without another RNG draw."""
    if probability <= 0.0:
        return base
    if probability >= 1.0:
        return low + (high - low) * base
    focused = low + (high - low) * (base / probability)
    background = (base - probability) / (1.0 - probability)
    return torch.where(base < probability, focused, background)


def _validate_dataset_loss_coverage(user_config: dict, *, video_weight: float, audio_weight: float) -> None:
    """Reject dataset rows that can never contribute to the configured objective."""
    general = user_config.get("general", {})
    for index, dataset in enumerate(user_config.get("datasets", [])):
        is_image = bool(dataset.get("image_directory") or dataset.get("image_jsonl_file") or dataset.get("target_image_directory"))
        is_video = bool(dataset.get("video_directory") or dataset.get("video_jsonl_file") or dataset.get("target_video_directory"))
        if is_image:
            modalities = tuple(dataset.get("target_modalities", ("image",)))
            mode = "av" if modalities == ("image", "audio") else "video"
        elif is_video:
            modalities = tuple(dataset.get("target_modalities", ("video", "audio")))
            mode = "video" if modalities == ("video",) else "av"
        elif dataset.get("audio_directory") or dataset.get("audio_jsonl_file") or dataset.get("target_audio_directory"):
            mode = "audio"
        else:
            mode = dataset.get("h3_target_mode", general.get("h3_target_mode", "av"))
        active = (mode in {"av", "video"} and video_weight > 0) or (mode in {"av", "audio"} and audio_weight > 0)
        if not active:
            raise ValueError(f"H3 dataset {index + 1} has target mode {mode!r}, but its configured modality loss weight is zero")


class _H3DecoderBundle(torch.nn.Module):
    def __init__(self, video_decoder: torch.nn.Module, audio_decoder: torch.nn.Module) -> None:
        super().__init__()
        self.video_decoder = video_decoder
        self.audio_decoder = audio_decoder


class _IndexedValidationDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = tuple(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        dataset_index = self.indices[index]
        return dataset_index, self.dataset[dataset_index]


def _parse_keyframe_anchors(spec: str) -> tuple[int | str, ...]:
    """Parse a keyframe anchor spec into 'first'/'last' markers and frame indices."""
    if not spec:
        return ()
    anchors: list[int | str] = []
    for piece in spec.split(","):
        token = piece.strip()
        if token in ("first", "last"):
            anchors.append(token)
        elif token.lstrip("-").isdigit():
            anchors.append(int(token))
        else:
            raise ValueError(f"H3 keyframe anchor {token!r} must be 'first', 'last', or a latent frame index")
    return tuple(anchors)


# The cheapest configuration that was not measured worse than a longer rollout: every
# supervised state adds a trainable forward and a teacher forward, so the window is what
# the objective is charged for.
_ROLLOUT_PROBABILITY_DEFAULT = 0.5
_ROLLOUT_STEPS_DEFAULT = 2
_ROLLOUT_WINDOW_DEFAULT = 1
_ROLLOUT_INACTIVE_MODES = ("off", "teacher_velocity", "teacher_gap", "teacher_match")
_ROLLOUT_INACTIVE_WEIGHT_DEFAULT = 1.0
_ROLLOUT_INACTIVE_PROBABILITY_DEFAULT = 1.0
_TEACHER_MATCH_SIGMA_MAX_DEFAULT = 0.75
_TEACHER_MATCH_DC_WEIGHT_DEFAULT = 1.0
_TEACHER_MATCH_MAG_WEIGHT_DEFAULT = 1.0
_TEACHER_MATCH_PRESERVATION_WEIGHT_DEFAULT = 1.0


def _teacher_match_settings(args: argparse.Namespace) -> tuple[tuple[str, float, float], ...]:
    settings = (
        ("--h3_rollout_teacher_match_sigma_max", "h3_rollout_teacher_match_sigma_max", 0.75),
        ("--h3_rollout_teacher_match_dc_weight", "h3_rollout_teacher_match_dc_weight", 1.0),
        ("--h3_rollout_teacher_match_mag_weight", "h3_rollout_teacher_match_mag_weight", 1.0),
        ("--h3_rollout_teacher_match_preservation_weight", "h3_rollout_teacher_match_preservation_weight", 1.0),
    )
    values = []
    for flag, name, default in settings:
        raw = getattr(args, name, default)
        if isinstance(raw, bool):
            raise ValueError(f"{flag} must be a real number, not a boolean")
        values.append((flag, float(raw), default))
    return tuple(values)


# The arguments every H3 training backend has taken positionally since the first
# one. A described forward is a dict, and these are the entries that go back on
# the wire in order rather than by name.
_PREDICT_POSITIONAL_KEYS = frozenset(("batch", "video_hidden_states", "audio_hidden_states", "video_timestep", "audio_timestep"))


def _restore_rng(cpu_rng: torch.Tensor | None, cuda_rng: list[torch.Tensor] | None, devices: list) -> None:
    if cpu_rng is None:
        return
    torch.set_rng_state(cpu_rng)
    for device, state in zip(devices, cuda_rng or (), strict=True):
        torch.cuda.set_rng_state(state, device)


@contextmanager
def _forked_build_replay(fork_devices: list, cpu_rng: torch.Tensor, cuda_rng: list[torch.Tensor]):
    """Build a sibling fused arm from the first arm's RNG entry."""
    with torch.random.fork_rng(devices=fork_devices):
        _restore_rng(cpu_rng, cuda_rng, fork_devices)
        yield


@contextmanager
def _forked_frozen_build(
    fork_devices: list,
    set_enabled,
    cpu_rng: torch.Tensor | None = None,
    cuda_rng: list[torch.Tensor] | None = None,
    teacher_network=None,
):
    """Build one frozen arm's packed sequence without disturbing the others.

    Entered once per fused forward, around the stage that draws: the conditioning
    rows a Ref2VA or keyframe presentation jitters come out of the global stream,
    and a frozen arm must not consume the draws the trainable arm would have made.
    The adapter is off here too, because a token refiner carrying LoRA is part of
    the build rather than of the block loop.
    """
    with torch.random.fork_rng(devices=fork_devices), torch.no_grad():
        _restore_rng(cpu_rng, cuda_rng, fork_devices)
        is_enabled = getattr(set_enabled, "is_enabled", None)
        prior = bool(is_enabled()) if callable(is_enabled) else True
        live_network = getattr(set_enabled, "network", None)
        live_modules = (
            []
            if live_network is None
            else list(getattr(live_network, "text_encoder_loras", ())) + list(getattr(live_network, "unet_loras", ()))
        )
        live_prior = [bool(getattr(module, "enabled", True)) for module in live_modules]
        teacher_modules = (
            []
            if teacher_network is None
            else list(getattr(teacher_network, "text_encoder_loras", ())) + list(getattr(teacher_network, "unet_loras", ()))
        )
        teacher_prior = [bool(getattr(module, "enabled", True)) for module in teacher_modules]
        try:
            set_enabled(False)
            if teacher_network is not None:
                teacher_network.set_enabled(True)
            yield
        finally:
            if teacher_network is not None:
                for module, enabled in zip(teacher_modules, teacher_prior, strict=True):
                    module.enabled = enabled
            if live_modules:
                for module, enabled in zip(live_modules, live_prior, strict=True):
                    module.enabled = enabled
                live_network._h3_adapter_enabled = all(live_prior)
            else:
                set_enabled(prior)


def _aux_int8_run(run, int8_context):
    """Layer the auxiliary-INT8 context into a frozen fused arm's ``run`` factory.

    ``run`` is re-entered around every stage of its arm -- the embedding, each
    block call, the final layer -- and the INT8 kernel flag is read inside each
    attention call, so entering the context inside the arm's own factory toggles
    it for that arm's attention calls alone. The adapter toggle and ``no_grad``
    stay outermost, exactly as the unfused path nests them over the same arms.
    """
    if int8_context is None:
        return run

    @contextmanager
    def enter():
        with run(), int8_context(auxiliary=True):
            yield

    return enter


def _parse_guide_specs(spec: str) -> tuple[tuple[int, int, int], ...]:
    """Parse ``START:VIDEO_LATENTS:AUDIO_LATENTS`` guide recipes."""
    if not spec:
        return ()
    guides = []
    for piece in spec.split(";"):
        fields = [field.strip() for field in piece.split(":")]
        if len(fields) != 3 or any(not field.lstrip("-").isdigit() for field in fields):
            raise ValueError(f"H3 guide {piece!r} must be START:VIDEO_LATENTS:AUDIO_LATENTS; separate multiple guides with ';'")
        start, video_latents, audio_latents = (int(field) for field in fields)
        if video_latents < 0 or audio_latents < 0 or not (video_latents or audio_latents):
            raise ValueError("H3 guide stream lengths must be non-negative and at least one must be non-zero")
        guides.append((start, video_latents, audio_latents))
    return tuple(guides)


def _parse_guidance_scale_range(spec: str | None) -> tuple[float, float] | None:
    """Parse ``--h3_guidance_scale_range LOWER,UPPER`` into a validated pair."""
    if not spec:
        return None
    pieces = [piece.strip() for piece in str(spec).split(",")]
    if len(pieces) != 2:
        raise ValueError(f"--h3_guidance_scale_range must be 'LOWER,UPPER', got {spec!r}")
    try:
        lower, upper = (float(piece) for piece in pieces)
    except ValueError as exc:
        raise ValueError(f"--h3_guidance_scale_range must be 'LOWER,UPPER', got {spec!r}") from exc
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("--h3_guidance_scale_range bounds must be finite")
    if lower <= 1.0:
        raise ValueError("--h3_guidance_scale_range lower bound must be greater than 1")
    if lower > upper:
        raise ValueError("--h3_guidance_scale_range lower bound must not exceed its upper bound")
    return (lower, upper)


# Above this many packed video rows, an attention mask costs more than the
# shared forward saves (any mask drops SDPA from its flash backend), so the
# batched path groups items by exact text length instead of padding.
_BATCHED_MASKLESS_ROW_LIMIT = 8192


class _H3StepMetrics(dict[str, float | torch.Tensor]):
    """Keep per-item counts for the sparse empty-target flag out of public log keys."""

    def __init__(self, result=None):
        super().__init__()
        self.element_counts = [] if result is None else [(result.video_elements, result.audio_elements)]


def _metadata_path_name(value: object, *, default: str = "none") -> str:
    """Strip directory components from path-valued checkpoint metadata."""
    if value is None:
        return default
    raw = str(value).strip()
    if not raw or raw.lower() == default:
        return default
    cleaned = raw.rstrip("/\\")
    if not cleaned:
        return default
    parts = [part for part in re.split(r"[/\\]+", cleaned) if part]
    if not parts or re.fullmatch(r"[A-Za-z]:", parts[-1]):
        return default
    return parts[-1]


def _sanitize_crepa_metadata_json(crepa_config: object | None) -> str:
    """Serialize CREPA config for checkpoint metadata without leaking local paths."""
    if crepa_config is None:
        return "disabled"
    payload = json.loads(crepa_config.to_json())
    dino_model = payload.get("dino_model")
    if isinstance(dino_model, str):
        raw = dino_model.strip()
        is_local_path = (
            raw.startswith(("/", "\\", "~", "./", "../", ".\\", "..\\"))
            or "\\" in raw
            or bool(re.match(r"^[A-Za-z]:", raw))
            or raw.count("/") > 1
            or (bool(raw) and os.path.exists(raw))
        )
        if is_local_path:
            payload["dino_model"] = _metadata_path_name(raw, default="") or raw
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


class MiniMaxH3NetworkTrainer(NetworkTrainer):
    @staticmethod
    def _build_audio_only_spatial_tokens(audio_latents: torch.Tensor) -> torch.Tensor:
        """Build H3's audio-only spatial placeholders, one token per latent frame."""
        if audio_latents.ndim != 4:
            raise ValueError("H3 audio-only spatial tokens require [B, 2, C, T] audio latents")
        pixel_frames = max(2, round(int(audio_latents.shape[-1]) / AUDIO_LATENT_FPS * VIDEO_FPS))
        latent_frames = temporal_shape(align_frame_count(pixel_frames)).video_latent_frames
        patch_t, patch_h, patch_w = VIDEO_DIT_PATCH_SIZE
        if latent_frames % patch_t:
            latent_frames += patch_t - latent_frames % patch_t
        return torch.zeros(
            audio_latents.shape[0],
            VIDEO_LATENT_CHANNELS,
            latent_frames,
            patch_h,
            patch_w,
            device=audio_latents.device,
            dtype=audio_latents.dtype,
        )

    @staticmethod
    def _sparse_branch_active(accelerator: Accelerator, probability: float, generator: torch.Generator | None = None) -> bool:
        """Draw one auxiliary-branch decision shared by every distributed rank."""
        if probability >= 1.0:
            return True
        device = accelerator.device
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        # Draw on CPU before any replayed model branch. Every rank advances its
        # own seeded CPU stream once; rank zero's decision is then authoritative.
        # This keeps the CUDA replay untouched without restoring the Bernoulli
        # generator to the same position after every call.
        active = torch.rand((), device="cpu", generator=generator) < probability
        if distributed:
            active = active.to(device=device)
            torch.distributed.broadcast(active, src=0)
            return bool(active.item())
        return bool(active)

    def _register_caption_repair_state_hooks(self, args, accelerator):
        if self._repair_anchor_pool is None:
            raise RuntimeError("caption repair state hooks require the caption anchor pool")
        state_name = f"h3_caption_repair_state-rank{accelerator.process_index}.json"

        def nested_tuple(value):
            return tuple(nested_tuple(item) for item in value) if isinstance(value, list) else value

        def save_caption_repair_state(_models, _weights, output_dir):
            current_identity = self._repair_anchor_pool.compute_identity(refresh=True)
            if current_identity != self._repair_anchor_pool_identity:
                raise ValueError("caption repair anchor pool changed after training started")
            state = {
                "version": 3,
                "process_index": accelerator.process_index,
                "num_processes": accelerator.num_processes,
                "anchors": int(args.h3_repair_caption_anchors),
                "probability": float(args.h3_repair_caption_probability),
                "reference_weight": float(args.h3_repair_reference_weight),
                "caption_dropout_rate": float(args.h3_caption_dropout_rate),
                "null_anchor_weight": float(args.h3_repair_null_anchor_weight),
                "pool_identity": self._repair_anchor_pool_identity,
                "pool_size": len(self._repair_anchor_pool),
                "activation_generator": (
                    None if self._repair_caption_generator is None else self._repair_caption_generator.get_state().tolist()
                ),
                "anchor_random": None if self._repair_anchor_random is None else self._repair_anchor_random.getstate(),
            }
            path = Path(output_dir) / state_name
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
            os.replace(temporary, path)

        def load_caption_repair_state(_models, input_dir):
            path = Path(input_dir) / state_name
            if not path.is_file():
                raise FileNotFoundError(f"caption repair resume state is missing: {path}")
            state = json.loads(path.read_text(encoding="utf-8"))
            v1_keys = {
                "version",
                "process_index",
                "num_processes",
                "anchors",
                "probability",
                "reference_weight",
                "pool_identity",
                "pool_size",
                "activation_generator",
                "anchor_random",
            }
            v2_keys = v1_keys | {"caption_dropout_rate"}
            v3_keys = v2_keys | {"null_anchor_weight"}
            if not isinstance(state, dict) or set(state) not in (v1_keys, v2_keys, v3_keys):
                raise ValueError("caption repair resume state has an incomplete or unsupported schema")
            version = state["version"]
            if type(version) is not int or version not in (1, 2, 3):
                raise ValueError("caption repair resume state version does not match this run")
            if version == 1:
                if (
                    set(state) != v1_keys
                    or float(args.h3_caption_dropout_rate) != 0
                    or float(args.h3_repair_null_anchor_weight) != 0
                ):
                    raise ValueError("caption repair v1 resume state supports only zero caption dropout and null-anchor weight")
            elif version == 2:
                if set(state) != v2_keys or float(args.h3_repair_null_anchor_weight) != 0:
                    raise ValueError("caption repair v2 resume state supports only zero repair null-anchor weight")
            elif set(state) != v3_keys:
                raise ValueError("caption repair resume state has an incomplete or unsupported schema")
            current_identity = self._repair_anchor_pool.compute_identity(refresh=True)
            if current_identity != self._repair_anchor_pool_identity:
                raise ValueError("caption repair anchor pool changed after training started")
            expected = {
                "version": version,
                "process_index": accelerator.process_index,
                "num_processes": accelerator.num_processes,
                "anchors": int(args.h3_repair_caption_anchors),
                "probability": float(args.h3_repair_caption_probability),
                "reference_weight": float(args.h3_repair_reference_weight),
                "pool_identity": self._repair_anchor_pool_identity,
                "pool_size": len(self._repair_anchor_pool),
            }
            if version >= 2:
                expected["caption_dropout_rate"] = float(args.h3_caption_dropout_rate)
            if version == 3:
                expected["null_anchor_weight"] = float(args.h3_repair_null_anchor_weight)
            for key, value in expected.items():
                if type(state.get(key)) is not type(value) or state.get(key) != value:
                    raise ValueError(f"caption repair resume state {key} does not match this run")
            generator_state = state.get("activation_generator")
            anchor_state = state.get("anchor_random")
            restored_generator = None
            if generator_state is not None:
                if not isinstance(generator_state, list) or any(type(item) is not int for item in generator_state):
                    raise ValueError("invalid caption repair activation generator state")
                restored_generator = torch.Generator()
                restored_generator.set_state(torch.tensor(generator_state, dtype=torch.uint8))
            restored_random = None
            if anchor_state is not None:
                if not isinstance(anchor_state, list):
                    raise ValueError("invalid caption repair anchor RNG state")
                restored_random = random.Random()
                restored_random.setstate(nested_tuple(anchor_state))
            self._repair_caption_generator = restored_generator
            self._repair_anchor_random = restored_random

        accelerator.register_save_state_pre_hook(save_caption_repair_state)
        accelerator.register_load_state_pre_hook(load_caption_repair_state)

    def _repair_caption_active(self, accelerator: Accelerator, probability: float) -> bool:
        if probability >= 1.0:
            return True
        generator = self._repair_caption_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._repair_caption_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _repair_preservation_active(self, accelerator: Accelerator, probability: float) -> bool:
        if probability <= 0:
            return False
        generator = self._repair_preservation_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._repair_preservation_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _register_repair_preservation_state_hooks(self, args, accelerator):
        state_name = f"h3_repair_preservation_state-rank{accelerator.process_index}.json"

        def save_state(_models, _weights, output_dir):
            if float(args.h3_repair_preservation_probability) == 0:
                return
            state = {
                "version": 1,
                "process_index": accelerator.process_index,
                "num_processes": accelerator.num_processes,
                "probability": float(args.h3_repair_preservation_probability),
                "reference": str(args.h3_repair_reference),
                "generator": (
                    None
                    if self._repair_preservation_generator is None
                    else self._repair_preservation_generator.get_state().tolist()
                ),
            }
            path = Path(output_dir) / state_name
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
            os.replace(temporary, path)

        def load_state(_models, input_dir):
            path = Path(input_dir) / state_name
            if not path.is_file():
                if float(args.h3_repair_preservation_probability) == 0:
                    self._repair_preservation_generator = None
                    return
                raise FileNotFoundError(f"repair preservation resume state is missing: {path}")
            state = json.loads(path.read_text(encoding="utf-8"))
            required = {"version", "process_index", "num_processes", "probability", "reference", "generator"}
            if not isinstance(state, dict) or set(state) != required:
                raise ValueError("repair preservation resume state has an incomplete or unsupported schema")
            expected = {
                "version": 1,
                "process_index": accelerator.process_index,
                "num_processes": accelerator.num_processes,
                "probability": float(args.h3_repair_preservation_probability),
                "reference": str(args.h3_repair_reference),
            }
            for key, value in expected.items():
                if type(state[key]) is not type(value) or state[key] != value:
                    raise ValueError(f"repair preservation resume state {key} does not match this run")
            generator_state = state["generator"]
            restored = None
            if generator_state is not None:
                if (
                    not isinstance(generator_state, list)
                    or not generator_state
                    or any(type(item) is not int or not 0 <= item <= 255 for item in generator_state)
                ):
                    raise ValueError("invalid repair preservation generator state")
                try:
                    restored = torch.Generator()
                    restored.set_state(torch.tensor(generator_state, dtype=torch.uint8))
                except RuntimeError as error:
                    raise ValueError("invalid repair preservation generator state") from error
            self._repair_preservation_generator = restored

        accelerator.register_save_state_pre_hook(save_state)
        accelerator.register_load_state_pre_hook(load_state)

    def _reamplify_active(self, accelerator: Accelerator, probability: float) -> bool:
        if probability >= 1.0:
            return True
        generator = self._reamplify_probability_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._reamplify_probability_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    @staticmethod
    def _reamplify_snapshot_schema(weights: dict[str, torch.Tensor]) -> dict[str, dict[str, object]]:
        return {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(weights.items())}

    @classmethod
    def _strict_json_equal(cls, left, right) -> bool:
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            return set(left) == set(right) and all(cls._strict_json_equal(left[key], right[key]) for key in left)
        if isinstance(left, list):
            return len(left) == len(right) and all(cls._strict_json_equal(a, b) for a, b in zip(left, right))
        return left == right

    @staticmethod
    def _reamplify_file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _reamplify_adapter_sha256(accelerator, network) -> str:
        unwrapped = accelerator.unwrap_model(network)
        snapshot = getattr(unwrapped, "snapshot_weights", None)
        if not callable(snapshot):
            raise TypeError("automatic reamplification requires a network with snapshot_weights()")
        weights = {key: value.detach().to(device="cpu").contiguous() for key, value in sorted(snapshot(torch.float32).items())}
        if not weights:
            raise ValueError("automatic reamplification cannot identify an empty adapter")
        return hashlib.sha256(save_safetensors(weights)).hexdigest()

    @staticmethod
    def _reamplify_weights_sha256(weights: dict[str, torch.Tensor]) -> str:
        ordered = {key: value.detach().to(device="cpu").contiguous() for key, value in sorted(weights.items())}
        return hashlib.sha256(save_safetensors(ordered)).hexdigest()

    def _record_reamplify_field_measurement(self, args, accelerator, network, bins, global_step: int) -> None:
        if self._reamplify_schedule != REAMPLIFY_AUTO or self._reamplify_resolved_schedule is not None:
            return
        step = int(global_step)
        if step <= 0 or step > int(args.h3_reamplify_after):
            return
        if int(args.validation_min_timestep) != 0 or int(args.validation_max_timestep) != 1000:
            raise ValueError("automatic reamplification field measurements must span base sigma 0..1")
        local = []
        for sigma_bin in bins:
            values = self._field_ratios.get(sigma_bin.index, ())
            local.extend((float(sum(values)), float(len(values))))
        reduced = accelerator.reduce(torch.tensor(local, device=accelerator.device, dtype=torch.float64), reduction="sum")
        ratios = {}
        for position, sigma_bin in enumerate(bins):
            total = float(reduced[2 * position].item())
            count = float(reduced[2 * position + 1].item())
            if not math.isfinite(total) or not math.isfinite(count) or count <= 0:
                raise ValueError(f"automatic reamplification validation field bin {sigma_bin.index} is missing or nonfinite")
            ratio = total / count
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError(f"automatic reamplification validation field bin {sigma_bin.index} must be finite and positive")
            ratios[sigma_bin.index] = ratio
        resolve_reamplify_schedule(ratios, len(bins))
        measurement = {
            "step": step,
            "adapter_sha256": self._reamplify_adapter_sha256(accelerator, network),
            "field_probe": self._reamplify_field_fingerprint(args),
            "bins": [
                {
                    "index": sigma_bin.index,
                    "base_sigma": sigma_bin.base_sigma,
                    "video_sigma": sigma_bin.video_sigma,
                    "audio_sigma": sigma_bin.audio_sigma,
                }
                for sigma_bin in bins
            ],
            "ema": False,
        }
        self._reamplify_last_field_ratios = ratios
        self._reamplify_last_field_measurement = measurement

    def _resolve_reamplify_schedule(self, args) -> tuple[float, ...]:
        if self._reamplify_overlay_identity_bound is not None and not self._reamplify_overlay_runtime_verified:
            if not self._strict_json_equal(self._reamplify_overlay_identity(args), self._reamplify_overlay_identity_bound):
                raise ValueError("reamplification overlay bytes or topology changed after configuration")
            self._reamplify_overlay_runtime_verified = True
        if isinstance(self._reamplify_schedule, tuple):
            return self._reamplify_schedule
        if self._reamplify_schedule != REAMPLIFY_AUTO:
            raise RuntimeError("reamplification schedule is not configured")
        if self._reamplify_resolved_schedule is not None:
            return self._reamplify_resolved_schedule
        measurement = self._reamplify_last_field_measurement
        ratios = self._reamplify_last_field_ratios
        if measurement is None or ratios is None:
            raise ValueError("--h3_reamplify_scale auto has no positive field-probe measurement before the snapshot boundary")
        step = measurement.get("step")
        if type(step) is not int or not 0 < step <= int(args.h3_reamplify_after):
            raise ValueError("automatic reamplification field measurement is outside the warm-up window")
        expected_bins = [
            {
                "index": sigma_bin.index,
                "base_sigma": sigma_bin.base_sigma,
                "video_sigma": sigma_bin.video_sigma,
                "audio_sigma": sigma_bin.audio_sigma,
            }
            for sigma_bin in validation_sigma_bins(
                args.validation_timestep_bins,
                minimum=0.0,
                maximum=1.0,
                video_shift=args.h3_shift_video,
                audio_shift=args.h3_shift_audio,
            )
        ]
        if (
            not isinstance(measurement, dict)
            or set(measurement) != {"step", "adapter_sha256", "field_probe", "bins", "ema"}
            or measurement["ema"] is not False
            or not self._strict_json_equal(measurement["field_probe"], self._reamplify_field_fingerprint(args))
            or not self._strict_json_equal(measurement["bins"], expected_bins)
        ):
            raise ValueError("automatic reamplification field measurement no longer matches this run")
        resolved = resolve_reamplify_schedule(ratios, int(args.validation_timestep_bins))
        self._reamplify_resolved_schedule = resolved
        logger.info(
            "MiniMax H3 reamplification: resolved %d field factors from validation step %d",
            len(resolved),
            step,
        )
        return resolved

    def _reamplify_identity(self, args) -> dict[str, object]:
        identity = {
            "schedule": REAMPLIFY_AUTO if self._reamplify_schedule == REAMPLIFY_AUTO else list(self._reamplify_schedule or ()),
            "after": int(args.h3_reamplify_after),
            "probability": float(args.h3_reamplify_probability),
            "network_module": str(args.network_module),
            "network_dim": None if getattr(args, "network_dim", None) is None else int(args.network_dim),
            "network_alpha": None if getattr(args, "network_alpha", None) is None else float(args.network_alpha),
            "dit": str(Path(args.dit).resolve()),
        }
        if getattr(args, "h3_frozen_nvfp4", False):
            identity["h3_frozen_nvfp4"] = True
        if getattr(args, "h3_overlay_weights", None):
            identity["composition"] = self._reamplify_overlay_identity_bound or self._reamplify_overlay_identity(args)
            identity["composition_mode"] = "external" if int(args.h3_reamplify_after) == 0 else "overlay+snapshot"
        if self._runtime_base_specs:
            identity["runtime_base_adapters"] = self._runtime_base_public_identity()
            if int(args.h3_reamplify_after) == 0 and not getattr(args, "h3_overlay_weights", None):
                identity["composition_mode"] = "runtime-base-adapters"
            elif int(args.h3_reamplify_after) > 0:
                identity["composition_mode"] = "runtime-base-adapters+overlay+snapshot"
        return identity

    @staticmethod
    def _reamplify_overlay_identity(args) -> dict[str, object]:
        path = Path(args.h3_overlay_weights).expanduser().resolve()
        payload = path.read_bytes()
        weights = load_safetensors(payload)
        schema = {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(weights.items())}
        if not schema:
            raise ValueError("--h3_overlay_weights cannot identify an empty adapter")
        return {
            "path": os.path.normcase(str(path)),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "multiplier": float(args.h3_overlay_weights_multiplier),
            "schema": schema,
        }

    def _install_reamplify_snapshot(self, weights, args, accelerator, transformer, network, step: int) -> None:
        current = accelerator.unwrap_model(network).snapshot_weights(torch.float32)
        expected = self._reamplify_snapshot_schema(current)
        if self._reamplify_snapshot_schema(weights) != expected:
            raise ValueError("reamplification snapshot tensor inventory does not match the trainable adapter")
        devices = [accelerator.device] if accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            teacher = self._frozen_lora_from_weights(
                {key: value.detach().cpu().float() for key, value in weights.items()},
                1.0,
                accelerator,
                transformer,
                "reamplification snapshot",
                f"student snapshot at completed step {step}",
            )
        teacher.set_enabled(False)
        self._reamplify_snapshot_network = teacher
        self._reamplify_snapshot_weights = {key: value.detach().cpu().float().clone() for key, value in weights.items()}
        self._reamplify_snapshot_step = int(step)

    def _take_reamplify_snapshot(self, args, accelerator, transformer, network, global_step: int) -> None:
        if int(args.h3_reamplify_after) == 0:
            self._reamplify_snapshot_step = 0
            return
        if self._reamplify_snapshot_network is not None:
            return
        if self._reamplify_state_loaded and self._reamplify_snapshot_step is not None:
            raise RuntimeError("reamplification resume state declared a snapshot that was not restored")
        unwrapped = accelerator.unwrap_model(network)
        snapshot = getattr(unwrapped, "snapshot_weights", None)
        if not callable(snapshot):
            raise TypeError("--h3_reamplify_scale requires a network with snapshot_weights()")
        weights = {key: value.detach().cpu().float().clone() for key, value in snapshot(torch.float32).items()}
        if not weights:
            raise ValueError("--h3_reamplify_scale cannot snapshot an empty adapter")
        measurement = self._reamplify_last_field_measurement
        if (
            self._reamplify_schedule == REAMPLIFY_AUTO
            and measurement is not None
            and measurement.get("step") == int(global_step)
            and measurement.get("adapter_sha256") != self._reamplify_weights_sha256(weights)
        ):
            raise ValueError("boundary field measurement does not identify the adapter being frozen")
        self._install_reamplify_snapshot(weights, args, accelerator, transformer, network, int(global_step))

    def _register_reamplify_state_hooks(self, args, accelerator, transformer, network) -> None:
        state_name = f"h3_reamplify_state-rank{accelerator.process_index}.json"
        snapshot_name = f"h3_reamplify_snapshot-rank{accelerator.process_index}.safetensors"
        identity = self._reamplify_identity(args)
        state_version = 4 if self._runtime_base_specs else (3 if getattr(args, "h3_overlay_weights", None) else 2)

        def save_state(_models, _weights, output_dir):
            if self._reamplify_overlay_identity_bound is not None and not self._strict_json_equal(
                self._reamplify_overlay_identity(args), self._reamplify_overlay_identity_bound
            ):
                raise ValueError("reamplification overlay changed before checkpoint save")
            output = Path(output_dir)
            snapshot_record = None
            if self._reamplify_snapshot_weights is not None:
                destination = output / snapshot_name
                temporary = destination.with_name(destination.name + ".tmp")
                save_file(self._reamplify_snapshot_weights, str(temporary))
                os.replace(temporary, destination)
                snapshot_record = {
                    "file": snapshot_name,
                    "sha256": self._reamplify_file_sha256(destination),
                    "adapter_sha256": self._reamplify_weights_sha256(self._reamplify_snapshot_weights),
                    "schema": self._reamplify_snapshot_schema(self._reamplify_snapshot_weights),
                }
            generator = self._reamplify_probability_generator
            state = {
                "version": state_version,
                "process_index": accelerator.process_index,
                "num_processes": accelerator.num_processes,
                "identity": identity,
                "completed_steps": None if self._reamplify_last_global_step is None else self._reamplify_last_global_step + 1,
                "snapshot_step": self._reamplify_snapshot_step,
                "snapshot": snapshot_record,
                "generator": None if generator is None else generator.get_state().tolist(),
                "field_ratios": (
                    None
                    if self._reamplify_last_field_ratios is None
                    else {str(key): value for key, value in sorted(self._reamplify_last_field_ratios.items())}
                ),
                "field_measurement": self._reamplify_last_field_measurement,
                "resolved_schedule": (
                    None if self._reamplify_resolved_schedule is None else list(self._reamplify_resolved_schedule)
                ),
            }
            destination = output / state_name
            temporary = destination.with_name(destination.name + ".tmp")
            temporary.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
            os.replace(temporary, destination)

        def load_state(_models, input_dir):
            if self._reamplify_overlay_identity_bound is not None and not self._strict_json_equal(
                self._reamplify_overlay_identity(args), self._reamplify_overlay_identity_bound
            ):
                raise ValueError("reamplification overlay changed before checkpoint load")
            path = Path(input_dir) / state_name
            if not path.is_file():
                raise FileNotFoundError(f"reamplification resume state is missing: {path}")
            state = json.loads(path.read_text(encoding="utf-8"))
            v1_keys = {
                "version",
                "process_index",
                "num_processes",
                "identity",
                "completed_steps",
                "snapshot_step",
                "snapshot",
                "generator",
            }
            v2_keys = v1_keys | {"field_ratios", "field_measurement", "resolved_schedule"}
            if not isinstance(state, dict) or set(state) not in (v1_keys, v2_keys):
                raise ValueError("reamplification resume state has an incomplete or unsupported schema")
            version = state["version"]
            if type(version) is not int or version not in (1, 2, 3, 4):
                raise ValueError("reamplification resume state version does not match this run")
            if version == 1:
                if self._reamplify_schedule == REAMPLIFY_AUTO or set(state) != v1_keys:
                    raise ValueError("reamplification v1 resume state supports explicit schedules only")
            elif set(state) != v2_keys:
                raise ValueError("reamplification resume state has an incomplete or unsupported schema")
            if version == 3 and not getattr(args, "h3_overlay_weights", None):
                raise ValueError("reamplification v3 resume state requires its external overlay")
            if version == 4 and not self._runtime_base_specs:
                raise ValueError("reamplification v4 resume state requires runtime base adapters")
            if self._runtime_base_specs and version != 4:
                raise ValueError("runtime base-adapter reamplification requires v4 resume state")
            expected = {
                "version": version,
                "process_index": accelerator.process_index,
                "num_processes": accelerator.num_processes,
                "identity": identity,
            }
            for key, value in expected.items():
                if not self._strict_json_equal(state[key], value):
                    raise ValueError(f"reamplification resume state {key} does not match this run")
            completed = state["completed_steps"]
            step = state["snapshot_step"]
            if completed is not None and (type(completed) is not int or completed < 0):
                raise ValueError("invalid reamplification completed-step counter")
            if step is not None and (type(step) is not int or step < int(args.h3_reamplify_after)):
                raise ValueError("invalid reamplification snapshot step")
            if step is None and completed is not None and completed > int(args.h3_reamplify_after):
                raise ValueError("reamplification resume passed its boundary without a snapshot")
            if step is not None and (completed is None or completed < step + 1):
                raise ValueError("reamplification snapshot step is inconsistent with completed training")
            if step is not None and step != int(args.h3_reamplify_after):
                raise ValueError("reamplification snapshot was not taken at the configured boundary")
            record = state["snapshot"]
            restored_weights = None
            external_only = version in (3, 4) and int(args.h3_reamplify_after) == 0
            if step is None or external_only:
                if record is not None:
                    raise ValueError("reamplification state has snapshot bytes without a snapshot step")
            else:
                record_keys = {"file", "sha256", "schema"} if version == 1 else {"file", "sha256", "adapter_sha256", "schema"}
                if not isinstance(record, dict) or set(record) != record_keys:
                    raise ValueError("invalid reamplification snapshot record")
                if record["file"] != snapshot_name or not re.fullmatch(r"[0-9a-f]{64}", str(record["sha256"])):
                    raise ValueError("invalid reamplification snapshot identity")
                snapshot_path = Path(input_dir) / snapshot_name
                if not snapshot_path.is_file():
                    raise ValueError("reamplification snapshot bytes do not match the saved state")
                payload = snapshot_path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                    raise ValueError("reamplification snapshot bytes do not match the saved state")
                restored_weights = load_safetensors(payload)
                if not self._strict_json_equal(self._reamplify_snapshot_schema(restored_weights), record["schema"]):
                    raise ValueError("reamplification snapshot schema does not match the saved state")
                current = accelerator.unwrap_model(network).snapshot_weights(torch.float32)
                if self._reamplify_snapshot_schema(restored_weights) != self._reamplify_snapshot_schema(current):
                    raise ValueError("reamplification snapshot does not match the trainable adapter topology")
                if version >= 2 and (
                    not re.fullmatch(r"[0-9a-f]{64}", str(record["adapter_sha256"]))
                    or self._reamplify_weights_sha256(restored_weights) != record["adapter_sha256"]
                ):
                    raise ValueError("reamplification snapshot adapter identity does not match the saved state")
            generator_state = state["generator"]
            restored_generator = None
            if generator_state is not None:
                if (
                    not isinstance(generator_state, list)
                    or not generator_state
                    or any(type(item) is not int or not 0 <= item <= 255 for item in generator_state)
                ):
                    raise ValueError("invalid reamplification probability generator state")
                try:
                    restored_generator = torch.Generator()
                    restored_generator.set_state(torch.tensor(generator_state, dtype=torch.uint8))
                except RuntimeError as error:
                    raise ValueError("invalid reamplification probability generator state") from error
            if step is not None and float(args.h3_reamplify_probability) < 1.0 and restored_generator is None:
                raise ValueError("reamplification resume is missing its probability generator state")
            restored_ratios = None
            restored_measurement = None
            restored_resolved = self._reamplify_resolved_schedule
            if version >= 2:
                raw_ratios = state["field_ratios"]
                restored_measurement = state["field_measurement"]
                raw_resolved = state["resolved_schedule"]
                if (raw_ratios is None) != (restored_measurement is None):
                    raise ValueError("reamplification field ratios and measurement provenance must be saved together")
                if raw_ratios is not None:
                    expected_ratio_keys = {str(index) for index in range(int(args.validation_timestep_bins))}
                    if not isinstance(raw_ratios, dict) or set(raw_ratios) != expected_ratio_keys:
                        raise ValueError("invalid reamplification field-ratio state")
                    restored_ratios = {int(key): value for key, value in raw_ratios.items()}
                    resolve_reamplify_schedule(restored_ratios, int(args.validation_timestep_bins))
                    if not isinstance(restored_measurement, dict) or set(restored_measurement) != {
                        "step",
                        "adapter_sha256",
                        "field_probe",
                        "bins",
                        "ema",
                    }:
                        raise ValueError("invalid reamplification field-measurement provenance")
                    measurement_step = restored_measurement["step"]
                    if type(measurement_step) is not int or not 0 < measurement_step <= int(args.h3_reamplify_after):
                        raise ValueError("reamplification field measurement is outside the warm-up window")
                    if completed is None or measurement_step > completed:
                        raise ValueError("reamplification field measurement is newer than the saved training state")
                    if (
                        not re.fullmatch(r"[0-9a-f]{64}", str(restored_measurement["adapter_sha256"]))
                        or restored_measurement["ema"] is not False
                        or not self._strict_json_equal(restored_measurement["field_probe"], self._reamplify_field_fingerprint(args))
                    ):
                        raise ValueError("reamplification field-measurement identity does not match this run")
                    expected_bins = [
                        {
                            "index": sigma_bin.index,
                            "base_sigma": sigma_bin.base_sigma,
                            "video_sigma": sigma_bin.video_sigma,
                            "audio_sigma": sigma_bin.audio_sigma,
                        }
                        for sigma_bin in validation_sigma_bins(
                            args.validation_timestep_bins,
                            minimum=0.0,
                            maximum=1.0,
                            video_shift=args.h3_shift_video,
                            audio_shift=args.h3_shift_audio,
                        )
                    ]
                    if not self._strict_json_equal(restored_measurement["bins"], expected_bins):
                        raise ValueError("reamplification validation-bin geometry does not match this run")
                    if (
                        step is not None
                        and measurement_step == step
                        and restored_measurement["adapter_sha256"] != record["adapter_sha256"]
                    ):
                        raise ValueError("boundary field measurement does not identify the frozen adapter snapshot")
                if raw_resolved is not None:
                    if not isinstance(raw_resolved, list):
                        raise ValueError("invalid resolved reamplification schedule")
                    restored_resolved = tuple(raw_resolved)
                    if self._reamplify_schedule == REAMPLIFY_AUTO:
                        expected_resolved = (
                            None
                            if restored_ratios is None
                            else list(resolve_reamplify_schedule(restored_ratios, int(args.validation_timestep_bins)))
                        )
                        if expected_resolved is None or not self._strict_json_equal(raw_resolved, expected_resolved):
                            raise ValueError("resolved reamplification schedule does not match its field ratios")
                    elif not self._strict_json_equal(raw_resolved, list(self._reamplify_schedule)):
                        raise ValueError("resolved reamplification schedule does not match the explicit configuration")
                if self._reamplify_schedule == REAMPLIFY_AUTO:
                    if step is not None and (restored_resolved is None or restored_measurement is None):
                        raise ValueError("automatic reamplification snapshot is missing its resolved measurement")
                    if step is None and restored_resolved is not None:
                        raise ValueError("automatic reamplification resolved before its snapshot boundary")
            if restored_weights is not None:
                self._install_reamplify_snapshot(restored_weights, args, accelerator, transformer, network, step)
            self._reamplify_probability_generator = restored_generator
            self._reamplify_snapshot_step = step
            self._reamplify_last_field_ratios = restored_ratios
            self._reamplify_last_field_measurement = restored_measurement
            self._reamplify_resolved_schedule = restored_resolved
            self._reamplify_last_global_step = None if completed is None else completed - 1
            self._reamplify_state_loaded = True

        accelerator.register_save_state_pre_hook(save_state)
        accelerator.register_load_state_pre_hook(load_state)

    @staticmethod
    def _one(batch: dict, key: str) -> torch.Tensor:
        value = batch[key]
        return value[0] if isinstance(value, (list, tuple)) else value

    def _repair_caption_anchors(self, batch: dict, count: int) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        if self._repair_anchor_pool is None:
            raise RuntimeError("--h3_repair_reference caption was configured without a caption anchor pool")
        if self._repair_anchor_random is None:
            self._repair_anchor_random = random.Random(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
        empty_hidden = self._one(batch, H3_EMPTY_TEXT_HIDDEN_KEY)
        empty_tags = self._one(batch, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if H3_EMPTY_TEXT_TOKEN_TAGS_KEY in batch else None
        drawn = self._repair_anchor_pool.draw(
            count,
            generator=self._repair_anchor_random,
            exclude=self._one(batch, H3_TEXT_HIDDEN_KEY),
        )
        aligned_hiddens = anchor_hidden_states(drawn, empty_hidden)
        if empty_tags is None or not bool((empty_tags < 0).any()):
            return [(hidden, None) for hidden in aligned_hiddens]
        return [(hidden, align_anchor_tags(raw.shape[0], empty_tags)) for raw, hidden in zip(drawn, aligned_hiddens)]

    @staticmethod
    def _sparse_branch_choice(accelerator: Accelerator, weights, generator: torch.Generator | None = None) -> int:
        """Draw one categorical branch index shared by every distributed rank.

        The same contract as ``_sparse_branch_active`` generalized past two
        outcomes: one CPU draw off the caller's stream, bucketed by the
        cumulative weights, then broadcast so every rank builds the same
        conditioning. An index equal to ``len(weights)`` means the residual
        ``1 - sum(weights)`` outcome was drawn.
        """
        draw = float(torch.rand((), device="cpu", generator=generator))
        index = len(weights)
        cumulative = 0.0
        for position, weight in enumerate(weights):
            cumulative += float(weight)
            if draw < cumulative:
                index = position
                break
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            selected = torch.tensor(index, device=accelerator.device)
            torch.distributed.broadcast(selected, src=0)
            return int(selected.item())
        return index

    def _base_preservation_active(self, accelerator: Accelerator, probability: float) -> bool:
        """Draw one preservation decision shared by every distributed rank.

        On its own stream, for the reason the guidance branch already is: drawn
        off the ambient CPU stream it would advance it once per step before the
        rollout generators are lazily seeded FROM that stream, so enabling sparse
        preservation silently reseeded them and changed which steps a seeded
        rollout run selected.
        """
        if probability >= 1.0:
            return True
        generator = self._preservation_probability_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._preservation_probability_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _audio_preservation_active(self, accelerator: Accelerator, probability: float) -> bool:
        """Draw one audio-preservation decision shared by every distributed rank.

        A dedicated private ``random.Random`` stream, seeded distinctly from the
        base-preservation generator, so enabling the arm never shifts the global
        CPU draws the other sparse objectives, caption dropout and the noise
        samplers consume. The seed omits the process index on purpose: every rank
        must draw the same synchronized fraction of steps.
        """
        if probability >= 1.0:
            return True
        generator = self._audio_preservation_probability_generator
        if generator is None:
            seed = 0 if self._audio_preservation_seed is None else int(self._audio_preservation_seed)
            material = f"minimax-h3-audio-preservation:{seed}".encode("utf-8")
            generator = random.Random(int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little"))
            self._audio_preservation_probability_generator = generator
        active = generator.random() < probability
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            selected = torch.tensor(1 if active else 0, device=accelerator.device)
            torch.distributed.broadcast(selected, src=0)
            return bool(selected.item())
        return active

    def _cfg_consistency_active(self, accelerator: Accelerator, probability: float) -> bool:
        """Draw one CFG-consistency decision shared across ranks on a private RNG stream."""
        if probability >= 1.0:
            return True
        generator = self._cfg_consistency_probability_generator
        if generator is None:
            seed = 0 if self._cfg_consistency_seed is None else int(self._cfg_consistency_seed)
            material = f"minimax-h3-cfg-consistency:{seed}".encode("utf-8")
            generator = random.Random(int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little"))
            self._cfg_consistency_probability_generator = generator
        active = generator.random() < probability
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            selected = torch.tensor(1 if active else 0, device=accelerator.device)
            torch.distributed.broadcast(selected, src=0)
            return bool(selected.item())
        return active

    def _audio_preservation_noise_stream(self, accelerator: Accelerator) -> torch.Generator:
        """The private CPU generator the synthetic audio arm samples from.

        Lazily seeded deterministically from ``args.seed`` and the process index,
        so the global torch and CUDA RNG states are never perturbed by the arm's
        noise, no matter how often it fires.
        """
        generator = self._audio_preservation_noise_generator
        if generator is None:
            seed = 0 if self._audio_preservation_seed is None else int(self._audio_preservation_seed)
            process_index = int(getattr(accelerator, "process_index", 0) or 0)
            material = f"minimax-h3-audio-preservation-noise:{seed}:{process_index}".encode("utf-8")
            generator = torch.Generator()
            generator.manual_seed(int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little"))
            self._audio_preservation_noise_generator = generator
        return generator

    def _null_anchor_probability_active(self, accelerator: Accelerator, probability: float) -> bool:
        """The same, for the null anchor's own sparse draw (--h3_guidance_null_anchor_probability)."""
        if probability >= 1.0:
            return True
        generator = getattr(self, "_null_anchor_probability_generator", None)
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._null_anchor_probability_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _dop_probability_active(self, accelerator: Accelerator, probability: float) -> bool:
        """The same, for differential output preservation's own sparse draw."""
        if probability >= 1.0:
            return True
        generator = self._dop_probability_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._dop_probability_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _guidance_distillation_active(self, accelerator: Accelerator, probability: float) -> bool:
        """Draw one guidance-distillation decision shared by every distributed rank."""
        if probability >= 1.0:
            return True
        generator = self._guidance_probability_generator
        if generator is None:
            # A dedicated stream keeps the two sparse objectives independent:
            # enabling guidance sparsity must not shift the global CPU draws the
            # preservation branch, caption dropout, and the jitters consume. The
            # seed still comes from the global stream, so a seeded run remains
            # reproducible.
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._guidance_probability_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _draw_guidance_scale(self, accelerator: Accelerator, batch_size: int) -> torch.Tensor:
        """Draw one guidance scale per micro-batch sample, shared by every rank.

        A fifth dedicated stream, independent of the guidance-sparsity, recipe,
        preservation and control-dropout ones and of the global CPU stream that
        caption dropout, the observed-modality draw and the jitters consume:
        enabling ``--h3_guidance_scale_range`` must not shift any of them, so a
        run that only adds the range keeps every other branch decision it had
        with a fixed point scale. Only the one-time seed comes from the global
        stream, so a seeded run stays reproducible.

        The draw is made on CPU and rank zero's vector is then authoritative,
        exactly as in :meth:`_sparse_branch_active`: every rank must correct the
        same guided field, or the gradients being reduced belong to different
        objectives.
        """
        if self._guidance_scale_range is None:
            raise RuntimeError("H3 guidance scale range was not configured")
        lower, upper = self._guidance_scale_range
        generator = self._guidance_scale_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._guidance_scale_generator = generator
        draw = torch.rand(batch_size, device="cpu", dtype=torch.float32, generator=generator)
        scale = (lower + (upper - lower) * draw).to(device=accelerator.device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(scale, src=0)
        return scale

    def _qwen_control_dropout_active(self, accelerator: Accelerator, probability: float) -> bool:
        """Draw one EXPERIMENTAL Qwen-control dropout decision, shared by every rank.

        A fourth dedicated stream, independent of the guidance, recipe and
        preservation ones and of the global CPU stream that caption dropout, the
        observed-modality draw and the jitters consume: enabling control dropout
        must not shift any of them. Only the one-time seed comes from the global
        stream, so a seeded run stays reproducible, and a rate of 0 never reaches
        this method, so it builds no generator and draws nothing.
        """
        if probability >= 1.0:
            return True
        generator = self._qwen_control_dropout_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._qwen_control_dropout_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _rollout_supervision_active(self, accelerator: Accelerator, probability: float) -> bool:
        """Draw one rollout-supervision decision shared by every distributed rank.

        A dedicated stream, independent of the guidance-sparsity, scale, recipe,
        preservation and control-dropout ones and of the global CPU stream that
        caption dropout, the observed-modality draw and the jitters consume:
        enabling rollout supervision must not shift any of them, so a run that
        only adds the flag keeps every other branch decision it had. Only the
        one-time seed comes from the global stream, so a seeded run stays
        reproducible.

        The decision itself is broadcast because it changes which objective the
        step optimizes: two ranks reducing gradients of different objectives is
        not the sparse estimator, it is a silent mixture.
        """
        if probability >= 1.0:
            return True
        generator = self._rollout_probability_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._rollout_probability_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _rollout_inactive_supervision_active(self, accelerator: Accelerator, probability: float) -> bool:
        if probability >= 1.0:
            return True
        generator = self._rollout_inactive_probability_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._rollout_inactive_probability_generator = generator
        return self._sparse_branch_active(accelerator, probability, generator)

    def _register_rollout_inactive_state_hooks(self, args, accelerator) -> None:
        state_name = f"h3_rollout_inactive_state-rank{accelerator.process_index}.json"
        if (getattr(args, "num_timestep_buckets", None) or 0) > 1:
            # An omitted CLI seed can be generated independently by each process.
            seed = int(getattr(args, "seed", None) or 0)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                shared_seed = torch.tensor(seed, device=accelerator.device, dtype=torch.int64)
                torch.distributed.broadcast(shared_seed, src=0)
                seed = int(shared_seed.item())
            self._rollout_bucket_generator = torch.Generator().manual_seed(seed)
        mode = str(getattr(args, "h3_rollout_inactive_supervision", "off"))
        identity = {
            "mode": mode,
            "inactive_probability": float(args.h3_rollout_inactive_probability),
            "inactive_weight": float(args.h3_rollout_inactive_weight),
            "rollout_probability": float(args.h3_rollout_probability),
            "rollout_stop_shifted": bool(args.h3_rollout_stop_shifted),
            "rollout_stop_min": float(args.h3_rollout_stop_min),
            "num_timestep_buckets": getattr(args, "num_timestep_buckets", None),
            "video_shift": float(args.h3_shift_video),
            "audio_shift": float(args.h3_shift_audio),
            "target_noise_coupling": str(getattr(args, "h3_target_noise_coupling", "independent")),
            "rollout_steps": int(args.h3_rollout_steps),
            "rollout_window": int(args.h3_rollout_window),
            "teacher_match": {flag[2:]: value for flag, value, _default in _teacher_match_settings(args)},
        }

        def encoded(generator):
            return None if generator is None else generator.get_state().tolist()

        def save_state(_models, _weights, output_dir):
            state = {
                "version": 3,
                "bucket_pool": self._rollout_bucket_pool,
                "bucket_generator": encoded(self._rollout_bucket_generator),
                "process_index": accelerator.process_index,
                "num_processes": accelerator.num_processes,
                "identity": identity,
                "rollout_generator": encoded(self._rollout_probability_generator),
                "inactive_generator": encoded(self._rollout_inactive_probability_generator),
                "noise_generator": encoded(self._rollout_noise_generator),
            }
            destination = Path(output_dir) / state_name
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
            os.replace(temporary, destination)

        def load_state(_models, input_dir):
            path = Path(input_dir) / state_name
            if not path.is_file():
                if mode == "off":
                    # Older plain-rollout checkpoints did not write this file.
                    logger.warning("Missing rollout state at %s, restarting rollout random streams", path)
                    return
                raise FileNotFoundError(f"inactive rollout resume state is missing: {path}")
            state = json.loads(path.read_text(encoding="utf-8"))
            keys = {
                "version",
                "process_index",
                "num_processes",
                "identity",
                "rollout_generator",
                "inactive_generator",
                "noise_generator",
            }
            if isinstance(state, dict) and state.get("version") == 3:
                keys.update(("bucket_pool", "bucket_generator"))
            if not isinstance(state, dict) or set(state) != keys:
                raise ValueError("inactive rollout resume state has an incomplete schema")
            version = state.get("version")
            if type(version) is not int:
                raise ValueError("inactive rollout resume state does not match this run")
            expected_identity = dict(identity)
            if version == 1:
                if any(value != default for _flag, value, default in _teacher_match_settings(args)):
                    raise ValueError("legacy inactive rollout state cannot resume non-default teacher-match settings")
                expected_identity.pop("teacher_match")
            elif version not in (2, 3):
                raise ValueError("inactive rollout resume state does not match this run")
            expected = {
                "version": version,
                "process_index": accelerator.process_index,
                "num_processes": accelerator.num_processes,
                "identity": expected_identity,
            }
            if any(not self._strict_json_equal(state[key], value) for key, value in expected.items()):
                raise ValueError("inactive rollout resume state does not match this run")

            def decoded(value):
                if value is None:
                    return None
                if not isinstance(value, list) or not value or any(type(item) is not int or not 0 <= item <= 255 for item in value):
                    raise ValueError("invalid inactive rollout generator state")
                generator = torch.Generator()
                try:
                    generator.set_state(torch.tensor(value, dtype=torch.uint8))
                except RuntimeError as error:
                    raise ValueError("invalid inactive rollout generator state") from error
                return generator

            restored = tuple(decoded(state[key]) for key in ("rollout_generator", "inactive_generator", "noise_generator"))
            pool = state.get("bucket_pool", [])
            shuffle = decoded(state["bucket_generator"]) if version == 3 else self._rollout_bucket_generator
            buckets = int(identity["num_timestep_buckets"] or 0)
            if (
                not isinstance(pool, list)
                or (buckets > 1 and shuffle is None)
                or any(type(index) is not int or not 0 <= index < buckets for index in pool)
                or len(set(pool)) != len(pool)
                or (pool and len(pool) >= buckets)
            ):
                raise ValueError("invalid rollout bucket state")
            self._rollout_bucket_pool = pool
            self._rollout_bucket_generator = shuffle
            self._rollout_probability_generator, self._rollout_inactive_probability_generator, self._rollout_noise_generator = (
                restored
            )

        accelerator.register_save_state_pre_hook(save_state)
        accelerator.register_load_state_pre_hook(load_state)

    def _draw_rollout_stop_sigma(self, args: argparse.Namespace, video_shift: float = 1.0) -> float:
        """Draw the *unshifted* base sigma the rollout stops at.

        Uniform on the same base coordinate the data steps sample, and stratified
        over ``--num_timestep_buckets`` when bucketing is on, so the rollout visits
        the schedule with the same coverage the ordinary objective does rather
        than piling supervision at one noise level. The value is clamped away from
        both ends: sigma 1 is the noise state the rollout starts from and would
        make the rollout empty, and sigma 0 is a clean latent no sampler
        evaluates.

        ``--h3_rollout_stop_shifted`` draws that uniform on the *shifted* video
        coordinate instead and inverts the shift to get the base stop. The base
        grid is heavily skewed when the shift is 12: it maps almost the whole unit
        interval into shifted sigmas above 0.9, so a uniform base draw supervises
        only the noisiest band and leaves the mid-sigma band (around 0.6-0.8,
        where the teacher guidance signal is strongest) largely uncovered. Audio
        is untouched: it keeps riding its own shift off whatever base value comes
        out, so the joint rollout stays synchronized.

        Its own dedicated stream, for the same reason as the decision above, and
        *not* broadcast: like the per-item data timestep, each rank supervises its
        own clip at its own noise level.
        """
        generator = self._rollout_noise_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._rollout_noise_generator = generator
        draw = float(torch.rand((), device="cpu", generator=generator))
        buckets = getattr(args, "num_timestep_buckets", None)
        if buckets is not None and buckets > 1:
            if not self._rollout_bucket_pool:
                # The permutation is shared by draw ordinal, independent of how
                # much rank-local noise each clip consumes.
                if self._rollout_bucket_generator is None:
                    self._rollout_bucket_generator = torch.Generator().manual_seed(int(getattr(args, "seed", None) or 0))
                self._rollout_bucket_pool = torch.randperm(
                    int(buckets), generator=self._rollout_bucket_generator, device="cpu"
                ).tolist()
            index = self._rollout_bucket_pool.pop()
            draw = (index + draw) / float(buckets)
        # The band lower bound lives on the same coordinate the draw is on, so
        # under --h3_rollout_stop_shifted it is a shifted sigma and otherwise a
        # base one; a data band capped with --h3_timestep_focus_max below it
        # gives every noise level exactly one master term.
        stop_min = float(getattr(args, "h3_rollout_stop_min", 0.0) or 0.0)
        if stop_min > 0:
            draw = stop_min + (1.0 - stop_min) * draw
        floor = ROLLOUT_SIGMA_FLOOR
        if getattr(args, "h3_rollout_stop_shifted", False) and video_shift != 1.0:
            # The draw *is* the shifted stop; clamp it there so the supervised
            # band is the one the flag names, then invert. A shift of 1 (an image
            # step) is the identity and skips the round trip entirely.
            shifted = min(max(draw, 2.0 * floor), 1.0 - floor)
            draw = float(unshift_sigma(torch.tensor([shifted], dtype=torch.float64), video_shift)[0])
        return min(max(draw, 2.0 * floor), 1.0 - floor)

    def _rollout_noise(self, reference: torch.Tensor) -> torch.Tensor:
        """The pure-noise state a rollout starts from, off the dedicated stream.

        Kept in fp32 whatever the DiT dtype is. The state is accumulated across
        every Euler step of the rollout, so a BF16 state would compound its ~3
        decimal digits over j additions; ``_predict`` casts to the compute dtype
        at each forward anyway, so the precision costs one buffer and nothing in
        the forward itself.
        """
        generator = self._rollout_noise_generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._rollout_noise_generator = generator
        return torch.randn(reference.shape, generator=generator, dtype=torch.float32).to(
            device=reference.device, dtype=torch.float32
        )

    @staticmethod
    def _slot_coupled_noise(args: argparse.Namespace, batch: dict, video_noise: torch.Tensor) -> torch.Tensor:
        """Apply --h3_target_noise_coupling to a full video draw of a target-slot batch.

        The draw is taken at full shape first, so the coupling never changes how
        much of the stream a step consumes; batches without slots pass through.
        """
        if not _one_frame_target_slot_count(batch):
            return video_noise
        return couple_target_slot_noise(video_noise, getattr(args, "h3_target_noise_coupling", "independent"))

    def _draw_step_recipe(self, accelerator: Accelerator, args: argparse.Namespace) -> str | None:
        """Draw which conditioning recipe this step trains, shared by every rank.

        ``None`` means no mixing is configured and the step keeps whatever single
        recipe the flags select, bit-for-bit as before. Otherwise exactly one of
        ``mask``, ``extension`` or ``plain`` is drawn: masking and extension both
        claim the observed rows, so a step never carries both.
        """
        mask_configured, extension_configured = self._configured_recipes()
        mask_probability = float(args.h3_mask_probability) if mask_configured else 1.0
        extension_probability = float(args.h3_extension_probability) if extension_configured else 1.0
        if mask_probability >= 1.0 and extension_probability >= 1.0:
            return None
        generator = self._recipe_probability_generator
        if generator is None:
            # A third dedicated stream, independent of the guidance and
            # preservation ones and of the global CPU stream that caption
            # dropout, the observed-modality draw and the jitters consume:
            # enabling recipe mixing must not shift any of them. Only the
            # one-time seed comes from the global stream, so a seeded run stays
            # reproducible.
            generator = torch.Generator()
            generator.manual_seed(int(torch.randint(0, 1 << 62, (), device="cpu").item()))
            self._recipe_probability_generator = generator
        weights = (
            mask_probability if mask_configured else 0.0,
            extension_probability if extension_configured else 0.0,
        )
        return ("mask", "extension", "plain")[self._sparse_branch_choice(accelerator, weights, generator)]

    def _configured_recipes(self) -> tuple[bool, bool]:
        """Report whether masking and extension are configured for this run."""
        return (
            self._mask_mode != "off" or self._mask_audio,
            bool(self._extension_video_frames or self._extension_audio_latents),
        )

    @property
    def _active_extension_video_frames(self) -> int:
        return self._extension_video_frames if self._step_recipe in (None, "extension") else 0

    @property
    def _active_extension_audio_latents(self) -> int:
        return self._extension_audio_latents if self._step_recipe in (None, "extension") else 0

    supports_validation = True

    def __init__(self):
        super().__init__()
        self.backend: H3TrainingBackend | None = None
        self._crepa_config: H3CREPAConfig | None = None
        self._attn_vid_iso: H3AttnVidIsoCollector | None = None
        self._last_iso_log_step: int = -1
        self._guidance_probability_generator: torch.Generator | None = None
        self._guidance_scale_generator: torch.Generator | None = None
        self._guidance_scale_range: tuple[float, float] | None = None
        self._recipe_probability_generator: torch.Generator | None = None
        self._qwen_control_dropout_generator: torch.Generator | None = None
        self._overlay_network = None
        self._runtime_base_networks: list = []
        self._runtime_base_specs: list[dict[str, object]] = []
        self._overlay_training_only = False
        self._validate_without_overlay = False
        self._h3_profiler: H3StepProfiler | None = None
        self._clean_latent_cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        # The frozen base's field is a property of the checkpoint and the validation
        # item, not of the training run, so it is measured once and kept.
        self._field_base_gaps: dict[tuple, float] = {}
        self._field_base_branches: dict[tuple, tuple] = {}
        # The optimizer step the running validation belongs to, and whether the
        # base reference of a full fine-tune has already been read from its file.
        self._validation_global_step: int | None = None
        self._field_probe_snapshot_loaded = False
        self._field_ratios: dict[int, list[float]] = {}
        self._field_cosines: dict[int, list[float]] = {}
        self._field_distances: dict[int, list[float]] = {}
        self._null_field_ratios: dict[int, list[float]] = {}
        self._velocity_errors: dict[int, list[float]] = {}
        self._velocity_error_ratios: dict[int, list[float]] = {}
        self._branch_drift: dict[int, list] = {}
        self._prompted_drift_ratios: dict[int, list[float]] = {}
        self._base_branch_stats: dict[int, list[tuple[float, float, float, float]]] = {}
        self._validation_network = None
        self._adapter_network = None
        self._adapter_prompt_only = False
        self._measured_variance_curve = None
        self._validation_multipliers = []
        self._adapter_ema = None
        self._adapter_ema_updates = 0
        self._adapter_ema_last_step = None
        self._step_recipe: str | None = None
        self._step_qwen_control_dropout = False
        self._crepa: H3CREPA | None = None
        self._extension_video_frames = 0
        self._extension_audio_latents = 0
        self._extension_route = "condition_rows"
        self._frame_sigma_jitter = 0.0
        self._step_row_video_timestep = None
        self._spatial_density_jitter = 0.0
        self._step_spatial_density_scale = None
        self._keyframe_anchors: tuple[int | str, ...] = ()
        self._keyframe_random_count = 0
        self._mask_mode = "off"
        self._mask_audio = False
        self._mask_bounds = (0.25, 0.75)
        self._step_keyframes = None
        self._step_guides = None
        self._step_reference_modality = "av"
        self._step_mask = None
        self._validation_dataloader = None
        self._repair_anchor_pool: H3CaptionAnchorPool | None = None
        self._repair_anchor_pool_identity: str | None = None
        self._repair_anchor_random: random.Random | None = None
        self._repair_caption_generator: torch.Generator | None = None
        self._repair_preservation_generator: torch.Generator | None = None
        self._reamplify_schedule: tuple[float, ...] | str | None = None
        self._reamplify_overlay_identity_bound: dict[str, object] | None = None
        self._reamplify_overlay_runtime_verified = False
        self._cfg_consistency_probability_generator: random.Random | None = None
        self._cfg_consistency_seed: int | None = None
        self._cfg_consistency_video_scales: tuple[float, ...] = ()
        self._cfg_consistency_audio_scales: tuple[float, ...] = ()
        self._reamplify_resolved_schedule: tuple[float, ...] | None = None
        self._reamplify_last_field_ratios: dict[int, float] | None = None
        self._reamplify_last_field_measurement: dict[str, object] | None = None
        self._reamplify_probability_generator: torch.Generator | None = None
        self._reamplify_snapshot_network = None
        self._reamplify_snapshot_weights: dict[str, torch.Tensor] | None = None
        self._reamplify_snapshot_step: int | None = None
        self._reamplify_state_loaded = False
        self._reamplify_last_global_step: int | None = None
        self._step_reamplify_active = False
        self._rollout_probability_generator: torch.Generator | None = None
        self._rollout_inactive_probability_generator: torch.Generator | None = None
        self._preservation_probability_generator: torch.Generator | None = None
        self._audio_preservation_probability_generator: random.Random | None = None
        self._audio_preservation_noise_generator: torch.Generator | None = None
        self._audio_preservation_seed: int | None = None
        self._dop_probability_generator: torch.Generator | None = None
        self._teacher_network = None
        self._rollout_noise_generator: torch.Generator | None = None
        self._rollout_bucket_pool: list[int] = []
        self._rollout_bucket_generator: torch.Generator | None = None
        self._rollout_teacher: H3RolloutTeacherCache | None = None
        self._privileged_teacher_ema_groups = None
        self._privileged_teacher_ema_network = None
        self._privileged_teacher_ema_weights: dict[str, torch.Tensor] | None = None
        self._privileged_teacher_ema_trainable_keys: tuple[str, ...] = ()
        self._privileged_teacher_ema_updates = 0
        self._privileged_teacher_ema_last_step: int | None = None
        self._privileged_teacher_ema_state_loaded = False
        self._privileged_teacher_ema_train_start_refreshed = False
        self._rollout_data_err: dict[int, list[float]] = {}
        self._rollout_field: list[float] = []
        self._rollout_field_cos: list[float] = []
        self._rollout_probe_done: set = set()

    @property
    def architecture(self) -> str:
        return ARCHITECTURE_MINIMAX_H3

    @property
    def architecture_full_name(self) -> str:
        return ARCHITECTURE_MINIMAX_H3_FULL

    def convert_weight_keys(self, weights_sd: dict[str, torch.Tensor], network_module):
        del network_module
        if not weights_sd:
            return weights_sd
        first_key = next(iter(weights_sd))
        if first_key.startswith("lora_"):
            return weights_sd
        if first_key.startswith(("diffusion_model.", "transformer.")):
            logger.info("Converting MiniMax H3 base LoRA weights from Diffusers format")
            return convert_lora.convert_from_diffusers("lora_unet_", weights_sd)
        return weights_sd

    def load_network_weights(self, path: str, network_module_name: str) -> dict[str, torch.Tensor]:
        return self.convert_weight_keys(load_file(path), network_module_name)

    def _build_network(self, args, accelerator, transformer, vae, weight_dtype):
        network = super()._build_network(args, accelerator, transformer, vae, weight_dtype)
        is_lokr = any(hasattr(module, "lokr_w1") for module in getattr(network, "unet_loras", ()))
        is_loha = any(hasattr(module, "hada_w1_a") for module in getattr(network, "unet_loras", ()))
        if is_lokr or is_loha:
            variant = "LoKr" if is_lokr else "LoHa"
            for flag in (
                "scale_weight_norms",
                "h3_lora_owned_2d",
                "h3_lora_fused_bf16",
                "h3_lora_triton_up_add",
                "h3_convrot_int8_lora_fused",
            ):
                if getattr(args, flag, None):
                    raise ValueError(f"--{flag} requires ordinary LoRA and cannot be used with H3 {variant}")
        if (
            network is not None
            and args.dim_from_weights
            and args.network_module
            in (
                "networks.lora_minimax_h3",
                "musubi_tuner.networks.lora_minimax_h3",
                "networks.lokr",
                "musubi_tuner.networks.lokr",
                "networks.loha",
                "musubi_tuner.networks.loha",
            )
        ):
            net_kwargs = dict(arg.split("=", 1) for arg in (args.network_args or []))
            from musubi_tuner.networks.lora import NORA_MODES

            default_algo = "lokr" if is_lokr else "loha" if is_loha else "lora"
            if net_kwargs.get("algo", default_algo).lower() != default_algo:
                raise ValueError("Requested algo does not match --network_weights")
            if {"factor", "fraction", "lokr", "lokr_factor", "use_lokr"} & net_kwargs.keys():
                raise ValueError("--dim_from_weights infers LoKr factors from the adapter. Omit factor and fraction.")
            nora = net_kwargs.get("nora", "off").lower()
            if nora not in NORA_MODES:
                raise ValueError(f"network_args nora must be one of {NORA_MODES}, got {nora!r}")
            ratio = net_kwargs.get("loraplus_lr_ratio")
            if (is_lokr or is_loha) and (nora != "off" or ratio is not None):
                raise ValueError(f"H3 {variant} does not support NoRA or LoRA+")
            if is_loha and (
                net_kwargs.get("sds", "false").lower() not in ("false", "0")
                or net_kwargs.get("init", "default") != "default"
                or getattr(args, "network_dropout", None)
                or any(float(net_kwargs.get(key, 0)) for key in ("rank_dropout", "module_dropout"))
            ):
                raise ValueError("H3 LoHa does not support SDS, dropout or custom initialization")
            if nora != "off":
                # Restore the forward policy without reinitializing loaded weights.
                for adapter in network.unet_loras:
                    adapter.nora = nora
                network._check_loaded_nora_columns(args.network_weights)
            if ratio is not None:
                network.set_loraplus_lr_ratio(ratio)
        return network

    def load_trained_network_weights(self, network, path: str, network_module):
        """Load ``--network_weights`` in any supported key format, refusing tensors that match no module."""
        if not str(path).endswith(".safetensors"):
            return super().load_trained_network_weights(network, path, network_module)
        weights = self.load_network_weights(path, network_module)
        if any(".hada_" in key for key in weights):
            from musubi_tuner.networks.loha import validate_h3_weights

            validate_h3_weights(weights)
        info = network.load_state_dict(weights, False)
        check_nora = getattr(network, "_check_loaded_nora_columns", None)
        if callable(check_nora):
            check_nora(path)
        unmatched = sorted({key.split(".")[0] for key in info.unexpected_keys})
        if unmatched:
            raise ValueError(
                f"--network_weights {path}: {len(unmatched)} module(s) in the file match no module of this network and "
                f"would be dropped, e.g. {', '.join(unmatched[:3])}. Train the same targets as the file "
                "(for example --h3_lora_token_refiner, --network_args exclude_patterns) or load a training adapter "
                "with --h3_overlay_weights"
            )
        return info

    def _build_dataset(self, args):
        if args.num_timestep_buckets is not None:
            logger.info("Using timestep bucketing. Number of buckets: %s", args.num_timestep_buckets)
        self.num_timestep_buckets = args.num_timestep_buckets
        current_epoch = Value("i", 0)

        logger.info("Load dataset config from %s", args.dataset_config)
        user_config = config_utils.load_user_config(args.dataset_config)
        _validate_dataset_loss_coverage(
            user_config,
            video_weight=float(getattr(args, "h3_video_loss_weight", 1.0)),
            audio_weight=float(getattr(args, "h3_audio_loss_weight", 1.0)),
        )
        train_dataset_group, train_adapter = create_h3_dataset_group(
            user_config,
            args,
            training=True,
            num_timestep_buckets=self.num_timestep_buckets,
            shared_epoch=current_epoch,
        )
        slot_layouts = getattr(train_adapter, "one_frame_target_slot_layouts", None)
        self._target_slot_layouts = slot_layouts() if callable(slot_layouts) else ()
        _require_slot_layouts_for_coupling(args, self._target_slot_layouts)
        if train_dataset_group.num_train_items == 0:
            raise ValueError(
                "No training items found in the dataset. Please ensure that the latent/Text Encoder cache has been created beforehand."
                " / データセットに学習データがありません。latent/Text Encoderキャッシュを事前に作成したか確認してください"
            )

        if getattr(args, "h3_repair_reference", None) == "caption":
            self._repair_anchor_pool = H3CaptionAnchorPool.from_dataset_group(train_dataset_group)
            if len(self._repair_anchor_pool) <= args.h3_repair_caption_anchors:
                raise ValueError(
                    f"--h3_repair_caption_anchors {args.h3_repair_caption_anchors} needs more cached captions; "
                    f"the dataset exposes {len(self._repair_anchor_pool)} cache entries"
                )
            # Compute the byte-bound ordered identity before model loading and
            # before a resume hook can consume any random state.
            pool_identity = self._repair_anchor_pool.identity
            self._repair_anchor_pool_identity = pool_identity
            logger.info(
                "H3 caption-marginal repair draws %d anchors from %d cached captions (pool %s)",
                args.h3_repair_caption_anchors,
                len(self._repair_anchor_pool),
                pool_identity[:12],
            )

        if getattr(args, "h3_rollout_supervision", False):
            # Built here, before the transformer is loaded, because an unpaired or
            # control-free teacher corpus must fail in seconds rather than at the
            # first active step, which at --h3_rollout_probability 0.5 is minutes
            # into the run.
            enable_item_keys(train_dataset_group)
            teacher_config = config_utils.load_user_config(args.h3_rollout_teacher_config)
            teacher_group, _ = create_h3_dataset_group(
                teacher_config,
                args,
                training=True,
                # The teacher supplies conditioning, never a schedule: its own
                # bucketing would only build a timestep pool nothing reads.
                num_timestep_buckets=None,
                shared_epoch=Value("i", 0),
            )
            self._rollout_teacher = H3RolloutTeacherCache.from_dataset_group(teacher_group)
            self._rollout_teacher.require(item_key_text_caches(train_dataset_group))
            # The student's latent caches are read here only for their reference
            # counts: "privileged" on that channel means the teacher holds more
            # references than the student for the same item, which is a
            # comparison and not a property of either arm alone.
            channel, paired = self._rollout_teacher.validate_privilege(
                item_key_latent_caches(train_dataset_group),
                channel=getattr(args, "h3_rollout_teacher_privilege", "auto"),
                student_text_paths=item_key_text_caches(train_dataset_group),
            )
            if getattr(args, "h3_rollout_inactive_supervision", "off") == "teacher_gap":
                for item_key in sorted(self._rollout_teacher.item_keys):
                    self._rollout_teacher.empty_entries(item_key)
            # Named per channel rather than as a binary: this line is the only
            # place a run says which privilege it actually resolved, and a label
            # that quietly describes the wrong one turns the run's whole premise
            # into a guess for whoever reads the log later.
            privilege = {
                "qwen": "Qwen control visuals",
                "reference": "extra reference latents (Ref2VA variant B)",
                "keyframe": "an endpoint conditioning task the student does not declare",
                "caption": "a longer caption for the same clip than the student is shown",
            }[channel]
            logger.info(
                "H3 rollout supervision paired %d teacher items, all privileged through %s, from %s",
                paired,
                privilege,
                args.h3_rollout_teacher_config,
            )

        ds_for_collator = train_dataset_group if args.max_data_loader_n_workers == 0 else None
        collator = collator_class(current_epoch, ds_for_collator)
        return train_dataset_group, collator, current_epoch

    def _build_validation_dataloader(self, args, accelerator, config_path: str | None = None, *, item_keys: bool = False):
        validation_seed = args.validation_seed if args.validation_seed is not None else args.seed
        with preserve_rng_state():
            seed_validation_forward(validation_seed)
            validation_args = copy.copy(args)
            validation_args.h3_load_dino_features = False
            current_epoch = Value("i", 0)
            user_config = config_utils.load_user_config(config_path or args.validation_dataset_config)
            dataset_group, _ = create_h3_dataset_group(
                user_config,
                validation_args,
                training=True,
                num_timestep_buckets=None,
                shared_epoch=current_epoch,
            )
        if dataset_group.num_train_items == 0 or len(dataset_group) == 0:
            raise ValueError("MiniMax H3 validation dataset contains no cached items")
        if item_keys:
            # The trigger probe pairs the two validation sets by item, so the batches
            # have to say which item they carry.
            enable_item_keys(dataset_group)
        item_count = len(dataset_group)
        if args.max_validation_items is not None:
            item_count = min(item_count, args.max_validation_items)
        indices = range(accelerator.process_index, item_count, accelerator.num_processes)
        loader_generator = torch.Generator(device="cpu")
        loader_generator.manual_seed(validation_seed)
        return torch.utils.data.DataLoader(
            _IndexedValidationDataset(dataset_group, indices),
            batch_size=None,
            num_workers=0,
            generator=loader_generator,
        )

    _VALIDATION_POOLS = (
        "_field_ratios",
        "_field_cosines",
        "_field_distances",
        "_null_field_ratios",
        "_velocity_errors",
        "_velocity_error_ratios",
        "_rollout_data_err",
        "_branch_drift",
        "_prompted_drift_ratios",
    )

    def _validation_pools(self) -> dict:
        return {name: getattr(self, name) for name in self._VALIDATION_POOLS} | {
            "_rollout_field": self._rollout_field,
            "_rollout_field_cos": self._rollout_field_cos,
            "_rollout_probe_done": self._rollout_probe_done,
        }

    def _restore_validation_pools(self, pools: dict) -> None:
        for name, value in pools.items():
            setattr(self, name, value)

    def _reset_validation_pools(self) -> None:
        for name in self._VALIDATION_POOLS:
            setattr(self, name, {})
        self._rollout_field = []
        self._rollout_field_cos = []
        self._rollout_probe_done = set()

    @contextlib.contextmanager
    def _trigger_capture(self, which: str, batch):
        """Collect the per-item drift and fit ratios one validation item appends,
        keyed by the item, for the trigger probe. A no-op when ``batch`` is None."""
        if batch is None:
            yield
            return
        item = batch_item_key(batch)
        before_drift = {b: len(v) for b, v in self._prompted_drift_ratios.items()}
        before_err = {b: len(v) for b, v in self._velocity_error_ratios.items()}
        yield
        record = self._trigger_items.setdefault(which, {}).setdefault(
            item, {"drift": [], "err": [], "drift_bins": {}, "err_bins": {}}
        )
        for b, values in self._prompted_drift_ratios.items():
            fresh = values[before_drift.get(b, 0) :]
            record["drift"].extend(fresh)
            record["drift_bins"].setdefault(b, []).extend(fresh)
        for b, values in self._velocity_error_ratios.items():
            fresh = values[before_err.get(b, 0) :]
            record["err"].extend(fresh)
            record["err_bins"].setdefault(b, []).extend(fresh)

    @staticmethod
    def _pooled(values: dict, accelerator=None) -> float | None:
        """Mean over every pooled value, across ranks when an accelerator is given."""
        pooled = [item for items in values.values() for item in items]
        if accelerator is None:
            return sum(pooled) / len(pooled) if pooled else None
        stats = torch.tensor([float(sum(pooled)), float(len(pooled))], dtype=torch.float64, device=accelerator.device)
        reduce = getattr(accelerator, "reduce", None)
        if callable(reduce):
            stats = reduce(stats, reduction="sum")
        return float(stats[0] / stats[1]) if float(stats[1]) > 0 else None

    def _validate_multiplier_sweep(
        self, accelerator, args, transformer, network, bins, observed_modes, validation_tasks, validation_seed
    ) -> dict[str, float]:
        """Repeat the data-state validation pass at other adapter multipliers.

        The adapter's strength is the inference knob every user turns; this is how
        the field and the fit respond to it, the analogue of a guidance-scale
        sensitivity curve. Only the per-batch data-state probes are pooled (loss
        accumulators and the rollout probe are not repeated); the live pools are
        put back untouched afterwards.
        """
        multipliers = [m for m in self._validation_multipliers if m != 1.0]
        if not multipliers or network is None:
            return {}
        unwrapped = accelerator.unwrap_model(network)
        modules = list(getattr(unwrapped, "unet_loras", ())) + list(getattr(unwrapped, "text_encoder_loras", ()))
        if not modules:
            logger.warning("--h3_validation_multipliers: the network exposes no LoRA modules to scale; sweep skipped")
            return {}
        original = [module.multiplier for module in modules]
        saved = self._validation_pools()
        probe_steps = getattr(args, "h3_validation_rollout_probe", 0)
        metrics: dict[str, float] = {}
        try:
            for multiplier in multipliers:
                for module in modules:
                    module.multiplier = multiplier
                self._reset_validation_pools()
                # The rollout probe is expensive and not repeated: mark it done.
                self._rollout_probe_done = None
                accumulators = {
                    task: H3ValidationAccumulator(
                        len(bins),
                        balance=args.h3_loss_balance,
                        video_weight=0.0 if task[0] == "video" else args.h3_video_loss_weight,
                        audio_weight=0.0 if task[0] == "audio" else args.h3_audio_loss_weight,
                    )
                    for task in validation_tasks
                }
                args.h3_validation_rollout_probe = 0
                with preserve_rng_state():
                    for dataset_index, batch in self._validation_dataloader:
                        self._validate_batch(
                            accelerator,
                            args,
                            transformer,
                            dataset_index,
                            batch,
                            bins,
                            observed_modes,
                            validation_tasks,
                            accumulators,
                            validation_seed,
                        )
                tag = f"val/m{multiplier:g}"
                for key, pool in (
                    ("velocity_err_rel", self._velocity_error_ratios),
                    ("field", self._field_ratios),
                    ("field_cos", self._field_cosines),
                    ("drift/prompted_rel", self._prompted_drift_ratios),
                ):
                    value = self._pooled(pool, accelerator)
                    if value is not None:
                        metrics[f"{tag}/{key}"] = value
        finally:
            args.h3_validation_rollout_probe = probe_steps
            for module, value in zip(modules, original, strict=True):
                module.multiplier = value
            self._restore_validation_pools(saved)
        return metrics

    @torch.no_grad()
    def validate(
        self,
        accelerator,
        args,
        transformer,
        network,
        global_step,
        epoch,
    ) -> None:
        with self._overlay_disabled(self._validate_without_overlay):
            self._validate_pass(accelerator, args, transformer, network, global_step, epoch)

    def _validate_pass(
        self,
        accelerator,
        args,
        transformer,
        network,
        global_step,
        epoch,
    ) -> None:
        del epoch
        if self.backend is None:
            raise RuntimeError("H3 training backend is not loaded")
        # Discard conditioning from the last training step. Validation redraws
        # its configured mask/keyframes deterministically below; jitter and
        # spatial-density augmentation remain disabled for the canonical metric.
        self._step_mask = None
        self._step_row_video_timestep = None
        self._step_spatial_density_scale = None
        self._step_keyframes = None
        self._step_guides = None
        self._step_reference_modality = "av"
        self._step_qwen_control_dropout = False
        self._step_recipe = None
        trigger_probe = bool(getattr(args, "h3_validation_bare_dataset_config", None))
        if trigger_probe and self._probe_base_is_the_live_model(accelerator, network):
            # Decided before any loader, snapshot or forward: the bare pass keys its
            # base branches under its own prefix, which the full fine-tune's
            # step-zero reference file does not carry.
            raise ValueError(
                "--h3_validation_bare_dataset_config needs a trainable network (LoRA); not supported on a full fine-tune"
            )
        if self._validation_dataloader is None:
            self._validation_dataloader = self._build_validation_dataloader(args, accelerator, item_keys=trigger_probe)
        if trigger_probe and getattr(self, "_bare_validation_dataloader", None) is None:
            self._bare_validation_dataloader = self._build_validation_dataloader(
                args, accelerator, args.h3_validation_bare_dataset_config, item_keys=True
            )
        self._trigger_pass = None
        self._trigger_items: dict[str, dict[str, dict[str, list[float]]]] = {"trig": {}, "bare": {}}
        # The triggered pass keeps each item's prompted drift vector so the bare pass
        # can project its own onto it: how much of the trigger's update the caption
        # without the trigger received.
        self._trigger_drift: dict[tuple, torch.Tensor] | None = {} if trigger_probe else None
        self._trigger_leak: dict[int, list[tuple[float, float]]] = {}

        bins = validation_sigma_bins(
            args.validation_timestep_bins,
            minimum=args.validation_min_timestep / 1000.0,
            maximum=args.validation_max_timestep / 1000.0,
            video_shift=args.h3_shift_video,
            audio_shift=args.h3_shift_audio,
        )
        # Random observed-modality training optimizes three distinct tasks. A
        # single random validation draw would make successive measurements
        # incomparable, while reporting only the joint task would hide both
        # conditional directions. Evaluate every direction deterministically.
        if args.h3_observed_modality == "random":
            observed_modes = [None]
            if args.h3_audio_loss_weight > 0:
                observed_modes.append("video")
            if args.h3_video_loss_weight > 0:
                observed_modes.append("audio")
            observed_modes = tuple(observed_modes)
        else:
            observed_modes = (args.h3_observed_modality,)
        validation_tasks = tuple((observed, reference) for observed in observed_modes for reference in ("av", "video", "audio"))
        accumulators = {
            task: H3ValidationAccumulator(
                len(bins),
                balance=args.h3_loss_balance,
                video_weight=0.0 if task[0] == "video" else args.h3_video_loss_weight,
                audio_weight=0.0 if task[0] == "audio" else args.h3_audio_loss_weight,
            )
            for task in validation_tasks
        }
        validation_seed = args.validation_seed if args.validation_seed is not None else args.seed
        sweep_metrics: dict[str, float] = {}
        self._validation_network = network
        self._adapter_prompt_only = bool(getattr(args, "h3_adapter_prompt_only", False))
        self._validation_global_step = int(global_step)
        if (
            getattr(args, "h3_validation_field_probe", False)
            and int(global_step) > 0
            and self._probe_base_is_the_live_model(accelerator, network)
        ):
            # A resumed full fine-tune: its weights are no longer the checkpoint, so
            # the step-zero reference has to come from the file. At step 0 nothing is
            # read -- the reference is taken live and the file rewritten -- so a run
            # that reuses an output name cannot inherit a previous run's reference.
            if accelerator.num_processes != 1:
                raise ValueError(
                    "--h3_validation_field_probe on a full fine-tune keeps its step-zero reference in one process's "
                    "file; validation items are sharded per process, so it supports a single process only"
                )
            self._load_field_probe_snapshot(self._field_probe_snapshot_path(args), self._field_probe_fingerprint(args))
        self._field_ratios = {}
        self._field_cosines = {}
        self._field_distances = {}
        self._null_field_ratios = {}
        self._velocity_errors = {}
        self._velocity_error_ratios = {}
        self._rollout_data_err = {}
        self._rollout_field = []
        self._rollout_field_cos = []
        self._rollout_probe_done = set()
        self._branch_drift = {}
        self._prompted_drift_ratios = {}
        self._base_branch_stats = {}

        block_swap_active = bool(self.blocks_to_swap)
        transformer_was_training = transformer.training
        network_was_training = network.training if network is not None else None
        try:
            transformer.eval()
            if network is not None:
                # LoRA modules are registered below the network but invoked by
                # transformer forwards. Without this, network/rank/module
                # dropout remains active and validation measures a regularized
                # training draw rather than the saved adapter.
                network.eval()
            if block_swap_active:
                # Validation has no backward pass. A training-mode offloader
                # leaves the swapped prefix on CPU because it expects backward
                # hooks to restore it before the next forward.
                transformer.switch_block_swap_for_inference()
            use_ema = bool(getattr(args, "h3_validate_ema", False))
            with self._adapter_ema_weights(accelerator, network) if use_ema else nullcontext() as ema_swapped:
                if use_ema and not ema_swapped:
                    logger.warning("--h3_validate_ema: no EMA yet (first validation before any optimizer step); validating live")
                with preserve_rng_state():
                    for dataset_index, batch in self._validation_dataloader:
                        with self._trigger_capture("trig", batch if trigger_probe else None):
                            self._validate_batch(
                                accelerator,
                                args,
                                transformer,
                                dataset_index,
                                batch,
                                bins,
                                observed_modes,
                                validation_tasks,
                                accumulators,
                                validation_seed,
                            )
                if trigger_probe:
                    # The same items with the trigger removed from the caption: the
                    # per-item numbers land in their own pool and the main pools are
                    # left as they were, so every val/ metric above is unchanged.
                    saved_pools = self._validation_pools()
                    self._reset_validation_pools()
                    self._trigger_pass = "bare"
                    bare_accumulators = {
                        task: H3ValidationAccumulator(
                            len(bins),
                            balance=args.h3_loss_balance,
                            video_weight=0.0 if task[0] == "video" else args.h3_video_loss_weight,
                            audio_weight=0.0 if task[0] == "audio" else args.h3_audio_loss_weight,
                        )
                        for task in validation_tasks
                    }
                    try:
                        with preserve_rng_state():
                            for dataset_index, batch in self._bare_validation_dataloader:
                                with self._trigger_capture("bare", batch):
                                    self._validate_batch(
                                        accelerator,
                                        args,
                                        transformer,
                                        dataset_index,
                                        batch,
                                        bins,
                                        observed_modes,
                                        validation_tasks,
                                        bare_accumulators,
                                        validation_seed,
                                    )
                    finally:
                        self._trigger_pass = None
                        # The stored drift vectors have served; the sweep and the
                        # training steps that follow must not carry them.
                        self._trigger_drift = None
                        self._restore_validation_pools(saved_pools)
                sweep_metrics = self._validate_multiplier_sweep(
                    accelerator, args, transformer, network, bins, observed_modes, validation_tasks, validation_seed
                )
        finally:
            self._step_mask = None
            self._step_keyframes = None
            self._step_guides = None
            self._step_reference_modality = "av"
            self._step_qwen_control_dropout = False
            self._step_recipe = None
            if block_swap_active:
                transformer.switch_block_swap_for_training()
            transformer.train(transformer_was_training)
            if network is not None:
                network.train(network_was_training)

        metrics = {}
        metrics.update(sweep_metrics)
        observed_labels = {None: "joint", "video": "v2a", "audio": "a2v"}
        reduced_metrics = {}
        for (observed, reference), accumulator in accumulators.items():
            reduced = accelerator.reduce(accumulator.reduction_tensor(device=accelerator.device), reduction="sum")
            accumulator.load_reduced_tensor(reduced)
            task_metrics = accumulator.metrics()
            if task_metrics:
                reduced_metrics[(observed, reference)] = task_metrics
        active_references = {reference for _, reference in reduced_metrics}
        active_observed = {observed for observed, _ in reduced_metrics}
        for (observed, reference), task_metrics in reduced_metrics.items():
            if len(active_observed) == 1 and active_references == {"av"}:
                prefix = "val"
            else:
                prefix = f"val/{observed_labels[observed]}"
                if active_references != {"av"}:
                    prefix += f"/ref_{reference}"
            metrics.update({f"{prefix}/{key}": value for key, value in task_metrics.items()})
        # Reported per bin as well as pooled: the field is not lost uniformly, and the
        # high-noise end -- where composition and prompt following are decided -- is
        # both the first to go and the one worth watching.
        for bin_index, ratios in sorted(self._field_ratios.items()):
            if ratios:
                metrics[f"val/field/bin{bin_index}"] = sum(ratios) / len(ratios)
        report_std = bool(getattr(args, "h3_validation_std", False))

        def with_std(key: str, values: list) -> None:
            if not values:
                return
            mean = sum(values) / len(values)
            metrics[key] = mean
            if report_std and len(values) > 1:
                metrics[f"{key}_std"] = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5

        pooled = [ratio for ratios in self._field_ratios.values() for ratio in ratios]
        with_std("val/field", pooled)
        # The ratio is a length, and guidance is a vector. An adapter can hold the
        # length exactly while turning the direction the field pushes in, which the
        # ratio alone would report as a field left untouched, so the two are only
        # meaningful read together: a field survives when both are near 1.
        for bin_index, cosines in sorted(self._field_cosines.items()):
            if cosines:
                metrics[f"val/field_cos/bin{bin_index}"] = sum(cosines) / len(cosines)
        for bin_index, ratios in sorted(self._velocity_error_ratios.items()):
            if ratios:
                metrics[f"val/velocity_err_rel/bin{bin_index}"] = sum(ratios) / len(ratios)
        pooled_rel = [ratio for ratios in self._velocity_error_ratios.values() for ratio in ratios]
        with_std("val/velocity_err_rel", pooled_rel)
        pooled_cos = [cosine for cosines in self._field_cosines.values() for cosine in cosines]
        with_std("val/field_cos", pooled_cos)
        # Reported beside the two it combines, not instead of them: the pair says HOW a
        # field was lost -- shortened, turned, or both -- while this says how far it went.
        for bin_index, distances in sorted(self._field_distances.items()):
            if distances:
                metrics[f"val/field_dist/bin{bin_index}"] = sum(distances) / len(distances)
        pooled_dist = [distance for distances in self._field_distances.values() for distance in distances]
        if pooled_dist:
            metrics["val/field_dist"] = sum(pooled_dist) / len(pooled_dist)
        # Per step as well as pooled: the question is not only how wrong the walk ends
        # up but whether the error compounds, which is what a single-step metric cannot
        # see by construction.
        for step_index, errors in sorted(self._rollout_data_err.items()):  # x0 estimate error along the walk
            if errors:
                metrics[f"val/rollout/x0_err/step{step_index}"] = sum(errors) / len(errors)
        pooled_rollout_data = [error for errors in self._rollout_data_err.values() for error in errors]
        if pooled_rollout_data:
            metrics["val/rollout/x0_err"] = sum(pooled_rollout_data) / len(pooled_rollout_data)
        with_std("val/rollout/field", self._rollout_field)
        with_std("val/rollout/field_cos", self._rollout_field_cos)
        # Error against the raw data velocity, which every arm can be judged by no
        # matter what it optimised. val/loss cannot do that job: a guidance loss, a
        # teacher-matching loss and a rollout objective each report on their own
        # scale, so two arms configured differently are only comparable through a
        # separate offline evaluation. This comes from a forward the probe already
        # ran, which lets any run be placed against any other from the log alone.
        for bin_index, errors in sorted(self._velocity_errors.items()):
            if errors:
                metrics[f"val/velocity_err/bin{bin_index}"] = sum(errors) / len(errors)
        pooled_err = [error for errors in self._velocity_errors.values() for error in errors]
        if pooled_err:
            metrics["val/velocity_err"] = sum(pooled_err) / len(pooled_err)
        # What the field would be with the empty branch held where the base left it
        # and the prompted branch wherever training took it.
        #
        # Read it as an amplitude and nothing more. It is a distance from a fixed point,
        # so it cannot separate "the prompted branch stayed put" from "it went somewhere
        # else and happened to land equally far away" -- and measured on real arms it
        # does invert: ordinary training scores HIGHER here than an arm whose prompted
        # branch demonstrably moved less. For the question "does this adapter still
        # answer prompts the way the checkpoint did", read val/drift/prompted_rel.
        counterfactual = [ratio for ratios in self._null_field_ratios.values() for ratio in ratios]
        if counterfactual:
            metrics["val/field_if_null_pinned"] = sum(counterfactual) / len(counterfactual)
        drifts = [pair for pairs in self._branch_drift.values() for pair in pairs]
        if drifts:
            metrics["val/drift/prompted"] = sum(pair[0] for pair in drifts) / len(drifts)
            metrics["val/drift/empty"] = sum(pair[1] for pair in drifts) / len(drifts)
        for bin_index, ratios in sorted(self._prompted_drift_ratios.items()):
            if ratios:
                metrics[f"val/drift/prompted_rel/bin{bin_index}"] = sum(ratios) / len(ratios)
        # Properties of the frozen base alone; constant over a run and reported for the
        # reference check described at val/base in the docs.
        base_stats = [row for rows in self._base_branch_stats.values() for row in rows]
        if base_stats:
            metrics["val/base/empty_rms"] = sum(row[0] for row in base_stats) / len(base_stats)
            metrics["val/base/prompted_rms"] = sum(row[1] for row in base_stats) / len(base_stats)
            metrics["val/base/cos_prompted_empty"] = sum(row[3] for row in base_stats) / len(base_stats)
            field_rel = [row[2] / row[1] for row in base_stats if row[1] > 0.0]
            if field_rel:
                metrics["val/base/field_rel"] = sum(field_rel) / len(field_rel)
            for bin_index, rows in sorted(self._base_branch_stats.items()):
                metrics[f"val/base/empty_rms/bin{bin_index}"] = sum(row[0] for row in rows) / len(rows)
                metrics[f"val/base/prompted_rms/bin{bin_index}"] = sum(row[1] for row in rows) / len(rows)
                rel = [row[2] / row[1] for row in rows if row[1] > 0.0]
                if rel:
                    metrics[f"val/base/field_rel/bin{bin_index}"] = sum(rel) / len(rel)
                metrics[f"val/base/cos_prompted_empty/bin{bin_index}"] = sum(row[3] for row in rows) / len(rows)
        pooled_drift = [ratio for ratios in self._prompted_drift_ratios.values() for ratio in ratios]
        with_std("val/drift/prompted_rel", pooled_drift)
        trigger_items = getattr(self, "_trigger_items", None) or {}
        paired = [
            (trigger_items["trig"][item], trigger_items["bare"][item])
            for item in trigger_items.get("trig", {})
            if item in trigger_items.get("bare", {})
        ]
        if paired:
            # Conditionality of what was learned: how much more the adapter moves the
            # prediction with the trigger in the caption than without it, and how much
            # more it improves the fit with the trigger than without. An adapter that
            # learned the corpus rather than the concept scores about zero on both.
            def item_mean(values: list[float]) -> float | None:
                return sum(values) / len(values) if values else None

            drift_gain, err_gain, bare_drift, bare_err = [], [], [], []
            for trig, bare in paired:
                t_drift, b_drift = item_mean(trig["drift"]), item_mean(bare["drift"])
                t_err, b_err = item_mean(trig["err"]), item_mean(bare["err"])
                if t_drift is not None and b_drift is not None:
                    drift_gain.append(t_drift - b_drift)
                    bare_drift.append(b_drift)
                if t_err is not None and b_err is not None:
                    err_gain.append(b_err - t_err)
                    bare_err.append(b_err)
            metrics["val/trigger/pairs"] = float(len(paired))
            with_std("val/trigger/drift_bare", bare_drift)
            with_std("val/trigger/drift_gain", drift_gain)
            with_std("val/trigger/err_rel_bare", bare_err)
            with_std("val/trigger/err_gain", err_gain)
            # Per sigma bin: at a low-noise data state the clip itself already shows
            # the concept, so the caption adds little there; the trigger's effect
            # lives at the high-noise end, where the state is close to pure noise.
            bins_seen = sorted({b for trig, bare in paired for b in (*trig["drift_bins"], *bare["drift_bins"])})
            for b in bins_seen:
                gains = []
                for trig, bare in paired:
                    t_bin, b_bin = item_mean(trig["drift_bins"].get(b, [])), item_mean(bare["drift_bins"].get(b, []))
                    if t_bin is not None and b_bin is not None:
                        gains.append(t_bin - b_bin)
                if gains:
                    metrics[f"val/trigger/drift_gain/bin{b}"] = sum(gains) / len(gains)
                err_gains = []
                for trig, bare in paired:
                    t_bin, b_bin = item_mean(trig["err_bins"].get(b, [])), item_mean(bare["err_bins"].get(b, []))
                    if t_bin is not None and b_bin is not None:
                        err_gains.append(b_bin - t_bin)
                if err_gains:
                    metrics[f"val/trigger/err_gain/bin{b}"] = sum(err_gains) / len(err_gains)
            leak = getattr(self, "_trigger_leak", None) or {}
            if leak:
                metrics["val/trigger/leak_pairs"] = float(sum(len(rows) for rows in leak.values()))
                with_std("val/trigger/leak_share", [share for rows in leak.values() for share, _cos in rows])
                with_std("val/trigger/leak_cos", [cos for rows in leak.values() for _share, cos in rows])
                for b, rows in sorted(leak.items()):
                    metrics[f"val/trigger/leak_share/bin{b}"] = sum(share for share, _cos in rows) / len(rows)
                    metrics[f"val/trigger/leak_cos/bin{b}"] = sum(cos for _share, cos in rows) / len(rows)
        self._record_reamplify_field_measurement(args, accelerator, network, bins, int(global_step))
        if metrics and len(accelerator.trackers) > 0:
            accelerator.log(metrics, step=global_step)
        accelerator.print("MiniMax H3 validation: " + ", ".join(f"{key}={value:.6g}" for key, value in metrics.items()))
        if (
            getattr(args, "h3_validation_field_probe", False)
            and int(global_step) == 0
            and self._field_base_branches
            and self._probe_base_is_the_live_model(accelerator, network)
            and accelerator.num_processes == 1
        ):
            self._save_field_probe_snapshot(self._field_probe_snapshot_path(args), self._field_probe_fingerprint(args))

    @staticmethod
    def _probe_base_is_the_live_model(accelerator, network) -> bool:
        """True when nothing can be switched off to reach the frozen base.

        A LoRA run reaches the checkpoint by disabling its network for one forward.
        A full fine-tune trains the checkpoint itself: its "network" is the dense
        module, which has no ``set_enabled``, and the only moment its weights ARE
        the base is step zero.
        """
        if network is None:
            return True
        unwrap = getattr(accelerator, "unwrap_model", None)
        module = unwrap(network) if callable(unwrap) else network
        return not callable(getattr(module, "set_enabled", None))

    @staticmethod
    def _field_probe_snapshot_path(args) -> str:
        return os.path.join(args.output_dir, f"{args.output_name}_field_probe_base.pt")

    @staticmethod
    def _field_probe_fingerprint(args) -> dict[str, str]:
        """What the stored reference is a reference FOR.

        The cache keys name an item by its position in the validation set and a sigma
        by its bin, and both are meaningless under another validation config, seed,
        item cap or checkpoint. The fingerprint records those so a file left by a
        different configuration is refused rather than read as if it matched.
        """

        def file_digest(path):
            if not path or not os.path.exists(path):
                return str(path)
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            return digest.hexdigest()

        def file_identity(path):
            if not path or not os.path.exists(path):
                return str(path)
            stat = os.stat(path)
            return f"{os.path.abspath(path)}:{stat.st_size}:{stat.st_mtime_ns}"

        fingerprint = {
            "dit": file_identity(getattr(args, "dit", None)),
            "validation_dataset_config": file_digest(getattr(args, "validation_dataset_config", None)),
            "validation_seed": str(args.validation_seed if getattr(args, "validation_seed", None) is not None else args.seed),
            "max_validation_items": str(getattr(args, "max_validation_items", None)),
            "h3_training_mode": str(getattr(args, "h3_training_mode", None)),
        }
        if getattr(args, "h3_frozen_nvfp4", False):
            fingerprint["h3_frozen_nvfp4"] = "True"
        return fingerprint

    def _reamplify_field_fingerprint(self, args) -> dict[str, object]:
        """Bind the validation task grid and image sigma route used by automatic scaling."""
        fingerprint = {
            "field_probe": self._field_probe_fingerprint(args),
            "observed_modality": getattr(args, "h3_observed_modality", None),
            "video_enabled": float(getattr(args, "h3_video_loss_weight", 1.0)) > 0,
            "audio_enabled": float(getattr(args, "h3_audio_loss_weight", 1.0)) > 0,
            "image_timestep_sampling": _effective_image_timestep_sampling(args),
            "image_flow_shift": getattr(args, "h3_image_flow_shift", None),
        }
        if getattr(args, "h3_overlay_weights", None):
            fingerprint["composition"] = self._reamplify_overlay_identity_bound or self._reamplify_overlay_identity(args)
            fingerprint["base_policy"] = "stock_without_overlay"
        return fingerprint

    def _save_field_probe_snapshot(self, path: str, fingerprint: dict[str, str]) -> None:
        """Keep the step-zero base reference beside the checkpoints, for resumes."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {"fingerprint": dict(fingerprint), "gaps": dict(self._field_base_gaps), "branches": dict(self._field_base_branches)},
            path,
        )
        logger.info("MiniMax H3 field probe: saved the frozen-base reference of %d items to %s", len(self._field_base_gaps), path)

    def _load_field_probe_snapshot(self, path: str, fingerprint: dict[str, str]) -> None:
        if self._field_probe_snapshot_loaded or self._field_base_gaps:
            return
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"--h3_validation_field_probe on a resumed full fine-tune needs the step-zero reference {path}, "
                "which this run did not write; start it over with --validate_at_start, or drop the probe"
            )
        # Tensors, strings, numbers and tuple keys only, so the safe unpickler suffices.
        payload = torch.load(path, map_location="cpu", weights_only=True)
        stored = payload.get("fingerprint", {})
        mismatched = sorted(name for name in set(stored) | set(fingerprint) if stored.get(name) != fingerprint.get(name))
        if mismatched:
            raise ValueError(
                f"the field-probe reference {path} was taken under a different {', '.join(mismatched)}; "
                "its per-item pairs do not describe this validation, so it is refused"
            )
        self._field_base_gaps.update(payload["gaps"])
        self._field_base_branches.update(payload["branches"])
        self._field_probe_snapshot_loaded = True
        logger.info("MiniMax H3 field probe: read the frozen-base reference of %d items from %s", len(self._field_base_gaps), path)

    def _validate_batch(
        self,
        accelerator,
        args,
        transformer,
        dataset_index,
        batch,
        bins,
        observed_modes,
        validation_tasks,
        accumulators,
        validation_seed,
    ) -> None:
        latents = self.get_primary_latents(batch)
        if latents.shape[0] != 1:
            raise ValueError("MiniMax H3 validation requires dataset batch_size = 1")
        has_video = "latents" in batch or latents.ndim == 5
        has_audio = H3_AUDIO_LATENTS_KEY in batch
        video_source = batch.get("latents", latents if latents.ndim == 5 else None)
        video_latents = video_source.to(accelerator.device, dtype=self.dit_dtype) if has_video else None
        audio_latents = batch[H3_AUDIO_LATENTS_KEY].to(accelerator.device, dtype=self.dit_dtype) if has_audio else None
        spatial_tokens = bool(args.h3_audio_only_spatial_tokens and not has_video and has_audio)
        if spatial_tokens:
            video_latents = self._build_audio_only_spatial_tokens(audio_latents)
        # Indexed one-frame caches carry the two-latent silence placeholder as
        # their audio stream. They still use the image schedule; audio presence
        # must not turn them back into short-video training.
        is_image = has_video and (video_latents.shape[2] == 1 or _one_frame_target_slot_count(batch) > 0)
        _require_one_frame_opt_in(args, batch, video_latents)
        if len(observed_modes) == 1 and observed_modes[0] is not None and not (has_video and has_audio):
            raise ValueError("H3 observed-modality validation requires cached video and audio targets")

        batch_observed_modes = list(observed_modes)
        if len(observed_modes) > 1:
            valid_video = self._target_has_valid_elements(batch, "video_loss_mask", has_video)
            valid_audio = self._target_has_valid_elements(batch, "audio_loss_mask", has_audio)
            batch_observed_modes = []
            if (valid_video and args.h3_video_loss_weight > 0) or (valid_audio and args.h3_audio_loss_weight > 0):
                batch_observed_modes.append(None)
            if has_video and has_audio and valid_audio and args.h3_audio_loss_weight > 0:
                batch_observed_modes.append("video")
            if has_video and has_audio and valid_video and args.h3_video_loss_weight > 0:
                batch_observed_modes.append("audio")

        probabilities = batch.get(H3_REFERENCE_MODALITY_PROBABILITIES_KEY)
        batch_reference_modes = ("av",)
        if probabilities is not None:
            if isinstance(probabilities, (list, tuple)):
                if len(probabilities) != 1:
                    raise ValueError("H3 validation reference modality probabilities must contain one batch item")
                probabilities = probabilities[0]
            if probabilities.ndim == 2 and probabilities.shape[0] == 1:
                probabilities = probabilities[0]
            probabilities = probabilities.detach().to(device="cpu", dtype=torch.float32)
            if probabilities.shape != (3,):
                raise ValueError("H3 validation reference modality probabilities must have shape [3]")
            batch_reference_modes = tuple(
                modality for modality, probability in zip(("av", "video", "audio"), probabilities) if float(probability) > 0
            )

        for sigma_bin in bins:
            if video_latents is not None:
                video_noise_seed = derive_validation_seed(
                    validation_seed,
                    dataset_index=dataset_index,
                    bin_index=sigma_bin.index,
                    stream="video-noise",
                )
                seed_validation_forward(video_noise_seed)
                video_noise = self._slot_coupled_noise(args, batch, torch.randn_like(video_latents))
            else:
                video_noise = None
            if audio_latents is not None:
                audio_noise_seed = derive_validation_seed(
                    validation_seed,
                    dataset_index=dataset_index,
                    bin_index=sigma_bin.index,
                    stream="audio-noise",
                )
                seed_validation_forward(audio_noise_seed)
                audio_noise = torch.randn_like(audio_latents)
            else:
                audio_noise = None

            base_sigma = torch.tensor([sigma_bin.base_sigma], device=accelerator.device, dtype=torch.float32)
            if is_image:
                image_sampling = _effective_image_timestep_sampling(args)
                if image_sampling == "krea2_shift" or args.h3_image_flow_shift is not None:
                    base_sigma = image_validation_sigma(
                        base_sigma,
                        latent_height=video_latents.shape[-2],
                        latent_width=video_latents.shape[-1],
                        flow_shift=args.h3_image_flow_shift,
                    )
            for observed in batch_observed_modes:
                for reference in batch_reference_modes:
                    task = (observed, reference)
                    if task not in validation_tasks:
                        continue
                    self._step_reference_modality = reference
                    self._validate_observed_variant(
                        accelerator,
                        args,
                        transformer,
                        dataset_index,
                        batch,
                        sigma_bin,
                        observed,
                        video_latents,
                        audio_latents,
                        video_noise,
                        audio_noise,
                        base_sigma,
                        is_image,
                        accumulators[task],
                        validation_seed,
                        spatial_tokens,
                    )
            self._step_reference_modality = "av"

    def _validate_observed_variant(
        self,
        accelerator,
        args,
        transformer,
        dataset_index,
        batch,
        sigma_bin,
        observed,
        video_latents,
        audio_latents,
        video_noise,
        audio_noise,
        base_sigma,
        is_image,
        accumulator,
        validation_seed,
        spatial_tokens,
    ) -> None:
        inputs = prepare_joint_noisy_inputs(
            video_latents,
            audio_latents,
            video_noise,
            audio_noise,
            base_sigma,
            video_shift=1.0 if is_image else args.h3_shift_video,
            audio_shift=1.0 if is_image else args.h3_shift_audio,
            observed=observed,
        )
        video_weight = 0.0 if observed == "video" or spatial_tokens else args.h3_video_loss_weight
        audio_weight = 0.0 if observed == "audio" else args.h3_audio_loss_weight

        # Validation uses the configured task, not whichever random mask or
        # keyframes survived from the last train step. Re-draw them
        # deterministically and use the same effective loss mask as training.
        conditioning_seed = derive_validation_seed(
            validation_seed,
            dataset_index=dataset_index,
            # Keep conditioning fixed across sigma bins and observed variants,
            # so their metrics isolate the intended axis of comparison.
            bin_index=0,
            stream="conditioning",
        )
        seed_validation_forward(conditioning_seed)
        self._step_keyframes = self._resolve_keyframe_anchors(inputs.video)
        self._step_guides = self._resolve_guide_specs(inputs.video, inputs.audio)
        # Validation measures one fixed recipe so successive numbers stay
        # comparable; a run that mixes masking and extension per step reports the
        # masked one, since the two cannot share a step.
        self._step_recipe = "mask" if all(self._configured_recipes()) else None
        self._step_mask = self._draw_step_mask(inputs, tuple(VIDEO_DIT_PATCH_SIZE), batch)
        effective_video_mask = self._mask_to_loss(
            self._extension_masked(batch.get("video_loss_mask"), inputs.video_target, self._active_extension_video_frames, axis=-3),
            inputs.video_target,
            None if self._step_mask is None else self._step_mask.video_latent,
            axis=-3,
        )
        effective_audio_mask = self._mask_to_loss(
            self._extension_masked(
                batch.get("audio_loss_mask"), inputs.audio_target, self._active_extension_audio_latents, axis=-1
            ),
            inputs.audio_target,
            None if self._step_mask is None else self._step_mask.audio_latent,
            axis=-1,
        )

        forward_seed = derive_validation_seed(
            validation_seed,
            dataset_index=dataset_index,
            bin_index=sigma_bin.index,
            stream="model-forward",
        )
        seed_validation_forward(forward_seed)
        if args.h3_guidance_distillation_scale is not None:
            missing_empty = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
            if missing_empty:
                raise KeyError("guidance-consistent H3 validation is missing " + ", ".join(missing_empty))
            fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
            # Mirror the training empty branch: it is an auxiliary forward, so it
            # must use the same INT8-attention calibration or validation measures
            # a different model than training optimizes.
            int8_context = getattr(transformer, "int8_attention_context", None)
            with (
                torch.random.fork_rng(devices=fork_devices),
                int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                self._guidance_null_context(args, accelerator, self._validation_network),
            ):
                empty_prediction = self._predict(
                    accelerator,
                    transformer,
                    batch,
                    inputs,
                    conditioning="empty",
                )
        prediction = self._predict(
            accelerator,
            transformer,
            batch,
            inputs,
            conditioning="prompt",
        )
        if args.h3_guidance_distillation_scale is not None:
            prediction, loss_inputs = self._guidance_loss_inputs(args, prediction, empty_prediction, inputs)
        else:
            loss_inputs = inputs

        video_sample_weight = self._sample_weight(args, inputs.video_sigma) if video_latents is not None else None
        audio_sample_weight = self._sample_weight(args, inputs.audio_sigma, modality="audio") if audio_latents is not None else None
        if prediction.video is not None and loss_inputs.video_target is not None and video_weight > 0:
            total, count = masked_squared_error_sum(
                prediction.video,
                loss_inputs.video_target,
                effective_video_mask,
                sample_weight=video_sample_weight,
                mask_normalization=args.h3_loss_mask_normalization,
                balance=args.h3_loss_balance,
            )
            accumulator.add(sigma_bin.index, "video", total, count)
        if prediction.audio is not None and loss_inputs.audio_target is not None and audio_weight > 0:
            total, count = masked_squared_error_sum(
                prediction.audio,
                loss_inputs.audio_target,
                effective_audio_mask,
                sample_weight=audio_sample_weight,
                mask_normalization=args.h3_loss_mask_normalization,
                balance=args.h3_loss_balance,
            )
            accumulator.add(sigma_bin.index, "audio", total, count)

        if int(getattr(args, "h3_validation_rollout_probe", 0) or 0) > 0:
            self._probe_rollout_field(
                accelerator,
                args,
                transformer,
                batch,
                effective_video_mask,
                dataset_index=dataset_index,
                observed=observed,
            )
        if getattr(args, "h3_validation_field_probe", False):
            self._probe_guidance_field(
                accelerator,
                args,
                transformer,
                batch,
                inputs,
                effective_video_mask,
                dataset_index=dataset_index,
                sigma_bin=sigma_bin,
                observed=observed,
            )

        self._step_mask = None
        self._step_keyframes = None
        self._step_guides = None
        self._step_recipe = None

    @staticmethod
    def _masked_cosine(lhs, rhs, mask):
        """Cosine between two fields over the authored elements only."""
        left = lhs.float().flatten()
        right = rhs.float().flatten()
        if mask is not None:
            valid = mask.to(device=lhs.device, dtype=torch.float32).expand_as(lhs).flatten()
            left = left * valid
            right = right * valid
        denominator = float(left.norm()) * float(right.norm())
        if denominator == 0.0:
            return 0.0
        return float(torch.dot(left, right)) / denominator

    @staticmethod
    def _masked_projection(lhs, rhs, mask) -> tuple[float, float]:
        """``lhs`` projected onto ``rhs`` over the authored elements: the share
        ``<lhs, rhs> / <rhs, rhs>`` and the cosine between the two. Both 0 when
        either is empty."""
        left = lhs.float().flatten()
        right = rhs.float().flatten().to(left.device)
        if mask is not None:
            valid = mask.to(device=left.device, dtype=torch.float32).expand_as(lhs).flatten()
            left = left * valid
            right = right * valid
        right_norm = float(right.norm())
        left_norm = float(left.norm())
        if right_norm == 0.0 or left_norm == 0.0:
            return 0.0, 0.0
        dot = float(torch.dot(left, right))
        return dot / (right_norm * right_norm), dot / (left_norm * right_norm)

    @staticmethod
    def _masked_rms(tensor, mask):
        """Root mean square over the authored elements only."""
        if mask is None:
            return float(tensor.float().pow(2).mean().sqrt())
        valid = mask.to(device=tensor.device, dtype=torch.float32).expand_as(tensor)
        count = float(valid.sum())
        if count == 0.0:
            return 0.0
        return float((tensor.float().pow(2) * valid).sum().div(count).sqrt())

    @torch.no_grad()
    def _probe_rollout_field(
        self,
        accelerator,
        args,
        transformer,
        batch,
        video_mask,
        *,
        dataset_index,
        observed,
    ) -> None:
        """The field where the model actually ends up, not where the data is.

        Every field number this trainer reports so far is taken at a noised DATA
        state: a clip from the set, corrupted to some sigma. Generation never visits
        those states. It starts at noise and walks a trajectory of its own, and each
        step lands on whatever the previous step produced, errors included. A method
        whose whole mechanism is correcting that walk -- supervising the student where
        its own sampler goes rather than where the data is -- cannot show up in a
        single-step measurement on data states, however carefully that measurement is
        made. It is not that the metric is imprecise there; it is looking elsewhere.

        This probe rolls the adapted model out from pure noise under the prompt, and
        rolls the frozen base out from the identical noise, then reports two things at
        the states reached:

        ``val/rollout/x0_err`` -- how wrong the clean-clip estimate is at every state
        the adapted model's own walk visits, per step and pooled. Error that grows
        with the step index is compounding error, which is a different failure from a
        uniformly different model, and only the per-step shape tells them apart.

        ``val/rollout/field`` -- the prompted-to-empty gap of both models measured at
        the SAME state, the one the adapted model reached. Normalising there rather
        than at each model's own endpoint isolates the difference between the models
        from the difference between the states.

        Cost is ``2 * steps + 4`` no-grad forwards per validation, paid once per
        dataset and observed modality rather than per item and bin.
        """
        steps = int(getattr(args, "h3_validation_rollout_probe", 0) or 0)
        if steps <= 0:
            return
        video_latents = batch.get("latents")
        if video_latents is None:
            return
        key = (dataset_index, observed, self._step_reference_modality)
        if key in self._rollout_probe_done:
            return
        self._rollout_probe_done.add(key)
        network = self._validation_network
        if network is None:
            raise ValueError(
                "--h3_validation_rollout_probe requires a trainable network: it evaluates the frozen base at the state "
                "the adapted model walked to, which a full fine-tune has no frozen base to evaluate"
            )
        merged = getattr(self, "_merged_base_weight_paths", None)
        if merged:
            # Same reason as the data-state probe: the base rollout is produced by
            # switching the trainable network off, and an adapter merged at load
            # time cannot be switched off, so every ratio would be taken against
            # the checkpoint plus that adapter while being labelled the base.
            raise ValueError(
                "--h3_validation_rollout_probe rolls the frozen checkpoint out as its reference, but --base_weights "
                "merged " + ", ".join(merged) + " into it at load time, where nothing can switch them off; "
                "drop the probe or the base weights"
            )
        set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_validation_rollout_probe")
        int8_context = getattr(transformer, "int8_attention_context", None)
        fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []

        stop = float(getattr(args, "h3_validation_rollout_stop", 0.5))
        # Window 1 rather than 0: the schedule builder rejects an empty window, and
        # the one extra sigma past the stop is simply never stepped to. Indices 0..steps
        # carry the walk; index steps is where the field is read.
        base_sigmas = torch.tensor(rollout_base_sigmas(stop, steps, 1), dtype=torch.float32)
        video_sigmas = shift_sigma(base_sigmas, VIDEO_FLOW_SHIFT)
        audio_sigmas = shift_sigma(base_sigmas, AUDIO_FLOW_SHIFT)
        video_latents = video_latents.to(device=accelerator.device)

        def predict(state, index, conditioning):
            inputs = self._rollout_state(
                video=state,
                audio=None,
                video_sigma=video_sigmas[index : index + 1],
                audio_sigma=audio_sigmas[index : index + 1],
            )
            with (
                torch.random.fork_rng(devices=fork_devices),
                int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
            ):
                return self._predict(accelerator, transformer, batch, inputs, conditioning=conditioning).video

        def walk(enabled, start):
            set_enabled(enabled)
            try:
                state = start.clone()
                for index in range(steps):
                    velocity = predict(state, index, "prompt")
                    if velocity is None:
                        return state
                    state = euler_advance(state, velocity, float(video_sigmas[index]), float(video_sigmas[index + 1]))
                return state
            finally:
                set_enabled(True)

        # One noise draw shared by both walks: the trajectories must differ because
        # the models differ, not because they started apart.
        start = self._slot_coupled_noise(args, batch, self._rollout_noise(video_latents))
        adapted_end = walk(True, start)
        walk(False, start)

        # What the model believes the clean clip is, asked at every state its own walk
        # reaches.
        #
        # This exists because the two axes this study measures disagree with what a
        # viewer sees. An arm whose single-step velocity error is indistinguishable from
        # the untrained checkpoint -- 0.52 against 0.51 -- beat that checkpoint 9.5 to
        # 6.0 in a blind comparison on held-out scenes. Both cannot be true of a metric
        # that captures what matters, and the difference between them is that generation
        # walks thirty steps while velocity_err reads one, at a state the walk never
        # visits.
        #
        # H3 predicts the data-pointing velocity v = x0 - eps at x_t = (1 - s) x0 + s eps,
        # so the clean estimate is recoverable exactly: x0_hat = x_t + s * v. That makes
        # a ground truth available at every point of a rollout, without the rollout
        # needing to end anywhere in particular -- and x0_hat is what the sampler is
        # really steering, so being wrong about it is what a viewer eventually sees.
        #
        # Measured on the ADAPTED model along ITS OWN trajectory. Both halves matter: a
        # walk down the base's states would ask a question about the base, and reading
        # x0_hat at a noised data state would be velocity_err again in different units.
        latents = video_latents.float()
        set_enabled(True)
        state = start.clone()
        for index in range(steps):
            velocity = predict(state, index, "prompt")
            if velocity is None:
                break
            sigma_now = float(video_sigmas[index])
            estimate = state + sigma_now * velocity.float()
            energy = self._masked_rms(latents, video_mask)
            if energy > 0.0:
                self._rollout_data_err.setdefault(index, []).append(self._masked_rms(estimate - latents, video_mask) / energy)
            state = euler_advance(state, velocity, sigma_now, float(video_sigmas[index + 1]))

        def field_at(state, enabled):
            set_enabled(enabled)
            try:
                prompted = predict(state, steps, "prompt")
                empty = predict(state, steps, "empty")
            finally:
                set_enabled(True)
            return None if prompted is None or empty is None else prompted - empty

        adapted_field = field_at(adapted_end, True)
        base_field = field_at(adapted_end, False)
        if adapted_field is None or base_field is None:
            return
        base_size = self._masked_rms(base_field, video_mask)
        if base_size <= 0.0:
            return
        self._rollout_field.append(self._masked_rms(adapted_field, video_mask) / base_size)
        self._rollout_field_cos.append(self._masked_cosine(adapted_field, base_field, video_mask))

    @torch.no_grad()
    def _probe_guidance_field(
        self,
        accelerator,
        args,
        transformer,
        batch,
        inputs,
        video_mask,
        *,
        dataset_index,
        sigma_bin,
        observed,
    ) -> None:
        """How much of the base model's prompted-to-empty field the adapter still carries.

        A LoRA trained on a guidance-distilled checkpoint is not constrained to keep
        the difference between its prompted and its empty-prompt prediction, and that
        difference is what the checkpoint answers prompts with. Losing it is invisible
        in the training loss -- the loss goes down either way -- and shows up only
        later, as prompts being ignored and as detail the model had to invent falling
        apart. Reporting it during training turns a post-hoc audit into a curve.

        The quantity is the ratio of the adapter's field to the frozen base's, on the
        same items at the same noise: 1.0 means untouched, 0 means erased. The
        denominator does not change while training runs, so it is measured once and
        cached; after the first validation the probe costs two no-grad forwards per
        item and bin.

        Both branches are recomputed here rather than reused from the caller. The
        prompted prediction there has already been rewritten by the guidance loss when
        that objective is active, and a probe that silently measures a different
        quantity depending on which loss is configured would be worse than no probe.
        """
        if inputs.video is None:
            return
        missing_empty = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
        if missing_empty:
            raise KeyError(
                "--h3_validation_field_probe compares the prompted branch against the empty one and therefore "
                "requires --cache_guidance_empty; missing " + ", ".join(missing_empty)
            )
        network = self._validation_network
        # A full fine-tune has no network to switch off: the checkpoint it started from
        # exists only at step zero, so the base pair is taken then and kept (and written
        # beside the checkpoints, see _save_field_probe_snapshot). Later validations
        # reuse it, and an item without a stored pair cannot be measured at all.
        merged = getattr(self, "_merged_base_weight_paths", None)
        if merged:
            # Every number this probe reports is a ratio against the checkpoint, formed
            # by disabling the trainable network for one pair of forwards. --base_weights
            # is folded into the transformer at load time and cannot be switched off, so
            # the reference silently becomes "the checkpoint plus that adapter" and the
            # ratios land on a scale no other run shares -- while looking entirely
            # ordinary. Refusing is the only honest option: there is nothing to warn
            # about that a reader of the numbers could act on later.
            raise ValueError(
                "--h3_validation_field_probe measures against the checkpoint, but --base_weights merged "
                + ", ".join(merged)
                + " into it and a merge cannot be undone for one forward. Drop --base_weights, or drop the probe"
            )
        live_base = self._probe_base_is_the_live_model(accelerator, network)
        key = (dataset_index, sigma_bin.index, observed, self._step_reference_modality)
        if getattr(self, "_trigger_pass", None) == "bare":
            # The bare caption is a different conditioning: its base branches are
            # cached under their own key, never mixed with the triggered ones.
            key = ("bare",) + key
        if live_base and key not in self._field_base_gaps and int(getattr(self, "_validation_global_step", 0) or 0) != 0:
            raise ValueError(
                "--h3_validation_field_probe on a full fine-tune measures against a reference taken at step 0, and "
                f"none covers validation item {dataset_index} at sigma bin {sigma_bin.index}; start the run with "
                "--validate_at_start from the untouched checkpoint, or resume beside its <output_name>_field_probe_base.pt"
            )
        if live_base:

            def set_enabled(enabled: bool) -> None:
                del enabled

        else:
            set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_validation_field_probe")
        fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
        int8_context = getattr(transformer, "int8_attention_context", None)

        def branches():
            # Both branches of one measurement must see the same stochastic
            # conditioning, or their difference reports the draw rather than the
            # prompt. Forking around each keeps the pair aligned and leaves the rest
            # of the validation's RNG stream untouched.
            #
            # The tensors are returned rather than reduced to a length here: the
            # angle between two fields, the counterfactual and the per-branch drift
            # all read them, and none of those can be recovered from a scalar.
            out = {}
            for branch in ("prompt", "empty"):
                with (
                    torch.random.fork_rng(devices=fork_devices),
                    int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                ):
                    out[branch] = self._predict(accelerator, transformer, batch, inputs, conditioning=branch).video
            return out["prompt"], out["empty"]

        fresh_base = None
        if key not in self._field_base_gaps:
            set_enabled(False)
            try:
                with (
                    self._overlay_disabled(self._reamplify_schedule == REAMPLIFY_AUTO and self._overlay_network is not None),
                    self._runtime_base_enabled(False),
                ):
                    base_prompted, base_empty = branches()
                self._field_base_gaps[key] = (
                    0.0 if base_prompted is None or base_empty is None else self._masked_rms(base_prompted - base_empty, video_mask)
                )
                # The base is fixed for the run, so keeping its two branches costs
                # the same one-off pair of forwards the denominator already paid.
                if base_prompted is not None and base_empty is not None:
                    self._field_base_branches[key] = (base_prompted.detach().cpu(), base_empty.detach().cpu())
                fresh_base = (base_prompted, base_empty)
            finally:
                set_enabled(True)

        if live_base and fresh_base is not None:
            # Step zero of a full fine-tune: the live model IS the base, so the pair
            # just taken is also the adapted pair, and two forwards are saved.
            adapted_prompted, adapted_empty = fresh_base
        else:
            adapted_prompted, adapted_empty = branches()
        adapted_pair = None
        if adapted_prompted is not None and adapted_empty is not None:
            adapted_pair = (adapted_prompted.detach().cpu(), adapted_empty.detach().cpu())
        base_pair = self._field_base_branches.get(key)
        if base_pair is not None:
            # The base's own two branches, as a check that the empty-prompt reference every
            # field metric and anchor measures against is a sane one: comparable in size to
            # the prompted prediction, neither vanishing nor exploding, and not its copy.
            base_stats = getattr(self, "_base_branch_stats", None)
            if base_stats is None:
                base_stats = self._base_branch_stats = {}
            base_stats.setdefault(sigma_bin.index, []).append(
                (
                    self._masked_rms(base_pair[1], video_mask),
                    self._masked_rms(base_pair[0], video_mask),
                    self._masked_rms(base_pair[0] - base_pair[1], video_mask),
                    self._masked_cosine(base_pair[0], base_pair[1], video_mask),
                )
            )
        if adapted_prompted is not None and inputs.video_target is not None:
            target = inputs.video_target.to(device=adapted_prompted.device, dtype=torch.float32)
            error, _ = masked_squared_error_sum(adapted_prompted.float(), target, video_mask)
            energy, _ = masked_squared_error_sum(target, torch.zeros_like(target), video_mask)
            if float(energy) > 0.0:
                self._velocity_errors.setdefault(sigma_bin.index, []).append(float(error) / float(energy))
            # The same error carried by the untouched checkpoint, and the ratio between
            # them.
            #
            # The absolute number is unreadable on its own: 0.10 is a good fit on one
            # dataset and a bad one on another, because it is measured against whatever
            # velocities that data happens to contain. The ratio is not -- 1.0 means the
            # adapter predicts the data no better than the checkpoint it started from,
            # and 0 would mean perfectly. That turns "did this run learn anything" into
            # a number readable from its own log, with no second run to compare against.
            #
            # It matters because an adapter can look excellent on every preservation
            # metric for the trivial reason that it barely moved. Measured: an arm that
            # scored best of its group on how little it disturbed the base had covered
            # about a seventh of the distance ordinary training covers, and the two facts
            # are the same fact. Reported beside the preservation numbers so that reading
            # cannot be made by accident.
            #
            # Free: the base prediction is already cached for the field comparison, so
            # this costs one more masked reduction and no forward.
            if base_pair is not None:
                base_error, _ = masked_squared_error_sum(base_pair[0].to(target.device).float(), target, video_mask)
                if float(base_error) > 0.0:
                    self._velocity_error_ratios.setdefault(sigma_bin.index, []).append(float(error) / float(base_error))

        base_gap = self._field_base_gaps[key]
        if base_pair is not None and adapted_pair is not None:
            prompted_drift = self._masked_rms(adapted_pair[0] - base_pair[0], video_mask)
            self._branch_drift.setdefault(sigma_bin.index, []).append(
                (prompted_drift, self._masked_rms(adapted_pair[1] - base_pair[1], video_mask))
            )
            # The same drift as a share of the base's own field, which is the form that
            # can be compared across datasets and across runs -- the raw value is in the
            # units of whatever velocities the data happened to contain.
            #
            # This is the number to read when asking whether an adapter still answers
            # prompts the way the checkpoint did. It is the only one here that no
            # preservation term can flatter: the empty branch cancels out of it exactly,
            # since (prompted_adapter - base_empty) - (base_prompted - base_empty) is
            # just prompted_adapter - base_prompted. A method that holds the empty
            # branch still scores nothing here for doing so.
            if base_gap > 0.0:
                self._prompted_drift_ratios.setdefault(sigma_bin.index, []).append(prompted_drift / base_gap)
            drift_store = getattr(self, "_trigger_drift", None)
            if drift_store is not None:
                # The leak: the adapter's move on the caption WITHOUT the trigger,
                # projected onto its move on the same item and state WITH it. A
                # conditional concept leaves the bare prompt alone along that direction
                # (share near 0); an unconditional one applies the same update to
                # both (share near 1). drift_gain cannot tell these apart from a bare
                # branch that merely moved elsewhere, e.g. toward the corpus.
                drift_vector = adapted_pair[0] - base_pair[0]
                # The validation noise is seeded from the dataset index, so the pair is
                # only the same state when the bare set lists the items in the same
                # order; an item found at another index pairs with nothing.
                item_key = (batch_item_key(batch), dataset_index, sigma_bin.index, observed, self._step_reference_modality)
                if getattr(self, "_trigger_pass", None) == "bare":
                    triggered = drift_store.get(item_key)
                    if triggered is not None:
                        self._trigger_leak.setdefault(sigma_bin.index, []).append(
                            self._masked_projection(drift_vector, triggered, video_mask)
                        )
                else:
                    drift_store[item_key] = drift_vector
        if base_gap <= 0.0:
            # The base has no field to lose at this state, so a ratio would divide by
            # noise. Skipping keeps one degenerate item from dominating the average.
            return
        if adapted_pair is None:
            return
        ratio = self._masked_rms(adapted_pair[0] - adapted_pair[1], video_mask) / base_gap
        self._field_ratios.setdefault(sigma_bin.index, []).append(ratio)
        if base_pair is not None:
            cosine = self._masked_cosine(adapted_pair[0] - adapted_pair[1], base_pair[0] - base_pair[1], video_mask)
            self._field_cosines.setdefault(sigma_bin.index, []).append(cosine)
            # The two halves folded into the one number that orders arms correctly.
            #
            # Length and angle can each be flattered by an adapter that ruins the other,
            # and reading either alone inverts the ranking. Measured on real runs: the
            # arm carrying the LONGEST field of a dozen -- 0.74 of the base where the
            # others sat near 0.55 -- was the FURTHEST from the base's field, because it
            # had bought that length by turning 45 degrees. By the ratio it led the
            # table; by this number it came last.
            #
            # ||F_arm - F_base|| / ||F_base|| = sqrt(1 + r^2 - 2 r cos), with r the ratio
            # already reported. Zero means the field was left exactly where it was.
            # Per item rather than from the pooled ratio and cosine, since the average of
            # the distances is not the distance between the averages.
            self._field_distances.setdefault(sigma_bin.index, []).append(
                math.sqrt(max(0.0, 1.0 + ratio * ratio - 2.0 * ratio * cosine))
            )
            self._null_field_ratios.setdefault(sigma_bin.index, []).append(
                self._masked_rms(adapted_pair[0] - base_pair[1], video_mask) / base_gap
            )

    def _validate_repair_args(self, args):
        self._repair_schedule = None
        reference = getattr(args, "h3_repair_reference", None)
        options = (
            "h3_repair_scale",
            "h3_repair_sigma_weight",
            "h3_repair_target_multiplier",
        )
        if reference is None:
            if (
                any(getattr(args, name, None) is not None for name in options)
                or getattr(args, "h3_repair_reference_weight", 0)
                or getattr(args, "h3_repair_null_anchor_weight", 0)
                or getattr(args, "h3_repair_preservation_probability", 0)
                or getattr(args, "h3_repair_caption_anchors", 4) != 4
                or getattr(args, "h3_repair_caption_probability", 1.0) != 1.0
            ):
                raise ValueError("repair options require --h3_repair_reference")
            return
        if reference not in ("empty", "caption"):
            raise ValueError("--h3_repair_reference must be empty or caption")
        if getattr(args, "h3_repair_scale", None) is None:
            raise ValueError("--h3_repair_reference requires --h3_repair_scale")
        self._repair_schedule = parse_scale_schedule(args.h3_repair_scale)
        raw_reference_weight = getattr(args, "h3_repair_reference_weight", 0.0) or 0.0
        if isinstance(raw_reference_weight, bool):
            raise ValueError("--h3_repair_reference_weight must be a real number")
        reference_weight = float(raw_reference_weight)
        if not math.isfinite(reference_weight) or reference_weight < 0:
            raise ValueError("--h3_repair_reference_weight must be finite and non-negative")
        if reference == "empty" and reference_weight > 0:
            raise ValueError("--h3_repair_reference_weight must be 0 for the empty reference")
        raw_null_anchor_weight = getattr(args, "h3_repair_null_anchor_weight", 0.0) or 0.0
        if isinstance(raw_null_anchor_weight, bool):
            raise ValueError("--h3_repair_null_anchor_weight must be a real number")
        null_anchor_weight = float(raw_null_anchor_weight)
        if not math.isfinite(null_anchor_weight) or null_anchor_weight < 0:
            raise ValueError("--h3_repair_null_anchor_weight must be finite and non-negative")
        raw_preservation_probability = getattr(args, "h3_repair_preservation_probability", 0.0)
        if isinstance(raw_preservation_probability, bool):
            raise ValueError("--h3_repair_preservation_probability must be a real number")
        preservation_probability = float(raw_preservation_probability)
        if not math.isfinite(preservation_probability) or not 0 <= preservation_probability < 1:
            raise ValueError("--h3_repair_preservation_probability must be finite and lie in [0, 1)")
        raw_caption_anchors = getattr(args, "h3_repair_caption_anchors", 4)
        raw_caption_probability = getattr(args, "h3_repair_caption_probability", 1.0)
        if type(raw_caption_anchors) is not int:
            raise ValueError("--h3_repair_caption_anchors must be an integer")
        if isinstance(raw_caption_probability, bool):
            raise ValueError("--h3_repair_caption_probability must be a real number")
        caption_anchors = raw_caption_anchors
        caption_probability = float(raw_caption_probability)
        if reference == "caption":
            if caption_anchors < 1:
                raise ValueError("--h3_repair_caption_anchors must be at least 1")
            if not math.isfinite(caption_probability) or not 0 < caption_probability <= 1:
                raise ValueError("--h3_repair_caption_probability must be finite and lie in (0, 1]")
        elif caption_anchors != 4 or caption_probability != 1.0:
            raise ValueError("caption repair options require --h3_repair_reference caption")
        if (
            reference_weight > 0
            and bool(args.blocks_to_swap or 0)
            and not getattr(args, "block_swap_h2d_only", False)
            and getattr(args, "fused_backward_pass", False)
        ):
            raise ValueError(
                "--h3_repair_reference_weight with classic block swap stages its backward before the primary branch "
                "and cannot use --fused_backward_pass"
            )
        for name, lengths in (("h3_repair_sigma_weight", (2, 3)), ("h3_repair_target_multiplier", (3,))):
            values = getattr(args, name, None)
            if isinstance(values, str):
                try:
                    values = tuple(float(value.strip()) for value in values.split(","))
                except ValueError as error:
                    raise ValueError(f"--{name} requires comma-separated finite positive numbers") from error
            if values is not None:
                if not isinstance(values, (tuple, list)) or len(values) not in lengths:
                    raise ValueError(f"--{name} requires {lengths} finite positive values")
                if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in values):
                    raise ValueError(f"--{name} requires finite positive values")
                setattr(args, name, tuple(values))
        # Reconstruction replaces the data objective. Other target-changing or
        # auxiliary objectives require their own explicitly validated recipe.
        conflicts = (
            "h3_guidance_distillation_scale",
            "h3_guidance_scale_range",
            "h3_teacher_matching",
            "h3_rollout_supervision",
            "h3_soar_weight",
            "h3_two_teacher_loss_weight",
            "h3_two_teacher_snapshot_step",
            "h3_base_preservation_loss_weight",
            "h3_guidance_null_anchor_weight",
            "h3_dop_loss_weight",
            "h3_frame_sigma_jitter",
            "h3_qwen_control_dropout_rate",
            "h3_adapter_prompt_only",
            "h3_overlay_weights",
            "crepa",
            "network_dropout",
            "network_rank_dropout",
            "network_module_dropout",
        )
        for name in conflicts:
            if getattr(args, name, None):
                raise ValueError(f"--h3_repair_reference cannot be combined with --{name}")
        if getattr(args, "network_args", None) and any(
            str(value).startswith(("dropout=", "rank_dropout=", "module_dropout="))
            and str(value).split("=", 1)[1] not in ("0", "0.0")
            for value in args.network_args
        ):
            raise ValueError("--h3_repair_reference requires network dropout disabled")
        if callable(getattr(self, "_validate_full_finetune_args", None)):
            raise ValueError("--h3_repair_reference is supported only for LoRA training")
        multipliers = getattr(args, "h3_repair_target_multiplier", None)
        if multipliers is not None and max_reference_fraction(self._repair_schedule, multipliers) > 1 + 1e-7:
            raise ValueError("--h3_repair_target_multiplier extrapolates past the reference branch")

    def _validate_reamplify_args(self, args) -> None:
        schedule = parse_reamplify_schedule(getattr(args, "h3_reamplify_scale", None))
        self._reamplify_schedule = schedule
        self._reamplify_resolved_schedule = schedule if isinstance(schedule, tuple) else None
        after = getattr(args, "h3_reamplify_after", 0)
        probability = getattr(args, "h3_reamplify_probability", 1.0)
        if type(after) is not int:
            raise ValueError("--h3_reamplify_after must be an integer")
        if isinstance(probability, bool):
            raise ValueError("--h3_reamplify_probability must be a real number")
        probability = float(probability)
        if schedule is None:
            if after != 0 or probability != 1.0:
                raise ValueError("reamplification scheduling options require --h3_reamplify_scale")
            return
        if getattr(args, "h3_overlay_weights", None):
            self._reamplify_overlay_identity_bound = self._reamplify_overlay_identity(args)
        if after < 0:
            raise ValueError("--h3_reamplify_after must be non-negative")
        runtime_base = bool(getattr(args, "h3_base_weights_runtime_attach", False) and getattr(args, "base_weights", None))
        if after == 0 and not getattr(args, "h3_overlay_weights", None) and not runtime_base:
            raise ValueError(
                "--h3_reamplify_after 0 requires --h3_overlay_weights or runtime-attached --base_weights as the collapsed adapter"
            )
        if getattr(args, "resume_as_new_shard", False):
            raise ValueError("--h3_reamplify_scale cannot use --resume_as_new_shard because its boundary uses the continued step")
        if not math.isfinite(probability) or not 0 < probability <= 1:
            raise ValueError("--h3_reamplify_probability must be finite and lie in (0, 1]")
        if getattr(args, "network_module", None) not in ("networks.lora_minimax_h3", "musubi_tuner.networks.lora_minimax_h3"):
            raise ValueError("--h3_reamplify_scale requires the stock musubi_tuner.networks.lora_minimax_h3 adapter")
        if any(
            str(value).lower().startswith("sds=") and str(value).split("=", 1)[1].lower() in ("true", "1")
            for value in (getattr(args, "network_args", None) or ())
        ):
            raise ValueError("--h3_reamplify_scale does not support SDS-LoRA")
        if schedule == REAMPLIFY_AUTO:
            if after == 0:
                raise ValueError("--h3_reamplify_scale auto requires a positive snapshot boundary")
            if not getattr(args, "h3_validation_field_probe", False):
                raise ValueError("--h3_reamplify_scale auto requires --h3_validation_field_probe")
            if int(getattr(args, "validation_min_timestep", 0)) != 0 or int(getattr(args, "validation_max_timestep", 1000)) != 1000:
                raise ValueError("--h3_reamplify_scale auto requires the full validation timestep range 0..1000")
            if getattr(args, "h3_validate_ema", False):
                raise ValueError("--h3_reamplify_scale auto measures the live adapter and cannot use --h3_validate_ema")
            if getattr(args, "h3_validate_without_overlay", False):
                raise ValueError("--h3_reamplify_scale auto with an overlay requires validation with that overlay active")
        conflicts = {
            "--h3_projection_scale": getattr(args, "h3_projection_scale", None) is not None,
            "--h3_repair_reference": getattr(args, "h3_repair_reference", None) is not None,
            "--h3_guidance_distillation_scale": getattr(args, "h3_guidance_distillation_scale", None) is not None,
            "--h3_guidance_scale_range": bool(getattr(args, "h3_guidance_scale_range", None)),
            "--h3_rollout_supervision": bool(getattr(args, "h3_rollout_supervision", False)),
            "--h3_teacher_matching": bool(getattr(args, "h3_teacher_matching", False)),
            "--h3_two_teacher_loss_weight": float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0) > 0,
            "--h3_sparse_teacher_only": bool(getattr(args, "h3_sparse_teacher_only", False)),
            "--h3_caption_dropout_rate": float(getattr(args, "h3_caption_dropout_rate", 0.0) or 0.0) > 0,
            "--base_weights": bool(getattr(args, "base_weights", None))
            and not getattr(args, "h3_base_weights_runtime_attach", False),
        }
        active = [name for name, configured in conflicts.items() if configured]
        if active:
            raise ValueError("--h3_reamplify_scale cannot be combined with " + ", ".join(active))
        if callable(getattr(self, "_validate_full_finetune_args", None)):
            raise ValueError("--h3_reamplify_scale is supported only for stock LoRA training")

    @staticmethod
    def _resolve_h3_nan_guard_enabled(args: argparse.Namespace) -> bool:
        explicit = getattr(args, "h3_nan_guard", None)
        if explicit is not None:
            return bool(explicit)
        return bool(getattr(args, "fused_backward_pass", False) or getattr(args, "h3_log_step_telemetry", False))

    def handle_model_specific_args(self, args: argparse.Namespace):
        self._h3_nan_guard_enabled = self._resolve_h3_nan_guard_enabled(args)
        self._validate_fused_precision(args)
        if getattr(args, "h3_quartet2_backward", "nvfp4") != "nvfp4":
            raise ValueError("--h3_quartet2_backward supports nvfp4 only")
        if getattr(args, "h3_quartet2_bf16_tail", 0) != 0 and not getattr(args, "h3_quartet2_ffn", False):
            raise ValueError("--h3_quartet2_bf16_tail requires --h3_quartet2_ffn")
        if getattr(args, "h3_quartet2_ffn", False) and not callable(getattr(self, "_validate_full_finetune_args", None)):
            raise ValueError("--h3_quartet2_ffn supports BF16 full fine-tuning only, not LoRA")
        if getattr(args, "resume_as_new_shard", False) and not args.resume:
            raise ValueError("--resume_as_new_shard requires --resume")
        self._validate_repair_args(args)
        self._validate_reamplify_args(args)
        self.dit_dtype = (
            torch.float16 if args.mixed_precision == "fp16" else torch.bfloat16 if args.mixed_precision == "bf16" else torch.float32
        )
        args.dit_dtype = model_utils.dtype_to_str(self.dit_dtype)
        if getattr(args, "h3_validation_bare_dataset_config", None) and not getattr(args, "h3_validation_field_probe", False):
            raise ValueError("--h3_validation_bare_dataset_config is the trigger probe; it needs --h3_validation_field_probe")
        if getattr(args, "h3_validation_field_probe", False) and not getattr(args, "validation_dataset_config", None):
            # The probe reports a ratio measured on held-out items. Run on the training
            # set it would report how well the adapter reproduces the field where it
            # was fitted, which is the one place the number cannot be trusted.
            raise ValueError("--h3_validation_field_probe requires --validation_dataset_config")
        profile_steps = int(getattr(args, "h3_profile_steps", 0) or 0)
        if profile_steps < 0:
            raise ValueError("--h3_profile_steps must be non-negative")
        if profile_steps > 0 and getattr(args, "max_train_epochs", None) is None:
            self._check_h3_profile_window(profile_steps, args.max_train_steps)
        if args.h3_swiglu_chunk_rows < 0:
            raise ValueError("--h3_swiglu_chunk_rows must be non-negative")
        if args.h3_swiglu_chunk_rows and args.compile:
            raise ValueError("--h3_swiglu_chunk_rows is not supported with --compile")
        if getattr(args, "fused_backward_pass", False):
            if args.optimizer_type.lower() != "adafactor":
                raise ValueError("--fused_backward_pass currently requires --optimizer_type Adafactor")
            if args.max_grad_norm != 0.0:
                raise ValueError(
                    "--fused_backward_pass requires --max_grad_norm 0 so each gradient can be stepped and freed immediately"
                )
            if args.network_module:
                logger.warning("--fused_backward_pass may be slower for LoRA training because per-parameter hooks add overhead")
        if getattr(args, "adafactor_triton", False):
            if not getattr(args, "fused_backward_pass", False):
                raise ValueError("--adafactor_triton requires --fused_backward_pass")
            optimizer_args = {}
            for item in args.optimizer_args or []:
                key, separator, value = item.partition("=")
                if not separator:
                    raise ValueError(f"invalid --optimizer_args entry {item!r}; expected key=value")
                optimizer_args[key] = value.lower()
            if optimizer_args.get("scale_parameter") != "false" or optimizer_args.get("relative_step") != "false":
                raise ValueError(
                    "--adafactor_triton requires manual-LR Adafactor arguments: "
                    "--optimizer_args scale_parameter=False relative_step=False warmup_init=False"
                )
        if args.h3_lora_token_refiner:
            if not args.network_module.endswith(("lora_minimax_h3", ".lokr", ".loha")):
                raise ValueError(
                    "--h3_lora_token_refiner requires --network_module networks.lora_minimax_h3, networks.loha or networks.lokr"
                )
            network_args = list(args.network_args or [])
            if any(value.startswith("h3_lora_token_refiner=") for value in network_args):
                raise ValueError(
                    "set H3 token-refiner targeting with --h3_lora_token_refiner, not a duplicate --network_args value"
                )
            network_args.append("h3_lora_token_refiner=true")
            args.network_args = network_args
        selected_targets = _parse_h3_lora_targets(args.h3_lora_targets)
        if args.h3_lora_token_refiner and selected_targets and "token_refiner" not in selected_targets:
            selected_targets["token_refiner"] = None
        if selected_targets:
            if not args.network_module.endswith(("lora_minimax_h3", ".lokr", ".loha")):
                raise ValueError(
                    "--h3_lora_targets requires --network_module networks.lora_minimax_h3, networks.loha or networks.lokr"
                )
            network_args = list(args.network_args or [])
            if any(
                value.startswith(
                    (
                        "include_patterns=",
                        "exclude_patterns=",
                        "h3_target_modules=",
                        "h3_target_blocks=",
                        "h3_attention_blocks=",
                        "h3_mlp_blocks=",
                    )
                )
                for value in network_args
            ):
                raise ValueError(
                    "--h3_lora_targets cannot be combined with include_patterns/exclude_patterns or duplicate H3 target arguments"
                )
            network_args.append("h3_target_modules=" + ",".join(selected_targets))
            attention_blocks = selected_targets.get("attention")
            mlp_blocks = selected_targets.get("mlp")
            if attention_blocks is not None:
                network_args.append("h3_attention_blocks=" + ",".join(str(index) for index in attention_blocks))
            if mlp_blocks is not None:
                network_args.append("h3_mlp_blocks=" + ",".join(str(index) for index in mlp_blocks))
            args.network_args = network_args
        self._i2v_training = False
        self._control_training = False
        self.default_guidance_scale = 1.0
        self.default_discrete_flow_shift = 1.0
        self.vae_frame_stride = 17
        self._crepa_config = parse_crepa_config(args.crepa)
        raw_iso_weight = getattr(args, "h3_attn_vid_iso_weight", 0.0) or 0.0
        if isinstance(raw_iso_weight, bool):
            raise ValueError("--h3_attn_vid_iso_weight must be a real number")
        iso_weight = float(raw_iso_weight)
        if not math.isfinite(iso_weight) or iso_weight < 0.0:
            raise ValueError("--h3_attn_vid_iso_weight must be finite and non-negative")
        if iso_weight > 0.0:
            qw, kw, vw, ow = parse_attn_vid_iso_weights(getattr(args, "h3_attn_vid_iso_qkv_out_weights", "0.1,1.0,1.0,0.5"))
            iso_max_tokens = int(getattr(args, "h3_attn_vid_iso_max_tokens", 256))
            if iso_max_tokens < 1:
                raise ValueError("--h3_attn_vid_iso_max_tokens must be at least 1")
            iso_out_mode = str(getattr(args, "h3_attn_vid_iso_out_mode", "empty"))
            if iso_out_mode not in ("empty", "all"):
                raise ValueError("--h3_attn_vid_iso_out_mode must be 'empty' or 'all'")
            iso_loss_mode = str(getattr(args, "h3_attn_vid_iso_loss_mode", "mse"))
            if iso_loss_mode not in ("mse", "rms"):
                raise ValueError("--h3_attn_vid_iso_loss_mode must be 'mse' or 'rms'")
            raw_empty_text_w = getattr(args, "h3_attn_vid_iso_empty_text_weight", 0.0) or 0.0
            if isinstance(raw_empty_text_w, bool):
                raise ValueError("--h3_attn_vid_iso_empty_text_weight must be a real number")
            iso_empty_text_weight = float(raw_empty_text_w)
            if not math.isfinite(iso_empty_text_weight) or iso_empty_text_weight < 0.0:
                raise ValueError("--h3_attn_vid_iso_empty_text_weight must be finite and non-negative")
            self._attn_vid_iso = H3AttnVidIsoCollector(
                H3AttnVidIsoConfig(
                    weight=iso_weight,
                    q_weight=qw,
                    k_weight=kw,
                    v_weight=vw,
                    out_weight=ow,
                    blocks_spec=str(getattr(args, "h3_attn_vid_iso_blocks", "0:10")),
                    max_tokens=iso_max_tokens,
                    out_mode=iso_out_mode,
                    loss_mode=iso_loss_mode,
                    empty_text_weight=iso_empty_text_weight,
                )
            )
        else:
            self._attn_vid_iso = None
        args.h3_load_dino_features = self._crepa_config is not None and self._crepa_config.mode == "dino"
        args.h3_dino_model = self._crepa_config.dino_model if args.h3_load_dino_features else None
        if args.validation_dataset_config:
            validation_config = config_utils.load_user_config(args.validation_dataset_config)
            general_batch_size = int(validation_config.get("general", {}).get("batch_size", 1))
            validation_batch_sizes = [
                int(dataset.get("batch_size", general_batch_size)) for dataset in validation_config.get("datasets", [])
            ] or [general_batch_size]
            if any(batch_size != 1 for batch_size in validation_batch_sizes):
                raise ValueError("MiniMax H3 validation requires batch_size = 1 in --validation_dataset_config")

        # H3 owns its own flow shifts because video and audio ride different
        # schedules (12 and 3) off one shared unshifted coordinate. The common
        # sampler must therefore hand us that coordinate *unshifted*: applying
        # --discrete_flow_shift as well would shift video twice and leave audio
        # on a schedule the model was never trained for.
        if not math.isclose(args.discrete_flow_shift, 1.0):
            raise ValueError(
                "MiniMax H3 requires --discrete_flow_shift 1.0; set the per-modality shifts with "
                "--h3_shift_video / --h3_shift_audio instead (defaults 12.0 / 3.0)"
            )
        if args.timestep_sampling not in _H3_BASE_TIMESTEP_SAMPLING:
            raise ValueError(
                f"MiniMax H3 --timestep_sampling {args.timestep_sampling!r} applies a model-specific or "
                "resolution-dependent shift before H3's own video/audio shifts. Use uniform (recommended), "
                "sigmoid, shift, logsnr, or sigma."
            )
        image_timestep_sampling = getattr(args, "h3_image_timestep_sampling", "auto")
        if image_timestep_sampling not in _H3_IMAGE_TIMESTEP_SAMPLING:
            raise ValueError(f"MiniMax H3 --h3_image_timestep_sampling {image_timestep_sampling!r} is unsupported")
        if args.num_timestep_buckets is not None and args.timestep_sampling == "sigma":
            raise ValueError(
                "MiniMax H3 --num_timestep_buckets is not consumed by --timestep_sampling sigma; "
                "use the recommended --timestep_sampling uniform or disable bucketing"
            )
        if args.num_timestep_buckets is not None and _effective_image_timestep_sampling(args) == "sigma":
            raise ValueError(
                "MiniMax H3 --num_timestep_buckets is not consumed by the image sigma sampler; "
                "select another --h3_image_timestep_sampling mode or disable bucketing"
            )
        focus_probability = float(args.h3_timestep_focus_probability)
        if not 0.0 <= focus_probability <= 1.0:
            raise ValueError("--h3_timestep_focus_probability must lie in [0, 1]")
        if focus_probability > 0.0:
            if args.timestep_sampling != "uniform":
                raise ValueError("--h3_timestep_focus_probability requires --timestep_sampling uniform")
            if not 0.0 <= args.h3_timestep_focus_min < args.h3_timestep_focus_max <= 1.0:
                raise ValueError("H3 timestep focus bounds must satisfy 0 <= min < max <= 1")
            if args.min_timestep is not None or args.max_timestep is not None:
                raise ValueError("H3 timestep focus cannot be combined with --min_timestep or --max_timestep")
        for name in ("h3_shift_video", "h3_shift_audio"):
            value = float(getattr(args, name))
            if not 0.01 <= value <= 100.0:
                raise ValueError(f"--{name} must be in [0.01, 100.0], got {value}")
        if args.h3_image_flow_shift is not None and (not math.isfinite(args.h3_image_flow_shift) or args.h3_image_flow_shift <= 0):
            raise ValueError("MiniMax H3 --h3_image_flow_shift must be finite and positive when specified")
        self._validate_soar_args(args)
        modality_loss_weights = {
            "h3_video_loss_weight": float(args.h3_video_loss_weight),
            "h3_audio_loss_weight": float(args.h3_audio_loss_weight),
        }
        for name, value in modality_loss_weights.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"--{name} must be finite and non-negative")
        if not any(value > 0 for value in modality_loss_weights.values()):
            raise ValueError("at least one of --h3_video_loss_weight or --h3_audio_loss_weight must be positive")
        if args.h3_observed_modality == "video" and modality_loss_weights["h3_audio_loss_weight"] == 0:
            raise ValueError("--h3_observed_modality video trains audio and therefore requires --h3_audio_loss_weight > 0")
        if args.h3_observed_modality == "audio" and modality_loss_weights["h3_video_loss_weight"] == 0:
            raise ValueError("--h3_observed_modality audio trains video and therefore requires --h3_video_loss_weight > 0")
        sparse_teacher_weight = float(getattr(args, "h3_sparse_teacher_loss_weight", 0.0) or 0.0)
        if not math.isfinite(sparse_teacher_weight) or sparse_teacher_weight < 0:
            raise ValueError("--h3_sparse_teacher_loss_weight must be finite and non-negative")
        if sparse_teacher_weight > 0 and getattr(args, "h3_sparse_router", None) is None:
            raise ValueError("--h3_sparse_teacher_loss_weight requires --h3_sparse_router")
        if getattr(args, "h3_sparse_teacher_only", False) and sparse_teacher_weight <= 0:
            raise ValueError("--h3_sparse_teacher_only requires --h3_sparse_teacher_loss_weight")
        if getattr(args, "h3_sparse_teacher_budget_offset", 0) < 0:
            raise ValueError("--h3_sparse_teacher_budget_offset must be non-negative")
        if getattr(args, "h3_sparse_teacher_eval_only", False) and not getattr(args, "h3_sparse_teacher_only", False):
            raise ValueError("--h3_sparse_teacher_eval_only requires --h3_sparse_teacher_only")
        if getattr(args, "h3_sparse_teacher_eval_only", False):
            incompatible = {
                "guidance distillation": args.h3_guidance_distillation_scale is not None
                or bool(getattr(args, "h3_guidance_scale_range", None)),
                "base preservation": float(args.h3_base_preservation_loss_weight) > 0,
                "audio preservation": float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0) > 0,
                "field preservation": float(getattr(args, "h3_field_preservation_weight", 0.0) or 0.0) > 0,
                "CFG consistency": float(getattr(args, "h3_cfg_consistency_weight", 0.0) or 0.0) > 0,
                "DOP": float(args.h3_dop_loss_weight) > 0,
                "two-teacher training": float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0) > 0,
                "null anchoring": float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0) > 0,
                "rollout supervision": bool(getattr(args, "h3_rollout_supervision", False)),
                "teacher matching": bool(getattr(args, "h3_teacher_matching", False)),
                "repair": getattr(args, "h3_repair_reference", None) is not None,
                "SOAR": float(getattr(args, "h3_soar_weight", 0.0) or 0.0) > 0,
                "CREPA": args.crepa is not None,
            }
            active = [name for name, configured in incompatible.items() if configured]
            if active:
                raise ValueError("--h3_sparse_teacher_eval_only cannot be combined with " + ", ".join(active))
        self._sparse_teacher_budgets = _parse_h3_sparse_teacher_budgets(getattr(args, "h3_sparse_teacher_budgets", ""))
        if self._sparse_teacher_budgets and sparse_teacher_weight <= 0:
            raise ValueError("--h3_sparse_teacher_budgets requires --h3_sparse_teacher_loss_weight")
        self._guidance_scale_range = _parse_guidance_scale_range(getattr(args, "h3_guidance_scale_range", None))
        if self._guidance_scale_range is not None:
            if args.h3_guidance_distillation_scale is not None:
                raise ValueError(
                    "--h3_guidance_scale_range replaces the single --h3_guidance_distillation_scale; set one, not both"
                )
            # Every gate downstream asks whether a distillation scale is
            # configured. The range answers yes, and its midpoint is the point
            # value the drawn family is centred on, so the two-pass machinery,
            # its cache requirements and its metadata all read a meaningful
            # number without a second flag threaded through them.
            args.h3_guidance_distillation_scale = 0.5 * sum(self._guidance_scale_range)
            logger.info(
                "MiniMax H3 guidance scale drawn per sample in [%s, %s]",
                self._guidance_scale_range[0],
                self._guidance_scale_range[1],
            )
        if args.h3_guidance_distillation_scale is not None and args.h3_guidance_distillation_scale <= 1.0:
            raise ValueError("--h3_guidance_distillation_scale must be greater than 1, or omitted for one-pass training")
        if getattr(args, "h3_teacher_matching", False):
            if args.h3_training_mode != "fl2va":
                raise ValueError("--h3_teacher_matching requires --h3_training_mode fl2va for a text-only T2VA student")
            if getattr(args, "one_frame", False) and args.h3_teacher_conditions != "subject_ref":
                raise ValueError("--one_frame teacher matching supports --h3_teacher_conditions subject_ref only")
            if args.h3_guidance_distillation_scale is not None:
                raise ValueError("--h3_teacher_matching cannot combine with guidance distillation")
            if (
                getattr(args, "h3_rollout_supervision", False)
                or float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0) > 0
                or float(getattr(args, "h3_dop_loss_weight", 0.0) or 0.0) > 0
                or float(getattr(args, "h3_base_preservation_loss_weight", 0.0) or 0.0) > 0
                or float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0) > 0
                or float(getattr(args, "h3_caption_dropout_rate", 0.0) or 0.0) > 0
            ):
                raise ValueError(
                    "--h3_teacher_matching is exclusive with rollout, two-teacher, DOP, base-preservation, null-anchor and caption dropout objectives"
                )
            if args.h3_teacher_conditions not in _TEACHER_CONDITION_IDS:
                raise ValueError("unsupported H3 teacher conditions")
            if not 0 <= args.h3_teacher_condition_sigma_min <= args.h3_teacher_condition_sigma_max <= 1:
                raise ValueError("H3 teacher condition sigma gates must satisfy 0 <= min <= max <= 1")
            teacher_weights = (
                args.h3_teacher_loss_mag_weight,
                args.h3_teacher_loss_dc_weight,
                args.h3_teacher_preservation_weight,
            )
            if any(not math.isfinite(value) or value < 0 for value in teacher_weights):
                raise ValueError("H3 teacher loss weights must be finite and non-negative")
        overlay_weights = getattr(args, "h3_overlay_weights", None)
        overlay_multiplier = float(getattr(args, "h3_overlay_weights_multiplier", 1.0))
        self._overlay_training_only = bool(getattr(args, "h3_overlay_training_only", False))
        if not math.isfinite(overlay_multiplier):
            raise ValueError("--h3_overlay_weights_multiplier must be finite")
        if overlay_multiplier != 1.0 and not overlay_weights:
            raise ValueError("--h3_overlay_weights_multiplier requires --h3_overlay_weights")
        if self._overlay_training_only and not overlay_weights:
            raise ValueError("--h3_overlay_training_only requires --h3_overlay_weights")
        self._validate_without_overlay = bool(getattr(args, "h3_validate_without_overlay", False))
        if self._validate_without_overlay and not self._overlay_training_only:
            raise ValueError("--h3_validate_without_overlay requires --h3_overlay_training_only")
        if (
            self._validate_without_overlay
            and getattr(args, "base_weights", None)
            and not getattr(args, "h3_base_weights_runtime_attach", False)
        ):
            raise ValueError(
                "--h3_validate_without_overlay validates against the stock checkpoint, but --base_weights is merged into "
                "it and cannot be disabled; drop --base_weights or the flag"
            )
        if (
            self._overlay_training_only
            and not self._validate_without_overlay
            and (getattr(args, "h3_validation_field_probe", False) or int(getattr(args, "h3_validation_rollout_probe", 0) or 0) > 0)
            and getattr(args, "h3_reamplify_scale", None) != REAMPLIFY_AUTO
        ):
            raise ValueError(
                "--h3_overlay_training_only cannot be combined with --h3_validation_field_probe or "
                "--h3_validation_rollout_probe: those diagnostics label their disabled-adapter reference as the "
                "stock checkpoint, but the live overlay remains part of that reference. Add "
                "--h3_validate_without_overlay to validate with the overlay disabled"
            )
        if overlay_weights and not Path(overlay_weights).is_file():
            raise FileNotFoundError(f"--h3_overlay_weights file not found: {overlay_weights}")
        runtime_base = bool(getattr(args, "h3_base_weights_runtime_attach", False))
        base_paths = list(getattr(args, "base_weights", None) or [])
        if runtime_base and not base_paths:
            raise ValueError("--h3_base_weights_runtime_attach requires at least one --base_weights adapter")
        if runtime_base:
            for path in base_paths:
                if not Path(path).expanduser().is_file():
                    raise FileNotFoundError(f"runtime --base_weights file not found: {path}")
        if args.h3_guidance_loss_form == "contrastive" and args.h3_guidance_distillation_scale is None:
            raise ValueError("--h3_guidance_loss_form contrastive requires --h3_guidance_distillation_scale")
        self._validate_rollout_args(args)
        if args.h3_guidance_null_source != "live" and args.h3_guidance_distillation_scale is None:
            raise ValueError("--h3_guidance_null_source requires --h3_guidance_distillation_scale")
        if args.h3_fuse_frozen_teachers and (
            args.h3_guidance_distillation_scale is None
            or args.h3_guidance_null_source != "frozen"
            or args.h3_base_preservation_loss_weight <= 0
        ):
            raise ValueError(
                "--h3_fuse_frozen_teachers requires guidance distillation, "
                "--h3_guidance_null_source frozen, and --h3_base_preservation_loss_weight > 0"
            )
        if args.h3_guidance_cfg_zero and args.h3_guidance_distillation_scale is None:
            raise ValueError("--h3_guidance_cfg_zero requires --h3_guidance_distillation_scale")
        if not math.isfinite(args.h3_guidance_distillation_probability) or not 0 < args.h3_guidance_distillation_probability <= 1:
            raise ValueError("--h3_guidance_distillation_probability must be finite and lie in (0, 1]")
        if args.h3_guidance_distillation_probability < 1.0 and args.h3_guidance_distillation_scale is None:
            raise ValueError("--h3_guidance_distillation_probability requires --h3_guidance_distillation_scale")
        if not math.isfinite(args.h3_base_preservation_loss_weight) or args.h3_base_preservation_loss_weight < 0:
            raise ValueError("--h3_base_preservation_loss_weight must be finite and non-negative")
        audio_preservation_weight = float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0)
        if not math.isfinite(audio_preservation_weight) or audio_preservation_weight < 0:
            raise ValueError("--h3_audio_preservation_loss_weight must be finite and non-negative")
        audio_preservation_probability = float(getattr(args, "h3_audio_preservation_probability", 1.0) or 0.0)
        if not math.isfinite(audio_preservation_probability) or not 0 < audio_preservation_probability <= 1:
            raise ValueError("--h3_audio_preservation_probability must be finite and lie in (0, 1]")
        if not is_valid_frame_count(getattr(args, "h3_audio_preservation_frames", 56)):
            raise ValueError("--h3_audio_preservation_frames must be a valid H3 frame count (at least 5 and frame_count % 17 == 5)")
        if audio_preservation_weight > 0 and getattr(args, "h3_reusable_activation_offload", False):
            raise ValueError("--h3_audio_preservation_loss_weight cannot be combined with --h3_reusable_activation_offload")
        if audio_preservation_weight > 0 and getattr(args, "h3_sparse_teacher_eval_only", False):
            raise ValueError("--h3_audio_preservation_loss_weight cannot be combined with --h3_sparse_teacher_eval_only")
        if (
            audio_preservation_weight > 0
            and bool(getattr(args, "blocks_to_swap", 0))
            and not getattr(args, "block_swap_h2d_only", False)
            and (getattr(args, "h3_fuse_frozen_teachers", False) or getattr(args, "h3_rollout_supervision", False))
        ):
            raise ValueError(
                "--h3_audio_preservation_loss_weight with --h3_fuse_frozen_teachers or --h3_rollout_supervision "
                "under --blocks_to_swap requires --block_swap_h2d_only"
            )
        field_weight = float(getattr(args, "h3_field_preservation_weight", 0.0) or 0.0)
        field_steps = int(getattr(args, "h3_field_preservation_steps", 0) or 0)
        if not math.isfinite(field_weight) or field_weight < 0:
            raise ValueError("--h3_field_preservation_weight must be finite and non-negative")
        if field_steps < 0:
            raise ValueError("--h3_field_preservation_steps must be non-negative")
        if field_steps and field_weight <= 0:
            raise ValueError("--h3_field_preservation_steps requires --h3_field_preservation_weight above 0")
        if field_weight > 0 and getattr(args, "h3_adapter_prompt_only", False):
            raise ValueError(
                "--h3_field_preservation_weight requires both adapted prompt and empty branches; "
                "it cannot be combined with --h3_adapter_prompt_only"
            )
        if (
            field_weight > 0
            and bool(args.blocks_to_swap or 0)
            and not getattr(args, "block_swap_h2d_only", False)
            and getattr(args, "fused_backward_pass", False)
        ):
            raise ValueError(
                "--h3_field_preservation_weight with classic block swap stages the empty-branch backward before the "
                "prompted branch, so it cannot use --fused_backward_pass, whose hooks would step parameters between them"
            )
        cfg_weight = float(getattr(args, "h3_cfg_consistency_weight", 0.0) or 0.0)
        cfg_fm_weight = float(getattr(args, "h3_cfg_consistency_fm_weight", 1.0))
        cfg_prob = float(getattr(args, "h3_cfg_consistency_probability", 1.0))
        cfg_target = str(getattr(args, "h3_cfg_consistency_target", "base_prompt") or "base_prompt")
        cfg_normalize = str(getattr(args, "h3_cfg_consistency_normalize", "inv_s") or "inv_s")
        cfg_empty_fm_weight = float(getattr(args, "h3_cfg_consistency_empty_fm_weight", 0.0) or 0.0)
        refiner_lr_scale = float(getattr(args, "h3_token_refiner_lr_scale", 1.0))
        lora_lr_multipliers = str(getattr(args, "h3_lora_lr_multipliers", "") or "").strip()
        if not math.isfinite(cfg_weight) or cfg_weight < 0:
            raise ValueError("--h3_cfg_consistency_weight must be finite and non-negative")
        if not math.isfinite(cfg_fm_weight) or cfg_fm_weight < 0:
            raise ValueError("--h3_cfg_consistency_fm_weight must be finite and non-negative")
        if not math.isfinite(cfg_prob) or not (0.0 < cfg_prob <= 1.0):
            raise ValueError("--h3_cfg_consistency_probability must lie in (0, 1]")
        if cfg_target not in ("base_prompt", "velocity"):
            raise ValueError("--h3_cfg_consistency_target must be 'base_prompt' or 'velocity'")
        if cfg_normalize not in ("inv_s", "none"):
            raise ValueError("--h3_cfg_consistency_normalize must be 'inv_s' or 'none'")
        if not math.isfinite(cfg_empty_fm_weight) or cfg_empty_fm_weight < 0.0:
            raise ValueError("--h3_cfg_consistency_empty_fm_weight must be finite and non-negative")
        if cfg_empty_fm_weight > 0.0:
            if cfg_weight <= 0.0:
                raise ValueError("--h3_cfg_consistency_empty_fm_weight requires --h3_cfg_consistency_weight > 0")
            if cfg_target != "velocity":
                raise ValueError("--h3_cfg_consistency_empty_fm_weight requires --h3_cfg_consistency_target velocity")
            if bool(getattr(args, "h3_cfg_consistency_detach_empty", False)):
                raise ValueError("--h3_cfg_consistency_empty_fm_weight cannot be combined with --h3_cfg_consistency_detach_empty")
        if not math.isfinite(refiner_lr_scale) or refiner_lr_scale <= 0.0:
            raise ValueError("--h3_token_refiner_lr_scale must be finite and > 0")
        if lora_lr_multipliers:
            _parse_lora_lr_multipliers(lora_lr_multipliers)
            if refiner_lr_scale != 1.0:
                raise ValueError("--h3_lora_lr_multipliers cannot be combined with --h3_token_refiner_lr_scale != 1.0")
        if cfg_weight > 0:
            self._cfg_consistency_video_scales = _parse_cfg_consistency_scales(
                getattr(args, "h3_cfg_consistency_video_scale", "1.07,2.09,3.31,3.59"),
                "--h3_cfg_consistency_video_scale",
            )
            self._cfg_consistency_audio_scales = _parse_cfg_consistency_scales(
                getattr(args, "h3_cfg_consistency_audio_scale", "1.16,1.69,2.04,2.07"),
                "--h3_cfg_consistency_audio_scale",
            )
            if callable(getattr(self, "_validate_full_finetune_args", None)):
                raise ValueError(
                    "--h3_cfg_consistency_weight requires a trainable adapter network and does not support full fine-tuning"
                )
            if (
                cfg_target == "base_prompt"
                and getattr(args, "base_weights", None)
                and not getattr(args, "h3_base_weights_runtime_attach", False)
            ):
                raise ValueError(
                    "--h3_cfg_consistency_weight needs the unmodified checkpoint for its frozen prompt target, "
                    "but --base_weights is merged and cannot be disabled; use --h3_base_weights_runtime_attach or "
                    "--h3_overlay_weights"
                )
            if getattr(args, "h3_adapter_prompt_only", False):
                raise ValueError(
                    "--h3_cfg_consistency_weight requires both adapted prompt and empty branches; "
                    "it cannot be combined with --h3_adapter_prompt_only"
                )
            if getattr(args, "h3_reusable_activation_offload", False):
                raise ValueError("--h3_cfg_consistency_weight cannot be combined with --h3_reusable_activation_offload")
        projection_scale = getattr(args, "h3_projection_scale", None)
        if projection_scale is not None:
            if not math.isfinite(projection_scale) or projection_scale <= 0:
                raise ValueError("--h3_projection_scale must be finite and greater than 0; omit it to disable")
            alternatives = {
                "guidance distillation": args.h3_guidance_distillation_scale is not None
                or bool(getattr(args, "h3_guidance_scale_range", None)),
                "repair": getattr(args, "h3_repair_reference", None) is not None,
                "rollout supervision": bool(getattr(args, "h3_rollout_supervision", False)),
                "two-teacher training": float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0) > 0,
                "teacher matching": bool(getattr(args, "h3_teacher_matching", False)),
                "sparse-teacher-only training": bool(getattr(args, "h3_sparse_teacher_only", False)),
            }
            active = [name for name, configured in alternatives.items() if configured]
            if active:
                raise ValueError(
                    "--h3_projection_scale replaces the data objective and cannot be combined with " + ", ".join(active)
                )
            if getattr(args, "base_weights", None) and not getattr(args, "h3_base_weights_runtime_attach", False):
                raise ValueError(
                    "--h3_projection_scale needs the unmodified checkpoint for its frozen field, but --base_weights "
                    "is merged and cannot be disabled; use --h3_overlay_weights for a removable training overlay"
                )
        anchor_weight = float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0)
        if getattr(args, "h3_adapter_prompt_only", False):
            if anchor_weight > 0:
                raise ValueError(
                    "--h3_adapter_prompt_only makes the student's empty branch the frozen one by construction, so "
                    "--h3_guidance_null_anchor_weight would hold a difference that is identically zero at the cost "
                    "of two forwards a step; drop one of the two"
                )
            if args.h3_caption_dropout_rate > 0:
                raise ValueError(
                    "--h3_adapter_prompt_only switches the adapter off on empty-prompt forwards, so a caption-dropout "
                    "step would train nothing; set --h3_caption_dropout_rate 0"
                )
        for name in ("h3_term_grad_every", "h3_adapter_stats_every"):
            value = int(getattr(args, name, 0) or 0)
            if value < 0:
                raise ValueError(f"--{name} must be non-negative; 0 disables it")
        self._train_sigma_bin_loss: dict[int, list[float]] = {}
        audio_scale = getattr(args, "h3_guidance_audio_scale", None)
        if audio_scale is not None and (not math.isfinite(audio_scale) or audio_scale < 1.0):
            raise ValueError("--h3_guidance_audio_scale must be finite and at least 1")
        scale_sigma_max = float(getattr(args, "h3_guidance_scale_sigma_max", 1.0))
        if not math.isfinite(scale_sigma_max) or not 0 < scale_sigma_max <= 1:
            raise ValueError("--h3_guidance_scale_sigma_max must be finite and lie in (0, 1]")
        self._validation_multipliers = []
        raw_multipliers = str(getattr(args, "h3_validation_multipliers", "") or "").strip()
        if raw_multipliers:
            try:
                self._validation_multipliers = [float(item) for item in raw_multipliers.split(",") if item.strip()]
            except ValueError as error:
                raise ValueError("--h3_validation_multipliers must be comma-separated numbers") from error
            if any(not math.isfinite(m) or m < 0 for m in self._validation_multipliers):
                raise ValueError("--h3_validation_multipliers must be finite and non-negative")
        ema_decay = float(getattr(args, "h3_adapter_ema_decay", 0.0) or 0.0)
        if not math.isfinite(ema_decay) or not 0 <= ema_decay < 1:
            raise ValueError("--h3_adapter_ema_decay must be finite and lie in [0, 1); 0 disables it")
        if getattr(args, "h3_validate_ema", False) and ema_decay <= 0:
            raise ValueError("--h3_validate_ema requires --h3_adapter_ema_decay above 0")
        self._adapter_ema = None
        self._adapter_ema_updates = 0
        self._adapter_ema_last_step = None
        self._measured_variance_curve = None
        curve_path = getattr(args, "h3_measured_variance_weighting", None)
        weight_max = float(getattr(args, "h3_measured_variance_weight_max", 4.0))
        if not math.isfinite(weight_max) or weight_max < 1.0:
            raise ValueError("--h3_measured_variance_weight_max must be finite and at least 1")
        if curve_path:
            if not Path(curve_path).is_file():
                raise FileNotFoundError(f"--h3_measured_variance_weighting file not found: {curve_path}")
            self._measured_variance_curve = load_measured_variance_curve(curve_path, weight_max)
        if not math.isfinite(anchor_weight) or anchor_weight < 0:
            # Every gate on this feature reads "> 0", so a negative weight would
            # configure the anchor and then quietly train without it.
            raise ValueError("--h3_guidance_null_anchor_weight must be finite and non-negative; 0 disables it")
        anchor_end = getattr(args, "h3_guidance_null_anchor_weight_end", None)
        if anchor_end is not None:
            if not math.isfinite(float(anchor_end)) or float(anchor_end) < 0:
                raise ValueError("--h3_guidance_null_anchor_weight_end must be finite and non-negative")
            if anchor_weight <= 0:
                raise ValueError(
                    "--h3_guidance_null_anchor_weight_end ramps the anchor and needs --h3_guidance_null_anchor_weight above 0"
                )
        anchor_probability = _anchor_probability(args)
        if not math.isfinite(anchor_probability) or not 0 < anchor_probability <= 1:
            raise ValueError("--h3_guidance_null_anchor_probability must be finite and lie in (0, 1]")
        if anchor_probability < 1.0 and anchor_weight <= 0:
            raise ValueError("--h3_guidance_null_anchor_probability requires --h3_guidance_null_anchor_weight above 0")
        anchor_sigma_min = float(getattr(args, "h3_guidance_null_anchor_sigma_min", 0.0) or 0.0)
        if not math.isfinite(anchor_sigma_min) or not 0 <= anchor_sigma_min < 1:
            raise ValueError("--h3_guidance_null_anchor_sigma_min must be finite and lie in [0, 1)")
        if anchor_sigma_min > 0 and anchor_weight <= 0:
            raise ValueError("--h3_guidance_null_anchor_sigma_min requires --h3_guidance_null_anchor_weight above 0")
        if getattr(args, "h3_null_anchor_reuse_empty", False) and (
            args.h3_guidance_distillation_scale is None or args.h3_guidance_null_source != "frozen" or anchor_weight <= 0
        ):
            logger.warning(
                "--h3_null_anchor_reuse_empty never engages without --h3_guidance_distillation_scale, "
                "--h3_guidance_null_source frozen, and --h3_guidance_null_anchor_weight above 0"
            )
        if getattr(args, "h3_null_anchor_shared_draws", False) and anchor_weight <= 0:
            logger.warning("--h3_null_anchor_shared_draws never engages without --h3_guidance_null_anchor_weight above 0")
        if (
            anchor_weight > 0
            and bool(args.blocks_to_swap or 0)
            and not getattr(args, "block_swap_h2d_only", False)
            and getattr(args, "fused_backward_pass", False)
        ):
            raise ValueError(
                "--h3_guidance_null_anchor_weight with classic block swap stages its backward before later forwards, "
                "so it cannot use --fused_backward_pass, whose hooks would step parameters during the batch"
            )
        if not math.isfinite(args.h3_base_preservation_probability) or not 0 < args.h3_base_preservation_probability <= 1:
            raise ValueError("--h3_base_preservation_probability must be finite and lie in (0, 1]")
        if not math.isfinite(args.h3_dop_loss_weight) or args.h3_dop_loss_weight < 0:
            raise ValueError("--h3_dop_loss_weight must be finite and non-negative")
        if not math.isfinite(args.h3_dop_probability) or not 0 < args.h3_dop_probability <= 1:
            raise ValueError("--h3_dop_probability must be finite and lie in (0, 1]")
        args.h3_dop_trigger = args.h3_dop_trigger.strip()
        args.h3_dop_class_prompt = " ".join(args.h3_dop_class_prompt.split())
        two_teacher_weight = float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0)
        if not math.isfinite(two_teacher_weight) or two_teacher_weight < 0:
            raise ValueError("--h3_two_teacher_loss_weight must be finite and non-negative")
        two_teacher_sigma_min = float(getattr(args, "h3_two_teacher_sigma_min", 0.0) or 0.0)
        if not math.isfinite(two_teacher_sigma_min) or not 0.0 <= two_teacher_sigma_min < 1.0:
            raise ValueError("--h3_two_teacher_sigma_min must be finite and lie in [0, 1)")
        for name in ("h3_two_teacher_bare_weight", "h3_two_teacher_data_weight", "h3_two_teacher_multiplier"):
            value = float(getattr(args, name, 0.0) or 0.0)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"--{name} must be finite and non-negative")
        snapshot_step = int(getattr(args, "h3_two_teacher_snapshot_step", 0) or 0)
        if snapshot_step < 0:
            raise ValueError("--h3_two_teacher_snapshot_step must not be negative")
        if snapshot_step > 0:
            if getattr(args, "h3_two_teacher_weights", None):
                raise ValueError(
                    "--h3_two_teacher_snapshot_step takes the teacher from this run's own adapter, so it is rejected "
                    "with --h3_two_teacher_weights; pass one or the other"
                )
            if two_teacher_weight <= 0:
                raise ValueError("--h3_two_teacher_snapshot_step requires --h3_two_teacher_loss_weight above 0")
            if getattr(args, "scale_weight_norms", None):
                # Max-norm regularization rescales the adapter after the
                # post-optimizer hook the snapshot is taken in, so the teacher
                # would be the unclamped weights while the student and any
                # checkpoint at that step carry the clamped ones.
                raise ValueError("--h3_two_teacher_snapshot_step is rejected with --scale_weight_norms")
            total = 0 if getattr(args, "max_train_epochs", None) else int(getattr(args, "max_train_steps", 0) or 0)
            if total and snapshot_step >= total:
                raise ValueError(
                    f"--h3_two_teacher_snapshot_step {snapshot_step} leaves no routing phase: it must be below "
                    f"--max_train_steps ({total})"
                )
        if two_teacher_weight > 0:
            if not getattr(args, "h3_two_teacher_weights", None) and snapshot_step <= 0:
                raise ValueError(
                    "--h3_two_teacher_loss_weight requires a teacher: --h3_two_teacher_weights for the two-run form, "
                    "or --h3_two_teacher_snapshot_step for the one-run curriculum"
                )
            if getattr(args, "h3_adapter_prompt_only", False):
                raise ValueError("--h3_two_teacher_loss_weight is rejected with --h3_adapter_prompt_only")
            if args.h3_training_mode in {"ref2va", "ref2va_omni"}:
                raise ValueError("--h3_two_teacher_loss_weight is not supported for Ref2VA")
            if not args.h3_dop_trigger or args.h3_dop_caption_mode != "bare":
                raise ValueError(
                    "--h3_two_teacher_loss_weight needs the trigger-free presentation: cache it with --h3_dop_trigger "
                    "and --h3_dop_caption_mode bare and pass the same values here"
                )
            # Both of these assemble the optimized loss themselves -- the rollout
            # replaces the video objective, sparse guidance rescales it -- so the
            # distillation mixture would be discarded rather than composed. The
            # curriculum is the exception and the reason one run is possible: they
            # are the acquisition phase's objective and stand down at the snapshot,
            # so they never reach the same step as the routing loss.
            if snapshot_step <= 0:
                if getattr(args, "h3_rollout_supervision", False):
                    raise ValueError(
                        "--h3_two_teacher_loss_weight is rejected with --h3_rollout_supervision; with "
                        "--h3_two_teacher_snapshot_step the rollout is the acquisition phase and is allowed"
                    )
                if args.h3_guidance_distillation_scale is not None:
                    raise ValueError(
                        "--h3_two_teacher_loss_weight is rejected with --h3_guidance_distillation_scale; with "
                        "--h3_two_teacher_snapshot_step the guidance loss is the acquisition phase and is allowed"
                    )
        elif getattr(args, "h3_two_teacher_weights", None):
            raise ValueError("--h3_two_teacher_weights requires --h3_two_teacher_loss_weight above 0")
        dop_sigma_min = float(getattr(args, "h3_dop_sigma_min", 0.0) or 0.0)
        if not math.isfinite(dop_sigma_min) or not 0.0 <= dop_sigma_min < 1.0:
            raise ValueError("--h3_dop_sigma_min must be finite and lie in [0, 1)")
        if args.h3_dop_loss_weight > 0:
            if args.h3_qwen_control_dropout_rate > 0:
                raise ValueError(
                    "--h3_dop_loss_weight cannot be combined with --h3_qwen_control_dropout_rate "
                    "because DOP has no control-free text cache"
                )
            if args.h3_dop_caption_mode == "bare":
                if not args.h3_dop_trigger:
                    raise ValueError("--h3_dop_loss_weight with --h3_dop_caption_mode bare requires --h3_dop_trigger")
                if args.h3_dop_class_prompt:
                    raise ValueError("--h3_dop_caption_mode bare takes no --h3_dop_class_prompt")
            elif not args.h3_dop_trigger or not args.h3_dop_class_prompt:
                raise ValueError("--h3_dop_loss_weight requires --h3_dop_trigger and --h3_dop_class_prompt")
            if args.h3_training_mode in {"ref2va", "ref2va_omni"}:
                raise ValueError("H3 DOP is not supported for Ref2VA")
        if getattr(args, "h3_frozen_nvfp4", False):
            from musubi_tuner.minimax_h3.frozen_nvfp4 import validate_options

            validate_options(
                blocks_to_swap=args.blocks_to_swap,
                h2d_only=args.block_swap_h2d_only,
                granularity=args.block_swap_granularity,
                fp8_base=args.fp8_base,
                int8_base=args.int8_convrot_base,
                convrot_int8=args.h3_convrot_int8,
            )
        if args.h3_convrot_int8 and (args.fp8_base or args.int8_convrot_base):
            raise ValueError("--h3_convrot_int8 quantizes the BF16 checkpoint itself; drop --fp8_base/--int8_convrot_base")
        convrot_int8_active = args.h3_convrot_int8 or args.int8_convrot_base
        if getattr(args, "h3_convrot_int8_fused_bf16_dequant", False) and not (
            args.h3_convrot_int8 and args.h3_convrot_int8_fwd == "int8" and args.h3_convrot_int8_bwd == "bf16"
        ):
            raise ValueError(
                "--h3_convrot_int8_fused_bf16_dequant requires --h3_convrot_int8 with "
                "--h3_convrot_int8_fwd int8 and --h3_convrot_int8_bwd bf16"
            )
        if args.h3_convrot_int8_bwd == "int8" and not convrot_int8_active:
            raise ValueError("--h3_convrot_int8_bwd int8 requires --h3_convrot_int8 or --int8_convrot_base")
        if args.h3_convrot_int8_fwd == "bf16" and not convrot_int8_active:
            raise ValueError("--h3_convrot_int8_fwd bf16 requires --h3_convrot_int8 or --int8_convrot_base")
        if args.h3_convrot_int8_fwd == "bf16" and args.h3_convrot_int8_bwd == "int8":
            raise ValueError("--h3_convrot_int8_fwd bf16 leaves no rotated activations for --h3_convrot_int8_bwd int8")
        if args.h3_convrot_int8_lora_fused and not (
            convrot_int8_active and args.h3_convrot_int8_fwd == "int8" and args.h3_convrot_int8_bwd == "int8"
        ):
            raise ValueError(
                "--h3_convrot_int8_lora_fused requires online or pre-quantized ConvRot INT8 weights with "
                "--h3_convrot_int8_fwd int8 and --h3_convrot_int8_bwd int8"
            )
        if convrot_int8_active and args.block_swap_granularity == "layer":
            raise ValueError(
                "--block_swap_granularity layer bypasses the ConvRot INT8 forward and corrupts the base output; "
                "use --block_swap_granularity block or drop --h3_convrot_int8/--int8_convrot_base"
            )
        if not 0.0 <= args.h3_caption_dropout_rate <= 1.0:
            raise ValueError("--h3_caption_dropout_rate must lie in [0, 1]")
        if not math.isfinite(args.h3_qwen_control_dropout_rate) or not 0.0 <= args.h3_qwen_control_dropout_rate <= 1.0:
            raise ValueError("--h3_qwen_control_dropout_rate must be finite and lie in [0, 1]")
        if args.h3_extension_video_frames < 0 or args.h3_extension_audio_latents < 0:
            raise ValueError("H3 extension context lengths must be non-negative")
        self._extension_video_frames = args.h3_extension_video_frames
        self._extension_audio_latents = args.h3_extension_audio_latents
        self._extension_route = args.h3_extension_route
        self._block_swap_h2d_only = bool(args.block_swap_h2d_only)
        self._frame_sigma_jitter = args.h3_frame_sigma_jitter
        if not 0.0 <= args.h3_frame_sigma_jitter <= 1.0:
            raise ValueError("--h3_frame_sigma_jitter must lie in [0, 1]")
        self._spatial_density_jitter = args.h3_spatial_density_jitter
        if not math.isfinite(args.h3_spatial_density_jitter) or args.h3_spatial_density_jitter < 0:
            raise ValueError("--h3_spatial_density_jitter must be finite and non-negative")
        self._keyframe_anchors = _parse_keyframe_anchors(args.h3_keyframe_anchors)
        self._keyframe_random_count = args.h3_keyframe_random_count
        self._guide_specs = _parse_guide_specs(getattr(args, "h3_guide_specs", ""))
        if args.h3_keyframe_random_count < 0:
            raise ValueError("--h3_keyframe_random_count cannot be negative")
        if self._keyframe_anchors and args.h3_keyframe_random_count:
            raise ValueError("H3 keyframe anchors are either listed or drawn at random, not both")
        keyframes = bool(self._keyframe_anchors) or bool(args.h3_keyframe_random_count) or bool(self._guide_specs)
        if getattr(args, "h3_teacher_matching", False) and (
            keyframes
            or args.h3_mask_mode != "off"
            or args.h3_mask_audio
            or args.h3_extension_video_frames
            or args.h3_extension_audio_latents
            or args.h3_observed_modality is not None
            or args.h3_qwen_control_dropout_rate > 0
        ):
            raise ValueError(
                "--h3_teacher_matching requires an unconditioned T2VA student; remove keyframes, guides, masks, extension, observed modality and control dropout"
            )
        if keyframes and (args.h3_extension_video_frames or args.h3_extension_audio_latents):
            raise ValueError("H3 keyframe conditioning and extension both claim the observed rows; enable only one")
        if keyframes and (args.h3_mask_mode != "off" or args.h3_mask_audio):
            raise ValueError("H3 keyframe conditioning and masked conditioning both claim the observed rows; enable only one")
        if keyframes and args.h3_training_mode not in ("fl2va", "ref2va", "ref2va_omni"):
            raise ValueError("H3 keyframe conditioning requires FL2VA or Ref2VA training with video targets")
        if self._guide_specs and args.h3_training_mode == "fl2va":
            raise ValueError("--h3_guide_specs currently requires Ref2VA or Ref2VA-Omni training")
        self._mask_mode = args.h3_mask_mode
        self._mask_audio = args.h3_mask_audio
        self._mask_bounds = (args.h3_mask_min_fraction, args.h3_mask_max_fraction)
        if not 0.0 < args.h3_mask_min_fraction <= args.h3_mask_max_fraction <= 1.0:
            raise ValueError("H3 mask fractions must satisfy 0 < min <= max <= 1")
        masking = args.h3_mask_mode != "off" or args.h3_mask_audio
        extension = bool(args.h3_extension_video_frames or args.h3_extension_audio_latents)
        for name in ("h3_mask_probability", "h3_extension_probability"):
            value = float(getattr(args, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"--{name} must be finite and lie in [0, 1]")
        if args.h3_mask_probability < 1.0 and not masking:
            raise ValueError("--h3_mask_probability requires --h3_mask_mode or --h3_mask_audio")
        if args.h3_extension_probability < 1.0 and not extension:
            raise ValueError("--h3_extension_probability requires --h3_extension_video_frames or --h3_extension_audio_latents")
        if masking and extension:
            # Both recipes claim the observed rows, so they may share a run only
            # when a per-step draw picks at most one of them for each step.
            if args.h3_mask_probability >= 1.0 and args.h3_extension_probability >= 1.0:
                raise ValueError("H3 masked conditioning and extension both claim the observed rows; enable only one")
            if args.h3_mask_probability + args.h3_extension_probability > 1.0:
                raise ValueError(
                    "--h3_mask_probability and --h3_extension_probability select at most one recipe per step, "
                    "so together they must not exceed 1"
                )
        # Masking and per-row-sigma extension only pin rows inside the target
        # block, which every layout carries, so both combine with Ref2VA.
        # condition_rows extension instead duplicates the observed span as extra
        # clean rows, which only the T2VA packer knows how to place.
        if (
            (args.h3_extension_video_frames or args.h3_extension_audio_latents)
            and args.h3_training_mode != "fl2va"
            and args.h3_extension_route != "per_row_sigma"
        ):
            raise ValueError(
                f"H3 extension under --h3_training_mode {args.h3_training_mode} requires "
                "--h3_extension_route per_row_sigma; --h3_extension_route condition_rows needs "
                "--h3_training_mode fl2va with --task t2va caches"
            )
        # Jitter re-noises the whole video at per-frame levels, which silently
        # overwrites any row a conditioning mode pinned as observed and leaves
        # the row timesteps disagreeing with the noise actually applied.
        conditioning = (
            keyframes
            or masking
            or bool(args.h3_extension_video_frames or args.h3_extension_audio_latents)
            or args.h3_observed_modality is not None
        )
        if args.h3_frame_sigma_jitter > 0 and conditioning:
            raise ValueError(
                "--h3_frame_sigma_jitter re-noises every frame, so it cannot be combined with a conditioning mode "
                "that presents part of the target as observed (--h3_observed_modality, extension, keyframes, or masking)"
            )
        if args.h3_frame_sigma_jitter > 0 and args.weighting_scheme in {"sigma_sqrt", "cosmap"}:
            raise ValueError(
                f"--h3_frame_sigma_jitter cannot be combined with --weighting_scheme {args.weighting_scheme}: "
                "per-frame weighting is not supported"
            )
        if args.h3_sigma_sqrt_max_weight <= 0:
            raise ValueError("MiniMax H3 --h3_sigma_sqrt_max_weight must be positive")
        if args.reference_image_max_pixels < 0:
            raise ValueError("MiniMax H3 --reference_image_max_pixels must be non-negative")
        # Defer to the canonical validator so a value accepted here cannot fail
        # later inside reference_key_suffix() with a different lower bound.
        validate_reference_video_sizing(args.reference_video_short_edge, args.reference_video_max_pixels)
        validate_reference_video_fps(args.reference_video_fps)
        if getattr(args, "h3_reference_video_stride_rope", False) and not args.reference_video_fps:
            raise ValueError("H3 reference-video stride RoPE requires a positive --reference_video_fps")
        if args.h3_max_caption_tokens < 0:
            raise ValueError("MiniMax H3 --h3_max_caption_tokens must be non-negative")
        if args.reference_image_size_mode == "short_edge" and args.reference_image_max_pixels:
            raise ValueError("--reference_image_max_pixels applies only to --reference_image_size_mode target_area")
        if args.h3_guidance_distillation_scale is not None and float(getattr(args, "network_dropout", 0.0) or 0.0) > 0:
            raise ValueError(
                "H3 guidance-consistent training cannot replay --network_dropout across different prompt lengths; "
                "use rank_dropout or module_dropout instead"
            )
        if args.fp8_base and args.h3_adaln_rank is None:
            # AdaLN is ~39% of the transformer and is quantized by default, yet
            # measured against the BF16 reference the reduction is both smaller
            # and more faithful than quantizing it.
            logger.info(
                "MiniMax H3: --fp8_base quantizes the AdaLN projections. Reducing them instead with "
                "--h3_adaln_rank 16 is both smaller and closer to the BF16 reference; consider adding it."
            )
        if args.fp8_base:
            # H3 supports only weight-only scaled FP8. Reuse the common
            # --fp8_base switch without exposing an H3-only parser field, and
            # prevent the base trainer from casting the mixed-precision shell
            # and norms directly to float8.
            args.fp8_scaled = True
        if args.int8_convrot_base and args.fp8_base:
            raise ValueError("MiniMax H3 --int8_convrot_base cannot be combined with --fp8_base")
        if getattr(args, "h3_fp8_scaled_mm", False):
            if not args.fp8_base:
                raise ValueError("--h3_fp8_scaled_mm requires --fp8_base")
            if args.h3_fp8_quantization_mode != "tensor":
                raise ValueError(
                    "--h3_fp8_scaled_mm computes on FP8 tensor cores via torch._scaled_mm, which carries "
                    "per-tensor scales only; pass --h3_fp8_quantization_mode tensor (block/channel modes "
                    "dequantize to bf16 instead and gain no compute speed)"
                )
        if args.blocks_to_swap is not None and args.blocks_to_swap < 0:
            raise ValueError("MiniMax H3 --blocks_to_swap must be non-negative")
        if getattr(args, "h3_gradient_checkpointing_swapped", False):
            if not args.gradient_checkpointing:
                raise ValueError("--h3_gradient_checkpointing_swapped requires --gradient_checkpointing")
            if not (args.blocks_to_swap or 0) > 0:
                raise ValueError("--h3_gradient_checkpointing_swapped requires --blocks_to_swap")
            if args.h3_gradient_checkpointing_blocks is not None:
                raise ValueError(
                    "--h3_gradient_checkpointing_swapped cannot be combined with --h3_gradient_checkpointing_blocks: "
                    "both choose which blocks are checkpointed"
                )
        if args.h3_gradient_checkpointing_blocks is not None:
            checkpoint_blocks = args.h3_gradient_checkpointing_blocks
            if not 0 <= checkpoint_blocks <= 50:
                raise ValueError("--h3_gradient_checkpointing_blocks must be in [0, 50]")
            if not args.gradient_checkpointing:
                raise ValueError("--h3_gradient_checkpointing_blocks requires --gradient_checkpointing")
            if checkpoint_blocks < 50 and (args.blocks_to_swap or 0) > 0:
                # Every swap implementation streams a block's weights through a
                # buffer that is repointed or overwritten in place once the block's
                # forward has been consumed. Only checkpoint recomputation re-reads
                # those weights at backward time; an eager block instead saves the
                # streamed view directly into the autograd graph, so backward reads
                # either a stale ring slot (h2d_only, which is why block swap
                # requires gradient checkpointing at all) or a CPU-resident storage.
                raise ValueError("partial H3 gradient checkpointing cannot be combined with block swap")
        checkpoint_keep = getattr(args, "h3_checkpoint_keep", "none")
        attention_cache_blocks = getattr(args, "h3_attention_cache_blocks", 0)
        if attention_cache_blocks < 0:
            raise ValueError("--h3_attention_cache_blocks must be nonnegative")
        if attention_cache_blocks:
            if not args.gradient_checkpointing or args.gradient_checkpointing_cpu_offload or checkpoint_keep != "none":
                raise ValueError(
                    "--h3_attention_cache_blocks requires gradient checkpointing without CPU offload or --h3_checkpoint_keep"
                )
            if getattr(args, "compile_fullgraph", False):
                raise ValueError(
                    "--h3_attention_cache_blocks uses an opaque attention boundary; --compile_fullgraph is unsupported"
                )
            if not args.sdpa or getattr(args, "h3_int8_attention", "off") == "train" or getattr(args, "h3_attn_autotune", False):
                raise ValueError("--h3_attention_cache_blocks requires dense --sdpa without train INT8 or autotune")
            if (
                getattr(args, "h3_block_sparse_kv_fraction", 0.0) > 0
                or getattr(args, "h3_block_sparse_threshold", 0.0) > 0
                or getattr(args, "h3_sparse_router", None)
                or getattr(args, "h3_miowtion_predictor", None)
            ):
                raise ValueError("--h3_attention_cache_blocks cannot be combined with sparse attention")
        linear_cache_blocks = getattr(args, "h3_linear_cache_blocks", 0)
        linear_cache_mode = getattr(args, "h3_linear_cache_mode", "ffn_out")
        linear_cache_max_ram_gib = float(getattr(args, "h3_linear_cache_max_ram_gib", 0.0) or 0.0)
        if linear_cache_blocks < 0:
            raise ValueError("--h3_linear_cache_blocks must be nonnegative")
        if linear_cache_max_ram_gib < 0.0:
            raise ValueError("--h3_linear_cache_max_ram_gib must be nonnegative")
        if linear_cache_mode not in ("out_fc2", "fc1", "ffn_out", "all"):
            raise ValueError(f"unsupported --h3_linear_cache_mode: {linear_cache_mode!r}")
        if linear_cache_max_ram_gib > 0.0 and not linear_cache_blocks:
            raise ValueError("--h3_linear_cache_max_ram_gib requires --h3_linear_cache_blocks > 0")
        if linear_cache_blocks:
            if not callable(getattr(self, "_validate_full_finetune_args", None)):
                raise ValueError("--h3_linear_cache_blocks supports BF16 full fine-tuning only, not LoRA")
            if not args.gradient_checkpointing or args.gradient_checkpointing_cpu_offload or checkpoint_keep != "none":
                raise ValueError(
                    "--h3_linear_cache_blocks requires gradient checkpointing without CPU offload or --h3_checkpoint_keep"
                )
            if getattr(args, "compile_fullgraph", False):
                raise ValueError("--h3_linear_cache_blocks uses an eager linear cache boundary; --compile_fullgraph is unsupported")
            if getattr(args, "h3_ffn_chunk_rows", 0) or getattr(args, "h3_swiglu_chunk_rows", 0):
                raise ValueError("--h3_linear_cache_blocks cannot be combined with chunked FFN/SwiGLU")
        if checkpoint_keep != "none":
            # The policy keeps activations in the selective checkpoint cache,
            # which neither the CPU offload hooks nor a compiled block can see,
            # and it only works where the attention forward is a dispatcher op.
            if not args.gradient_checkpointing:
                raise ValueError("--h3_checkpoint_keep requires --gradient_checkpointing")
            if args.gradient_checkpointing_cpu_offload:
                raise ValueError("--h3_checkpoint_keep cannot be combined with --gradient_checkpointing_cpu_offload")
            if args.compile:
                raise ValueError("--h3_checkpoint_keep cannot be combined with --compile")
            if getattr(args, "h3_int8_attention", "off") == "train":
                raise ValueError("--h3_checkpoint_keep cannot be combined with --h3_int8_attention train")
            if getattr(args, "h3_block_sparse_kv_fraction", 0.0) > 0 or getattr(args, "h3_block_sparse_threshold", 0.0) > 0:
                raise ValueError("--h3_checkpoint_keep cannot be combined with block-sparse attention")
            if (args.blocks_to_swap or 0) > 0 and getattr(args, "block_swap_granularity", "block") == "layer":
                raise ValueError("--h3_checkpoint_keep cannot be combined with --block_swap_granularity layer")
            if checkpoint_keep in ("qkv", "adaln", "mlp") and args.h3_convrot_int8_lora_fused:
                # The fused kernel runs base and adapter in one Triton launch,
                # bypassing the base projection's forward the region wraps.
                raise ValueError(f"--h3_checkpoint_keep {checkpoint_keep} cannot be combined with --h3_convrot_int8_lora_fused")
        if args.h3_gradient_checkpointing_cpu_offload_pin_memory and not (
            args.gradient_checkpointing and args.gradient_checkpointing_cpu_offload
        ):
            raise ValueError(
                "--h3_gradient_checkpointing_cpu_offload_pin_memory requires "
                "--gradient_checkpointing and --gradient_checkpointing_cpu_offload"
            )
        if args.h3_reusable_activation_offload and not (args.gradient_checkpointing and args.gradient_checkpointing_cpu_offload):
            raise ValueError(
                "--h3_reusable_activation_offload requires --gradient_checkpointing and --gradient_checkpointing_cpu_offload"
            )
        growth_mib = getattr(args, "h3_activation_offload_growth_mib", 0)
        if type(growth_mib) is not int or growth_mib not in (0, 4, 8):
            raise ValueError("--h3_activation_offload_growth_mib must be 0, 4, or 8")
        if growth_mib and not args.h3_reusable_activation_offload:
            raise ValueError("--h3_activation_offload_growth_mib requires --h3_reusable_activation_offload")
        if getattr(args, "gradient_checkpointing_cpu_offload_dtype", "none") != "none":
            if not (args.gradient_checkpointing and args.gradient_checkpointing_cpu_offload):
                raise ValueError(
                    "--gradient_checkpointing_cpu_offload_dtype requires "
                    "--gradient_checkpointing and --gradient_checkpointing_cpu_offload"
                )
            if not args.h3_reusable_activation_offload:
                # Compression lives at the reusable offloader's pack/unpack
                # boundary; the plain ``save_on_cpu`` path has no hook to apply
                # it, so silently ignoring the flag there would be worse.
                raise ValueError("--gradient_checkpointing_cpu_offload_dtype requires --h3_reusable_activation_offload")
        if args.block_swap_h2d_only and not args.use_pinned_memory_for_block_swap:
            logger.warning(
                "MiniMax H3 H2D-only block swap without pinned host memory uses staged copies and can be substantially slower; "
                "add --use_pinned_memory_for_block_swap for direct asynchronous transfers"
            )
        if not (args.sdpa or args.flash_attn or args.flash3 or args.flash4):
            raise ValueError("MiniMax H3 training requires --sdpa, --flash_attn, --flash3, or --flash4")
        if args.h3_attn_auto_dispatch and not args.sdpa:
            raise ValueError("--h3_attn_auto_dispatch requires --sdpa")
        if getattr(args, "h3_attn_autotune", False):
            if not args.sdpa:
                raise ValueError("--h3_attn_autotune requires --sdpa")
            if args.h3_attn_auto_dispatch:
                raise ValueError("--h3_attn_autotune already probes cuDNN; --h3_attn_auto_dispatch is redundant with it")
        if getattr(args, "h3_int8_attention", "off") != "off" and args.compile:
            raise ValueError("--h3_int8_attention cannot currently be combined with --compile")
        if getattr(args, "h3_compile_attention", "inline") == "opaque" and getattr(args, "compile_fullgraph", False):
            raise ValueError("--h3_compile_attention opaque is one graph break per block, which --compile_fullgraph forbids")
        block_sparse_kv_fraction = getattr(args, "h3_block_sparse_kv_fraction", 0.0)
        block_sparse_threshold = getattr(args, "h3_block_sparse_threshold", 0.0)
        miowtion_predictor = getattr(args, "h3_miowtion_predictor", None)
        # The runtime config rejects the same bounds, but only on the first
        # forward, after model loading and caching have already been paid for.
        if not 0.0 <= block_sparse_kv_fraction <= 1.0:
            raise ValueError("--h3_block_sparse_kv_fraction must be in [0, 1]")
        if not 0.0 <= block_sparse_threshold <= 1.0:
            raise ValueError("--h3_block_sparse_threshold must be in [0, 1]")
        _parse_block_sparse_block_shape(getattr(args, "h3_block_sparse_block_shape", None))
        if miowtion_predictor:
            if block_sparse_kv_fraction <= 0:
                raise ValueError("--h3_miowtion_predictor requires --h3_block_sparse_kv_fraction above 0")
            if block_sparse_threshold > 0:
                raise ValueError("--h3_miowtion_predictor cannot be combined with --h3_block_sparse_threshold")
            if getattr(args, "h3_block_sparse_block_shape", None):
                raise ValueError(
                    "--h3_miowtion_predictor cannot be combined with --h3_block_sparse_block_shape; "
                    "the predictor bundle supplies its geometry-specific tile plans"
                )
        if block_sparse_kv_fraction > 0 or block_sparse_threshold > 0:
            if getattr(args, "h3_int8_attention", "off") != "off":
                # Block-sparse attention takes every unmasked call and masked
                # calls fall back to dense, so INT8 attention would never run.
                raise ValueError(
                    "--h3_block_sparse_kv_fraction/--h3_block_sparse_threshold cannot be combined with --h3_int8_attention"
                )
            if args.compile:
                # flex_attention compiles its own kernel; nesting that inside
                # region-compiled blocks is untested.
                raise ValueError(
                    "--h3_block_sparse_kv_fraction/--h3_block_sparse_threshold cannot currently be combined with --compile"
                )
        sparse_router = getattr(args, "h3_sparse_router", None)
        if sparse_router is not None:
            if args.h3_training_mode not in ("ref2va", "ref2va_omni"):
                raise ValueError("--h3_sparse_router requires Ref2VA training")
            if args.h3_sparse_exact_blocks <= 0 or args.h3_sparse_temporal_radius < 0:
                raise ValueError("H3 sparse exact blocks must be positive and temporal radius non-negative")
            if args.compile:
                raise ValueError("H3 sparse reference attention cannot be combined with --compile")
            if getattr(args, "train_batch_size", 1) != 1:
                raise ValueError("H3 sparse reference attention requires --train_batch_size 1")
            if getattr(args, "h3_int8_attention", "off") != "off":
                raise ValueError("--h3_sparse_router cannot be combined with --h3_int8_attention")
            if block_sparse_kv_fraction > 0 or block_sparse_threshold > 0 or miowtion_predictor:
                raise ValueError("--h3_sparse_router cannot be combined with another sparse attention backend")
            if checkpoint_keep != "none":
                raise ValueError("--h3_sparse_router cannot be combined with --h3_checkpoint_keep")
            if getattr(args, "h3_varlen_padding", False):
                raise ValueError("--h3_sparse_router does not support padded/varlen attention")
            if getattr(args, "h3_guide_specs", None) or getattr(args, "h3_keyframe_anchors", None):
                raise ValueError("--h3_sparse_router does not support additional visual guides")
        if args.split_attn:
            raise ValueError("MiniMax H3 training does not support split attention")
        target_noise_coupling = getattr(args, "h3_target_noise_coupling", "independent")
        reference_route = getattr(args, "h3_reference_route", "dual")
        validate_target_noise_coupling(target_noise_coupling)
        validate_reference_route(reference_route)
        if target_noise_coupling != "independent" and not getattr(args, "one_frame", False):
            raise ValueError("--h3_target_noise_coupling shared applies to one-frame target slots and requires --one_frame")
        if reference_route != "dual":
            if not (args.h3_training_mode in ("ref2va", "ref2va_omni") or getattr(args, "one_frame", False)):
                raise ValueError(
                    "--h3_reference_route other than dual requires --one_frame or --h3_training_mode ref2va/ref2va_omni"
                )
        if args.sample_prompts:
            required = {
                "--text_encoder": args.text_encoder,
                "--vae": args.vae,
                "--audio_vae": args.audio_vae,
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError("MiniMax H3 sampling during training requires " + ", ".join(missing))

    @staticmethod
    def _check_h3_profile_window(profile_steps: int, max_train_steps: int) -> None:
        needed = H3_PROFILE_WAIT_STEPS + H3_PROFILE_WARMUP_STEPS + profile_steps
        if int(max_train_steps) < needed:
            raise ValueError(
                f"--h3_profile_steps {profile_steps} records optimizer steps "
                f"{H3_PROFILE_WAIT_STEPS + H3_PROFILE_WARMUP_STEPS + 1}..{needed}, but the run has only "
                f"{max_train_steps}; raise --max_train_steps or lower --h3_profile_steps"
            )

    def train(self, args):
        try:
            return super().train(args)
        finally:
            self._finalize_h3_profiler()

    def _finalize_h3_profiler(self) -> None:
        profiler, self._h3_profiler = self._h3_profiler, None
        if profiler is not None:
            profiler.abort()

    @staticmethod
    def _enable_lora_fused_bf16(network):
        modules = [module for module in network.modules() if hasattr(module, "lora_fused_bf16")]
        for module in modules:
            module.lora_fused_bf16 = True
        eligible = sum(module.fused_bf16_eligible() for module in modules if hasattr(module, "fused_bf16_eligible"))
        logger.info("--h3_lora_fused_bf16 eligible_modules=%d total_flagged_modules=%d", eligible, len(modules))
        if not eligible:
            logger.warning(
                "--h3_lora_fused_bf16 has 0%% coverage (0/%d). Requires bias-free BF16 Linear base and adapters "
                "without dropout, splits or forward NoRA. FP32 LoRA master weights remain unchanged.",
                len(modules),
            )
        if not modules:
            raise RuntimeError("--h3_lora_fused_bf16 found no LoRA modules to fuse")
        return eligible, len(modules)

    def on_train_start(self, args, accelerator, network, transformer, optimizer) -> None:
        super().on_train_start(args, accelerator, network, transformer, optimizer)
        if getattr(args, "block_swap_h2d_only", False):
            from musubi_tuner.minimax_h3.lora_streaming import install_lora_streaming_boundaries

            install_lora_streaming_boundaries(accelerator.unwrap_model(transformer), accelerator.unwrap_model(network))
        self._refresh_privileged_teacher_ema_after_prepare(args, accelerator, network)
        self._install_fused_optimizer(args, accelerator, optimizer)
        if getattr(args, "h3_fused_elementwise", False) and isinstance(network, torch.nn.Module):
            # The adapters' delta add joins the single-rounding regime for factors that are not
            # powers of two (power-of-two factors already take the fused, bit-identical path).
            for module in network.modules():
                if hasattr(module, "fused_scale_add"):
                    module.fused_scale_add = True
        if getattr(args, "h3_lora_fused_bf16", False) and isinstance(network, torch.nn.Module):
            self._enable_lora_fused_bf16(network)
        if getattr(args, "h3_lora_owned_2d", False):
            unwrapped_network = accelerator.unwrap_model(network)
            if getattr(unwrapped_network, "sds_enabled", False):
                raise ValueError("--h3_lora_owned_2d supports standard LoRA, not SDS-LoRA")
            enabled = 0
            if isinstance(unwrapped_network, torch.nn.Module):
                for module in unwrapped_network.modules():
                    if hasattr(module, "lora_owned_2d"):
                        module.lora_owned_2d = True
                        enabled += 1
            if enabled == 0:
                raise RuntimeError("--h3_lora_owned_2d found no standard LoRA modules")
            logger.info("--h3_lora_owned_2d: owned 2-D LoRA path enabled on %d modules", enabled)
        if getattr(args, "h3_lora_triton_up_add", False):
            unwrapped_network = accelerator.unwrap_model(network)
            if getattr(unwrapped_network, "sds_enabled", False):
                raise ValueError("--h3_lora_triton_up_add supports standard LoRA, not SDS-LoRA")
            enabled = 0
            if isinstance(unwrapped_network, torch.nn.Module):
                for module in unwrapped_network.modules():
                    if hasattr(module, "lora_triton_up_add"):
                        module.lora_triton_up_add = True
                        enabled += 1
            if enabled == 0:
                raise RuntimeError("--h3_lora_triton_up_add found no standard LoRA modules")
            logger.info("--h3_lora_triton_up_add: Triton fused LoRA up+add enabled on %d modules", enabled)
        self._start_h3_profiler(args, accelerator)

    def _start_h3_profiler(self, args, accelerator) -> None:
        """Start shared profiling without installing optimizer or adapter hooks."""
        self._h3_profiler = None
        steps = int(getattr(args, "h3_profile_steps", 0) or 0)
        if steps <= 0:
            return
        # max_train_steps is final here (an epoch count has been converted by now).
        self._check_h3_profile_window(steps, args.max_train_steps)
        if not accelerator.is_main_process:
            return
        output_name = getattr(args, "output_name", None) or "h3"
        output_path = Path(args.output_dir) / f"{output_name}_profile.txt"
        self._h3_profiler = H3StepProfiler(steps, accelerator.device, output_path)
        self._h3_profiler.start()

    @staticmethod
    def _validate_fused_precision(args, accelerator=None) -> None:
        if getattr(args, "fused_backward_pass", False) and (
            getattr(args, "mixed_precision", None) == "fp16" or getattr(accelerator, "scaler", None) is not None
        ):
            raise ValueError(
                "--fused_backward_pass cannot use FP16 GradScaler because hooks run before unscaling and overflow checks. "
                "Use --mixed_precision bf16 or disable fused backward."
            )

    @staticmethod
    def _patch_fused_optimizer(args, raw_optimizer) -> None:
        if getattr(args, "adafactor_triton", False):
            from musubi_tuner.modules.adafactor_triton import patch_adafactor_triton

            patch_adafactor_triton(raw_optimizer)
            logger.info("MiniMax H3 LoRA Adafactor uses the Triton 2D BF16 fast path")
        else:
            from musubi_tuner.modules.adafactor_fused import patch_adafactor_fused

            patch_adafactor_fused(raw_optimizer)
            logger.info("MiniMax H3 LoRA Adafactor uses fused per-parameter backward updates")

    @classmethod
    def _install_fused_optimizer(cls, args, accelerator, optimizer) -> None:
        if not getattr(args, "fused_backward_pass", False):
            return
        cls._validate_fused_precision(args, accelerator)
        if accelerator.num_processes != 1:
            raise ValueError("--fused_backward_pass requires a single process; hooks step before distributed gradient reduction")
        # trainer_base calls step on every microstep. Keep Accelerate's step and
        # zero_grad gates intact, including for gradients left by earlier backwards.
        raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        cls._patch_fused_optimizer(args, raw_optimizer)
        nan_guard_enabled = cls._resolve_h3_nan_guard_enabled(args)
        raw_optimizer._h3_nonfinite_grad_guard = nan_guard_enabled
        raw_optimizer._h3_nonfinite_grad_skips = 0
        raw_optimizer._h3_step_loss_finite = None
        accelerator._h3_final_backward = True
        accelerator._h3_fused_optimizer = raw_optimizer
        # diagnose_gradients.py replaces this proxy after hook installation.
        optimizer.step_param = raw_optimizer.step_param

        def make_hook(parameter: torch.nn.Parameter, group_index: int):
            def grad_hook(_tensor: torch.Tensor) -> None:
                if not accelerator.sync_gradients or not accelerator._h3_final_backward:
                    return
                grad = parameter.grad
                if nan_guard_enabled and grad is not None and not grad.is_cuda:
                    loss_finite = getattr(raw_optimizer, "_h3_step_loss_finite", None)
                    loss_ok = True if not isinstance(loss_finite, torch.Tensor) else bool(loss_finite.all().item())
                    if not loss_ok or not bool(torch.isfinite(grad).all().item()):
                        raw_optimizer._h3_nonfinite_grad_skips = int(getattr(raw_optimizer, "_h3_nonfinite_grad_skips", 0)) + 1
                        parameter.grad = None
                        return
                # Resume replaces group dictionaries. Resolve the live LR here.
                optimizer.step_param(parameter, raw_optimizer.param_groups[group_index])
                # The raw step skips cleared grads and picks up parameters that
                # participated only in earlier backwards of this update.
                parameter.grad = None

            return grad_hook

        for group_index, param_group in enumerate(raw_optimizer.param_groups):
            for parameter in param_group["params"]:
                if parameter.requires_grad:
                    parameter.register_post_accumulate_grad_hook(make_hook(parameter, group_index))

    def _can_defer_nan_guard(self, accelerator, loss: torch.Tensor):
        fused_opt = getattr(accelerator, "_h3_fused_optimizer", None)
        if fused_opt is None or not bool(getattr(fused_opt, "_h3_nonfinite_grad_guard", False)):
            return False, None
        if isinstance(loss, torch.Tensor) and (loss.is_cuda or bool(getattr(self, "_h3_force_deferred_nan_guard", False))):
            return True, fused_opt
        return False, None

    def _clear_deferred_loss_guard(self) -> None:
        fused_opt = getattr(self, "_h3_deferred_loss_optimizer", None)
        if fused_opt is not None and hasattr(fused_opt, "_h3_step_loss_finite"):
            fused_opt._h3_step_loss_finite = None
        self._h3_deferred_loss_finite = None
        self._h3_deferred_loss_optimizer = None
        self._h3_deferred_loss_sample = None
        self._h3_deferred_loss_context = None

    def _guard_loss_before_backward(self, accelerator, scaled_loss: torch.Tensor, *, context: str) -> None:
        if not getattr(self, "_h3_nan_guard_enabled", False):
            return
        can_defer, fused_opt = self._can_defer_nan_guard(accelerator, scaled_loss)
        if can_defer:
            loss_finite = torch.isfinite(scaled_loss.detach()).all()
            prev = getattr(fused_opt, "_h3_step_loss_finite", None)
            combined = (
                loss_finite
                if not isinstance(prev, torch.Tensor)
                else (prev.to(device=loss_finite.device, dtype=torch.bool) & loss_finite)
            )
            fused_opt._h3_step_loss_finite = combined
            self._h3_deferred_loss_finite = combined
            self._h3_deferred_loss_optimizer = fused_opt
            sample = scaled_loss.detach().float().reshape(-1)[0] if scaled_loss.numel() else None
            prev_sample = getattr(self, "_h3_deferred_loss_sample", None)
            if isinstance(prev_sample, torch.Tensor) and isinstance(sample, torch.Tensor):
                self._h3_deferred_loss_sample = torch.where(
                    torch.isfinite(prev_sample),
                    sample.to(device=prev_sample.device, dtype=torch.float32),
                    prev_sample,
                )
            elif sample is not None:
                self._h3_deferred_loss_sample = sample
            self._h3_deferred_loss_context = context
            return
        if not bool(torch.isfinite(scaled_loss).all().item()):
            sample_val = scaled_loss.detach().float().reshape(-1)[0].item() if scaled_loss.numel() else float("nan")
            raise FloatingPointError(f"Non-finite H3 training loss detected {context}: {sample_val!r}")

    def _flush_deferred_step_guards(self) -> None:
        deferred = getattr(self, "_h3_deferred_loss_finite", None)
        if deferred is None:
            return
        sample = getattr(self, "_h3_deferred_loss_sample", None)
        context = getattr(self, "_h3_deferred_loss_context", None) or "in backward_loss"
        try:
            if not bool(deferred.all().item()):
                sample_val = float(sample.item()) if isinstance(sample, torch.Tensor) else float("nan")
                raise FloatingPointError(f"Non-finite H3 training loss detected {context}: {sample_val!r}")
        finally:
            self._clear_deferred_loss_guard()

    def _internal_backward(self, accelerator, loss, *, final=False) -> None:
        if getattr(self, "_batch_read_only", False):
            return
        # Apply the same correction after auxiliary, item or group weighting.
        loss = self._scale_backward_loss(loss)
        self._guard_loss_before_backward(accelerator, loss, context="before backward")
        # The hook and trainer share this accelerator, including on autograd
        # worker threads. A live loss returned to backward_loss is always final.
        if final or not getattr(accelerator, "_h3_final_backward", False):
            try:
                accelerator.backward(loss)
            except BaseException:
                self._clear_deferred_loss_guard()
                raise
            return
        accelerator._h3_final_backward = False
        try:
            accelerator.backward(loss)
        except BaseException:
            self._clear_deferred_loss_guard()
            raise
        finally:
            accelerator._h3_final_backward = True

    @staticmethod
    def _check_multi_backward(args, route: str) -> None:
        """LoRA can retain gradients until the final backward. Dense training overrides this check."""

    def on_post_optimizer_step(self, args, accelerator, network, transformer, sync_gradients, global_step) -> None:
        super().on_post_optimizer_step(args, accelerator, network, transformer, sync_gradients, global_step)
        successful = sync_gradients and not bool(getattr(accelerator, "optimizer_step_was_skipped", False))
        if successful:
            has_ema = (
                float(getattr(args, "h3_teacher_ema_decay", 0.0) or 0.0) != 0.0
                or float(getattr(args, "h3_adapter_ema_decay", 0.0) or 0.0) > 0.0
            )
            if has_ema:
                self._flush_deferred_step_guards()
            self._update_privileged_teacher_ema(args, accelerator, network, global_step)
            self._update_adapter_ema(args, accelerator, network, global_step)
            self.snapshot_teacher(args, accelerator, network, transformer, global_step)
        self._step_h3_profiler(sync_gradients)

    def _step_h3_profiler(self, sync_gradients: bool) -> None:
        if self._h3_profiler is None or not sync_gradients:
            return
        self._h3_profiler.step()
        if self._h3_profiler.finished:
            self._h3_profiler = None

    # ------------------------------------------------------------------ adapter EMA
    @staticmethod
    def _adapter_snapshot(accelerator, network) -> dict[str, torch.Tensor]:
        unwrapped = accelerator.unwrap_model(network)
        export = getattr(unwrapped, "export_state_dict", None)
        if callable(export):
            # Installation and post-prepare refresh only need transient views.
            return {key: value.detach().float() for key, value in export().items()}
        snapshot = getattr(unwrapped, "snapshot_weights", None)
        if not callable(snapshot):
            raise TypeError("--h3_teacher_ema_decay requires a stock H3 LoRA network with snapshot_weights()")
        weights = snapshot(torch.float32)
        if not weights:
            raise ValueError("--h3_teacher_ema_decay found no adapter tensors")
        return {key: value.detach().cpu().float().clone() for key, value in sorted(weights.items())}

    @staticmethod
    def _adapter_snapshot_schema(weights: dict[str, torch.Tensor]) -> dict[str, dict[str, object]]:
        return {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(weights.items())}

    @staticmethod
    def _adapter_snapshot_trainable_keys(accelerator, network, weights) -> tuple[str, ...]:
        unwrapped = accelerator.unwrap_model(network)
        keys = []
        for module in list(getattr(unwrapped, "text_encoder_loras", ())) + list(getattr(unwrapped, "unet_loras", ())):
            prefix = getattr(module, "lora_name", None)
            if not prefix:
                continue
            keys.extend(f"{prefix}.{name}" for name, parameter in module.named_parameters() if parameter.requires_grad)
        keys = tuple(sorted(keys))
        missing = sorted(set(keys) - set(weights))
        if not keys or missing:
            raise ValueError(f"privileged teacher EMA cannot map trainable adapter tensors, missing={missing[:3]}")
        return keys

    def _privileged_teacher_ema_identity(self, args, accelerator, weights) -> dict[str, object]:
        identity: dict[str, object] = {
            "decay": float(args.h3_teacher_ema_decay),
            "role": "privileged_depth_zero",
            "process_index": int(accelerator.process_index),
            "num_processes": int(accelerator.num_processes),
            "network_module": str(args.network_module),
            "network_dim": None if getattr(args, "network_dim", None) is None else int(args.network_dim),
            "network_alpha": None if getattr(args, "network_alpha", None) is None else float(args.network_alpha),
            "dit": (None if getattr(args, "dit", None) is None else os.path.normcase(str(Path(args.dit).expanduser().resolve()))),
            "precision": {
                "mixed_precision": str(getattr(args, "mixed_precision", "no")),
                "dit_dtype": None if getattr(args, "dit_dtype", None) is None else str(args.dit_dtype),
                "fp8_base": bool(getattr(args, "fp8_base", False)),
                "fp8_scaled": bool(getattr(args, "fp8_scaled", False)),
            },
            "merged_base_weights": [
                {
                    "path": os.path.normcase(str(Path(path).expanduser().resolve())),
                    "multiplier": float(
                        args.base_weights_multiplier[index]
                        if getattr(args, "base_weights_multiplier", None) is not None and index < len(args.base_weights_multiplier)
                        else 1.0
                    ),
                }
                for index, path in enumerate(getattr(args, "base_weights", None) or ())
            ],
            "topology": self._adapter_snapshot_schema(weights),
            "trainable_tensors": list(self._privileged_teacher_ema_trainable_keys),
        }
        if getattr(args, "h3_frozen_nvfp4", False):
            identity["precision"]["h3_frozen_nvfp4"] = True
        if getattr(args, "h3_overlay_weights", None):
            identity["overlay"] = self._reamplify_overlay_identity(args)
        if self._runtime_base_specs:
            identity["runtime_base_adapters"] = self._runtime_base_public_identity()
        return identity

    def _install_privileged_teacher_ema(self, args, accelerator, transformer, network) -> None:
        decay = float(getattr(args, "h3_teacher_ema_decay", 0.0) or 0.0)
        if decay == 0:
            return
        weights = self._adapter_snapshot(accelerator, network)
        trainable_keys = self._adapter_snapshot_trainable_keys(accelerator, network, weights)
        devices = [accelerator.device] if accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            teacher = self._frozen_lora_from_weights(
                weights,
                1.0,
                accelerator,
                transformer,
                "privileged teacher EMA",
                "the trainable adapter before its first optimizer update",
            )
        teacher.set_enabled(False)
        self._privileged_teacher_ema_network = teacher
        self._bind_privileged_teacher_state(weights)
        self._privileged_teacher_ema_trainable_keys = trainable_keys
        self._privileged_teacher_ema_updates = 0
        self._privileged_teacher_ema_last_step = None

    def _bind_privileged_teacher_state(self, weights):
        # state_dict returns detached views into the live FP32 teacher. Rebind
        # after prepare/load so no cached pair points at pre-prepare storage.
        teacher = self._privileged_teacher_ema_network
        state = teacher.state_dict() if isinstance(teacher, torch.nn.Module) else weights
        if self._adapter_snapshot_schema(state) != self._adapter_snapshot_schema(weights):
            raise RuntimeError("privileged teacher EMA adapter topology changed")
        self._privileged_teacher_ema_weights = state
        self._privileged_teacher_ema_groups = None

    def _pair_privileged_teacher(self, accelerator, network):
        student = accelerator.unwrap_model(network)
        groups = {}
        paired = set()
        for module in list(student.text_encoder_loras) + list(student.unet_loras):
            for name, parameter in module.named_parameters():
                if not parameter.requires_grad:
                    continue
                key = f"{module.lora_name}.{name}"
                target = self._privileged_teacher_ema_weights.get(key)
                if target is None or target.shape != parameter.shape or target.dtype != torch.float32 or key in paired:
                    raise RuntimeError("privileged teacher EMA adapter topology changed during training")
                paired.add(key)
                normalize = getattr(module, "nora", "off") == "forward" and name.startswith("lora_down.")
                targets, sources = groups.setdefault((target.device, parameter.device, parameter.dtype, normalize), ([], []))
                targets.append(target)
                sources.append(parameter)
        if paired != set(self._privileged_teacher_ema_trainable_keys):
            raise RuntimeError("privileged teacher EMA trainable tensors changed during preparation")
        return groups

    @torch.no_grad()
    def _update_privileged_teacher_ema(self, args, accelerator, network, global_step: int) -> None:
        decay = float(getattr(args, "h3_teacher_ema_decay", 0.0) or 0.0)
        if decay == 0:
            return
        if self._privileged_teacher_ema_network is None or self._privileged_teacher_ema_weights is None:
            raise RuntimeError("privileged teacher EMA was not initialized before the optimizer step")
        completed_step = int(global_step) + 1
        if self._privileged_teacher_ema_last_step is not None and completed_step <= self._privileged_teacher_ema_last_step:
            raise RuntimeError("privileged teacher EMA received a duplicate or non-monotonic optimizer step")
        if self._privileged_teacher_ema_groups is None:
            self._privileged_teacher_ema_groups = self._pair_privileged_teacher(accelerator, network)
        for (device, source_device, dtype, normalize), (targets, sources) in self._privileged_teacher_ema_groups.items():
            if normalize:
                from musubi_tuner.networks.lora import normalize_lora_down

                sources = [normalize_lora_down(source) for source in sources]
            if dtype != torch.float32 or device != source_device:
                sources = [source.to(device=device, dtype=torch.float32) for source in sources]
            torch._foreach_mul_(targets, decay)
            torch._foreach_add_(targets, sources, alpha=1.0 - decay)
        self._privileged_teacher_ema_updates += 1
        self._privileged_teacher_ema_last_step = completed_step

    def _refresh_privileged_teacher_ema_after_prepare(self, args, accelerator, network) -> None:
        decay = float(getattr(args, "h3_teacher_ema_decay", 0.0) or 0.0)
        if decay == 0 or self._privileged_teacher_ema_state_loaded or self._privileged_teacher_ema_train_start_refreshed:
            return
        current = self._adapter_snapshot(accelerator, network)
        trainable_keys = self._adapter_snapshot_trainable_keys(accelerator, network, current)
        if self._adapter_snapshot_schema(current) != self._adapter_snapshot_schema(self._privileged_teacher_ema_weights or {}):
            raise RuntimeError("privileged teacher EMA adapter topology changed during distributed preparation")
        info = self._privileged_teacher_ema_network.load_state_dict(current, strict=False)
        if info.missing_keys or info.unexpected_keys:
            raise RuntimeError("privileged teacher EMA cannot refresh from the prepared adapter")
        self._bind_privileged_teacher_state(current)
        self._privileged_teacher_ema_trainable_keys = trainable_keys
        self._privileged_teacher_ema_updates = 0
        self._privileged_teacher_ema_last_step = None
        self._privileged_teacher_ema_train_start_refreshed = True

    def _register_privileged_teacher_ema_state_hooks(self, args, accelerator, transformer, network) -> None:
        self._install_privileged_teacher_ema(args, accelerator, transformer, network)
        state_name = f"h3_privileged_teacher_ema-rank{accelerator.process_index}.json"
        weights_name = f"h3_privileged_teacher_ema-rank{accelerator.process_index}.safetensors"

        def save_state(_models, _weights, output_dir):
            decay = float(getattr(args, "h3_teacher_ema_decay", 0.0) or 0.0)
            if decay == 0:
                return
            weights = self._privileged_teacher_ema_weights
            if weights is None:
                raise RuntimeError("privileged teacher EMA checkpoint has no initialized shadow")
            payload = save_safetensors({key: value.detach().cpu().float() for key, value in sorted(weights.items())})
            state = {
                "version": 1,
                "identity": self._privileged_teacher_ema_identity(args, accelerator, weights),
                "initialized": True,
                "successful_updates": int(self._privileged_teacher_ema_updates),
                "last_successful_step": self._privileged_teacher_ema_last_step,
                "weights_sha256": hashlib.sha256(payload).hexdigest(),
            }
            root = Path(output_dir)
            weights_path = root / weights_name
            state_path = root / state_name
            weights_tmp = weights_path.with_suffix(weights_path.suffix + ".tmp")
            state_tmp = state_path.with_suffix(state_path.suffix + ".tmp")
            weights_tmp.write_bytes(payload)
            state_tmp.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
            os.replace(weights_tmp, weights_path)
            os.replace(state_tmp, state_path)

        def load_state(_models, input_dir):
            decay = float(getattr(args, "h3_teacher_ema_decay", 0.0) or 0.0)
            root = Path(input_dir)
            state_path = root / state_name
            weights_path = root / weights_name
            present = state_path.is_file() or weights_path.is_file()
            if decay == 0:
                if present:
                    raise ValueError("privileged teacher EMA state cannot be loaded with --h3_teacher_ema_decay 0")
                return
            if not state_path.is_file() or not weights_path.is_file():
                raise FileNotFoundError("privileged teacher EMA resume state is incomplete")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            keys = {"version", "identity", "initialized", "successful_updates", "last_successful_step", "weights_sha256"}
            if not isinstance(state, dict) or set(state) != keys or type(state["version"]) is not int or state["version"] != 1:
                raise ValueError("privileged teacher EMA resume state has an incomplete or unsupported schema")
            payload = weights_path.read_bytes()
            if type(state["weights_sha256"]) is not str or hashlib.sha256(payload).hexdigest() != state["weights_sha256"]:
                raise ValueError("privileged teacher EMA shadow digest does not match its receipt")
            restored_raw = load_safetensors(payload)
            if not restored_raw or any(
                value.dtype != torch.float32 or not torch.isfinite(value).all() for value in restored_raw.values()
            ):
                raise ValueError("privileged teacher EMA shadow must contain finite FP32 tensors")
            restored = {key: value.detach().cpu().clone() for key, value in sorted(restored_raw.items())}
            current = self._adapter_snapshot(accelerator, network)
            expected_identity = self._privileged_teacher_ema_identity(args, accelerator, current)
            if not self._strict_json_equal(state["identity"], expected_identity):
                raise ValueError("privileged teacher EMA resume identity does not match this run")
            if self._adapter_snapshot_schema(restored) != self._adapter_snapshot_schema(current):
                raise ValueError("privileged teacher EMA shadow topology does not match the trainable adapter")
            trainable = set(self._privileged_teacher_ema_trainable_keys)
            if any(not torch.equal(restored[key], current[key].cpu()) for key in current if key not in trainable):
                raise ValueError("privileged teacher EMA fixed adapter buffers do not match the trainable adapter")
            updates = state["successful_updates"]
            last_step = state["last_successful_step"]
            if (
                state["initialized"] is not True
                or type(updates) is not int
                or updates < 0
                or (last_step is not None and (type(last_step) is not int or last_step <= 0))
                or (updates == 0) != (last_step is None)
                or (last_step is not None and last_step < updates)
            ):
                raise ValueError("privileged teacher EMA counters are invalid")
            saved_progress = recover_global_step(str(root), strict=True)
            if last_step is not None and last_step > saved_progress:
                raise ValueError("privileged teacher EMA update clock exceeds the checkpoint's saved progress")
            info = self._privileged_teacher_ema_network.load_state_dict(restored, strict=False)
            if info.missing_keys or info.unexpected_keys:
                raise ValueError("privileged teacher EMA shadow tensors do not match the installed teacher")
            self._bind_privileged_teacher_state(restored)
            self._privileged_teacher_ema_updates = updates
            self._privileged_teacher_ema_last_step = last_step
            self._privileged_teacher_ema_state_loaded = True

        accelerator.register_save_state_pre_hook(save_state)
        accelerator.register_load_state_pre_hook(load_state)

    @staticmethod
    def _adapter_parameters(accelerator, network) -> list[tuple[str, torch.nn.Parameter]]:
        unwrapped = accelerator.unwrap_model(network)
        named = getattr(unwrapped, "named_parameters", None)
        if not callable(named):
            return []
        return [(name, parameter) for name, parameter in named() if parameter.requires_grad]

    def _register_adapter_ema_state_hooks(self, accelerator, network) -> None:
        filename = f"h3_adapter_ema-rank{accelerator.process_index}.safetensors"

        def save_state(_models, _weights, output_dir):
            if self._adapter_ema is None:
                return
            metadata = {
                "version": "1",
                "updates": str(self._adapter_ema_updates),
                "last_successful_step": json.dumps(self._adapter_ema_last_step),
            }
            path = Path(output_dir) / filename
            tmp = path.with_suffix(".tmp")
            save_file({k: v.detach().cpu().contiguous() for k, v in self._adapter_ema.items()}, tmp, metadata=metadata)
            os.replace(tmp, path)

        def load_state(_models, input_dir):
            root = Path(input_dir)
            path = root / filename
            legacy = not path.is_file()
            if legacy:
                stem = root.name.removesuffix("-state")
                path = root.with_name(f"{stem}-ema.safetensors")
                if not path.is_file():
                    path = root.with_name(f"{stem}_ema.safetensors")
                if not path.is_file():
                    logger.warning("No adapter EMA state or matching EMA checkpoint for %s. Starting a fresh EMA.", root)
                    self._adapter_ema = None
                    self._adapter_ema_updates = 0
                    self._adapter_ema_last_step = None
                    return

            parameters = dict(self._adapter_parameters(accelerator, network))
            with safe_open(path, framework="pt", device="cpu") as checkpoint:
                metadata = checkpoint.metadata() or {}
                if legacy:
                    position = train_utils.load_resume_metadata(str(root)) or {}
                    step = int(position.get("global_step") or metadata.get("ss_steps") or 0) or None
                    if step is None and (match := re.search(r"-step([0-9]+)$", stem)):
                        step = int(match[1]) or None
                    # The first successful step initializes the shadow without a decay update.
                    updates = max(0, step - 1) if step is not None else 1
                else:
                    if metadata.get("version") != "1":
                        raise ValueError(f"Unsupported adapter EMA state version in {path}")
                    try:
                        updates = int(metadata["updates"])
                        step = json.loads(metadata["last_successful_step"])
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"Invalid adapter EMA counters in {path}") from exc
                    if updates < 0 or (step is not None and (type(step) is not int or step < 1)):
                        raise ValueError(f"Invalid adapter EMA counters in {path}")

                # The native tensor names are the complete trainable parameter schema.
                # Exported adapters may also contain buffers such as LoRA alpha.
                keys = set(checkpoint.keys())
                missing = parameters.keys() - keys
                extra = keys - parameters.keys() if not legacy else set()
                if missing or extra:
                    raise ValueError(f"Adapter EMA key mismatch in {path}: missing={sorted(missing)}, unexpected={sorted(extra)}")
                shadows = {}
                for name, parameter in parameters.items():
                    value = checkpoint.get_tensor(name)
                    if value.shape != parameter.shape:
                        raise ValueError(f"Adapter EMA shape mismatch for {name}: {value.shape} vs {parameter.shape}")
                    shadows[name] = value.to(device=parameter.device, dtype=torch.float32, copy=True)
            self._adapter_ema = shadows
            self._adapter_ema_updates = updates
            self._adapter_ema_last_step = step
            if legacy:
                logger.warning("Adapter EMA state missing. Restored legacy EMA from %s with estimated updates=%d", path, updates)

        accelerator.register_save_state_pre_hook(save_state)
        accelerator.register_load_state_pre_hook(load_state)

    def _update_adapter_ema(self, args, accelerator, network, global_step: int) -> None:
        """Track the trainable parameters' EMA; the save itself rides every checkpoint.

        Called after every optimizer step (the base loop increments its step
        counter afterwards, so the step this update belongs to is ``global_step
        + 1``). The average is kept in fp32 on the parameters' device; LoRA
        parameters are small enough for that.

        The decay ramps with ``min(decay, (1+n)/(10+n))`` over the update count
        ``n``: ``lora_up`` is zero-initialised, so the parameter trajectory
        starts at exactly zero and a flat decay would drag the shadow toward
        that zero for roughly the first ``1 / (1 - decay)`` steps -- every
        ``--h3_validate_ema`` swap and every early checkpoint would then
        evaluate a near-zero adapter.
        """
        decay = float(getattr(args, "h3_adapter_ema_decay", 0.0) or 0.0)
        if decay <= 0 or network is None:
            return
        parameters = self._adapter_parameters(accelerator, network)
        with torch.no_grad():
            if self._adapter_ema is None:
                self._adapter_ema = {name: parameter.detach().float().clone() for name, parameter in parameters}
                self._adapter_ema_updates = 0
            else:
                self._adapter_ema_updates += 1
                effective_decay = min(decay, (1.0 + self._adapter_ema_updates) / (10.0 + self._adapter_ema_updates))
                shadows = [self._adapter_ema[name] for name, _ in parameters]
                values = [parameter.detach().float() for _, parameter in parameters]
                if shadows:
                    torch._foreach_mul_(shadows, effective_decay)
                    torch._foreach_add_(shadows, values, alpha=1.0 - effective_decay)
            self._adapter_ema_last_step = global_step + 1

    @contextmanager
    def _adapter_ema_weights(self, accelerator, network):
        """Swap the EMA into the trainable parameters for the duration of the block."""
        if self._adapter_ema is None or network is None:
            yield False
            return
        parameters = self._adapter_parameters(accelerator, network)
        backup = {}
        with torch.no_grad():
            for name, parameter in parameters:
                backup[name] = parameter.detach().clone()
                parameter.copy_(self._adapter_ema[name].to(dtype=parameter.dtype))
        try:
            yield True
        finally:
            with torch.no_grad():
                for name, parameter in parameters:
                    parameter.copy_(backup[name])

    def on_post_save(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        network,
        transformer,
        ckpt_name: str,
        save_dtype,
        metadata: dict,
        force_sync_upload: bool,
    ) -> None:
        """Write the adapter EMA beside every checkpoint that gets saved.

        Step-scheduled and epoch-scheduled saves alike arrive here, so an
        epoch-checkpointing run no longer tracks an EMA that is never written
        to disk. ``metadata`` already carries the checkpoint's own
        ``ss_steps``/``ss_epoch``.
        """
        decay = float(getattr(args, "h3_adapter_ema_decay", 0.0) or 0.0)
        if decay <= 0 or self._adapter_ema is None or network is None:
            return
        if not accelerator.is_main_process:
            return
        self._save_adapter_ema(args, accelerator, network, ckpt_name, metadata)

    def _save_adapter_ema(self, args, accelerator, network, ckpt_name: str, metadata: dict) -> None:
        unwrapped = accelerator.unwrap_model(network)
        save_weights = getattr(unwrapped, "save_weights", None)
        if not callable(save_weights):
            logger.warning("--h3_adapter_ema_decay: the network has no save_weights(); the EMA is kept but not saved")
            return
        os.makedirs(args.output_dir, exist_ok=True)
        stem = os.path.splitext(ckpt_name)[0]
        path = os.path.join(args.output_dir, f"{stem}-ema.safetensors")
        dtype = model_utils.str_to_dtype(getattr(args, "save_precision", None), torch.bfloat16)
        ema_metadata = dict(metadata)
        ema_metadata["ss_h3_adapter_ema"] = "True"
        with self._adapter_ema_weights(accelerator, network):
            save_weights(path, dtype, ema_metadata)
        logger.info("saved adapter EMA: %s", path)

    def on_transformer_loaded(self, args, accelerator, transformer) -> None:
        transformer.set_gradient_checkpointing_blocks(args.h3_gradient_checkpointing_blocks)
        set_swapped = getattr(transformer, "set_gradient_checkpointing_swapped", None)
        if callable(set_swapped):
            set_swapped(getattr(args, "h3_gradient_checkpointing_swapped", False))
        transformer.set_activation_cpu_offload_pin_memory(args.h3_gradient_checkpointing_cpu_offload_pin_memory)
        transformer.set_attention_cache_blocks(getattr(args, "h3_attention_cache_blocks", 0))
        if getattr(args, "h3_linear_cache_blocks", 0):
            transformer.set_linear_cache(
                args.h3_linear_cache_blocks,
                mode=getattr(args, "h3_linear_cache_mode", "ffn_out"),
                max_ram_gib=float(getattr(args, "h3_linear_cache_max_ram_gib", 0.0) or 0.0),
            )
        checkpoint_keep = getattr(args, "h3_checkpoint_keep", "none")
        if checkpoint_keep != "none":
            transformer.set_checkpoint_keep(checkpoint_keep)
        if getattr(args, "h3_sparse_router", None) is not None:
            state = torch.load(args.h3_sparse_router, map_location="cpu", weights_only=True)
            query_projection = state.get("query_layer_projection")
            key_projection = state.get("key_layer_projection")
            if query_projection is None or key_projection is None or query_projection.ndim != 3:
                raise ValueError("H3 sparse router checkpoint lacks layer-specific query/key projections")
            if key_projection.shape != query_projection.shape:
                raise ValueError("H3 sparse router query/key projection shapes differ")
            num_layers, summary_dim, index_dim = query_projection.shape
            config = getattr(transformer, "config", None)
            head_dim = getattr(config, "attention_head_dim", None)
            if num_layers != len(transformer.blocks):
                raise ValueError(f"H3 sparse router has {num_layers} layers; model has {len(transformer.blocks)}")
            if head_dim is None or summary_dim % head_dim:
                raise ValueError("H3 sparse router summary dimension is incompatible with the transformer")
            with torch.random.fork_rng(devices=[]):
                router = H3UniversalSparseRouter(
                    num_layers=num_layers,
                    num_heads=config.num_attention_heads,
                    head_dim=head_dim,
                    index_dim=index_dim,
                    block_size=128,
                    layer_specific_projections=True,
                    summary_subblocks=summary_dim // head_dim,
                )
            missing, unexpected = router.load_state_dict(state, strict=False)
            legacy_gate_keys = {
                "reference_mass_feature_weight",
                "reference_mass_feature_bias",
                "reference_mass_feature_mean",
                "reference_mass_feature_scale",
            }
            unexpected = [key for key in unexpected if key not in legacy_gate_keys]
            if missing or unexpected:
                raise ValueError(f"H3 sparse router checkpoint is incompatible: missing={missing}, unexpected={unexpected}")
            sparse_config = H3ReferenceSparseConfig(
                router_block_size=128,
                topk_blocks=args.h3_sparse_exact_blocks,
                temporal_radius=args.h3_sparse_temporal_radius,
                layer_ranges=((0, len(transformer.blocks)),),
                data_path=args.h3_sparse_data_path,
            )
            transformer.enable_reference_sparse_attention(sparse_config, router)
            self._sparse_teacher_base_config = sparse_config
            logger.info(
                "Enabled H3 sparse reference attention: exact_blocks=%d radius=%d data_path=%s",
                args.h3_sparse_exact_blocks,
                args.h3_sparse_temporal_radius,
                args.h3_sparse_data_path,
            )
        fraction = getattr(args, "h3_block_sparse_kv_fraction", 0.0)
        threshold = getattr(args, "h3_block_sparse_threshold", 0.0)
        miowtion_predictor = getattr(args, "h3_miowtion_predictor", None)
        if miowtion_predictor:
            from musubi_tuner.minimax_h3.miowtion_predictor import load_miowtion_bundle

            # Predictor weights are frozen and only one layer is used at a
            # time. Keep the bundle on CPU; each score call stages its current
            # layer projections to avoid about 600 MiB of persistent CUDA use.
            bundle = load_miowtion_bundle(miowtion_predictor, device="cpu")
            set_miowtion = getattr(transformer, "set_miowtion_sparse_attention", None)
            if not callable(set_miowtion):
                raise RuntimeError("this MiniMax H3 transformer does not support Miowtion sparse attention")
            set_miowtion(
                bundle,
                start_block=getattr(args, "h3_block_sparse_start_block", 0),
                keep_fraction=fraction,
            )
            logger.info(
                "loaded frozen Miowtion predictor %s with %d geometry plan(s); keep fraction %.4f, start block %d",
                miowtion_predictor,
                len(bundle.plans),
                fraction,
                getattr(args, "h3_block_sparse_start_block", 0),
            )
        set_block_sparse = getattr(transformer, "set_block_sparse_attention", None)
        if not miowtion_predictor and (fraction > 0 or threshold > 0) and callable(set_block_sparse):
            from musubi_tuner.minimax_h3.block_sparse_attention import BlockSparseConfig

            set_block_sparse(
                BlockSparseConfig(
                    kv_fraction=fraction if fraction > 0 else 1.0,
                    threshold=threshold if threshold > 0 else None,
                    block_shape=_parse_block_sparse_block_shape(getattr(args, "h3_block_sparse_block_shape", None)),
                ),
                start_block=getattr(args, "h3_block_sparse_start_block", 0),
            )
        set_int8_attention_mode = getattr(transformer, "set_int8_attention_mode", None)
        if callable(set_int8_attention_mode):
            set_int8_attention_mode(getattr(args, "h3_int8_attention", "off"))
        if args.h3_reusable_activation_offload:
            growth_mib = getattr(args, "h3_activation_offload_growth_mib", 0)
            if growth_mib:
                transformer.enable_reusable_activation_offload(growth_mib=growth_mib)
            else:
                transformer.enable_reusable_activation_offload()
            offload_dtype = getattr(args, "gradient_checkpointing_cpu_offload_dtype", "none")
            if offload_dtype != "none":
                transformer.reusable_activation_offloader.set_offload_dtype(offload_dtype)
        from musubi_tuner.minimax_h3.triton_kernels import HAS_TRITON

        fused_qk_rope = args.h3_fused_qk_norm_rope
        if fused_qk_rope is None:
            fused_qk_rope = HAS_TRITON
        if fused_qk_rope:
            transformer.enable_fused_qk_norm_rope()
            if args.compile:
                logger.info(
                    "--h3_fused_qk_norm_rope requested with --compile: compiled blocks use Inductor fusion; "
                    "the explicit Triton kernel remains active for eager calls"
                )
        fused_indexed_adaln = getattr(args, "h3_fused_indexed_adaln", None)
        if fused_indexed_adaln is None:
            fused_indexed_adaln = HAS_TRITON
        enable_fused_indexed_adaln = getattr(transformer, "enable_fused_indexed_adaln", None)
        if fused_indexed_adaln and callable(enable_fused_indexed_adaln):
            enable_fused_indexed_adaln()
            if args.compile:
                logger.warning("--h3_fused_indexed_adaln falls back to the Inductor path inside compiled blocks")
        fused_swiglu = getattr(args, "h3_fused_swiglu", None)
        if fused_swiglu is None:
            fused_swiglu = HAS_TRITON
        enable_fused_swiglu = getattr(transformer, "enable_fused_swiglu", None)
        if fused_swiglu and callable(enable_fused_swiglu):
            enable_fused_swiglu()
            if args.compile:
                logger.warning("--h3_fused_swiglu falls back to the Inductor path inside compiled blocks")
        if getattr(args, "h3_fused_elementwise", False):
            transformer.enable_fused_elementwise()
        set_swiglu_chunk_rows = getattr(transformer, "set_swiglu_chunk_rows", None)
        if callable(set_swiglu_chunk_rows):
            set_swiglu_chunk_rows(getattr(args, "h3_swiglu_chunk_rows", 0))
        if getattr(args, "h3_convrot_int8_fused_bf16_dequant", False):
            from musubi_tuner.modules.convrot_int8_utils import enable_convrot_int8_fused_bf16_dequant

            enabled = enable_convrot_int8_fused_bf16_dequant(transformer)
            if enabled == 0:
                raise RuntimeError("--h3_convrot_int8_fused_bf16_dequant found no ConvRot INT8 Linear layers")
        if args.h3_convrot_int8_lora_fused:
            from musubi_tuner.modules.convrot_int8_utils import enable_convrot_int8_lora_fusion

            enabled = enable_convrot_int8_lora_fusion(transformer)
            if enabled == 0:
                raise RuntimeError("--h3_convrot_int8_lora_fused found no ConvRot INT8 Linear layers")

        if getattr(args, "h3_repair_reference", None) == "caption":
            self._register_caption_repair_state_hooks(args, accelerator)
        if getattr(args, "h3_repair_reference", None) is not None:
            self._register_repair_preservation_state_hooks(args, accelerator)

        sampler_state_path = "h3_timestep_sampler.json"

        def restore_decision_rng(saved):
            if saved is None:
                return None
            version, internal, gaussian = saved
            generator = random.Random()
            generator.setstate((version, tuple(internal), gaussian))
            return generator

        def save_sampler_state(_models, _weights, output_dir):
            if accelerator.is_main_process:
                state = {
                    "num_timestep_buckets": self.num_timestep_buckets,
                    "timestep_range_pool": self.timestep_range_pool,
                }
                # Both decision streams are synchronized across ranks.
                if self._cfg_consistency_probability_generator is not None:
                    state["cfg_consistency_rng"] = self._cfg_consistency_probability_generator.getstate()
                if self._audio_preservation_probability_generator is not None:
                    state["audio_preservation_rng"] = self._audio_preservation_probability_generator.getstate()
                (Path(output_dir) / sampler_state_path).write_text(json.dumps(state), encoding="utf-8")

        def load_sampler_state(_models, input_dir):
            path = Path(input_dir) / sampler_state_path
            if not path.exists():
                # Older checkpoints did not save the partially consumed pool.
                # Starting a fresh cycle is safe, but cannot exactly reproduce
                # the pre-resume bucket ordering.
                self.timestep_range_pool = []
                return
            state = json.loads(path.read_text(encoding="utf-8"))
            if state.get("num_timestep_buckets") != self.num_timestep_buckets:
                raise ValueError("saved H3 timestep sampler state does not match --num_timestep_buckets")
            pool = state.get("timestep_range_pool")
            if not isinstance(pool, list) or any(not isinstance(item, list) or len(item) != 2 for item in pool):
                raise ValueError(f"invalid H3 timestep sampler state: {path}")
            self.timestep_range_pool = [(float(lower), float(upper)) for lower, upper in pool]
            self._cfg_consistency_probability_generator = restore_decision_rng(state.get("cfg_consistency_rng"))
            self._audio_preservation_probability_generator = restore_decision_rng(state.get("audio_preservation_rng"))

        accelerator.register_save_state_pre_hook(save_sampler_state)
        accelerator.register_load_state_pre_hook(load_sampler_state)
        if self._crepa_config is None:
            return
        config = getattr(transformer, "config", None)
        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None:
            raise TypeError("MiniMax H3 CREPA requires transformer.config.hidden_size")
        self._crepa = H3CREPA(hidden_size, self._crepa_config)
        self._crepa.install(transformer)
        object.__setattr__(transformer, "_h3_crepa_controller", self._crepa)

        def save_crepa_state(_models, _weights, output_dir):
            if accelerator.is_main_process:
                self._crepa.save_state(output_dir)

        def load_crepa_state(_models, input_dir):
            if not self._crepa.load_state(input_dir):
                raise FileNotFoundError(f"CREPA resume state is missing: {Path(input_dir) / 'h3_crepa.safetensors'}")

        accelerator.register_save_state_pre_hook(save_crepa_state)
        accelerator.register_load_state_pre_hook(load_crepa_state)

    def _install_frozen_lora(self, path, multiplier, accelerator, transformer, label: str):
        """Load ``path`` as a live, frozen LoRA network applied on top of the trainable one.

        Shared by ``--h3_overlay_weights`` and ``--h3_two_teacher_weights``; see
        :meth:`install_overlay_weights` for why the correction stays a separate
        live module instead of being merged.
        """
        weights_sd = self.load_network_weights(path, "musubi_tuner.networks.lora_minimax_h3")
        return self._frozen_lora_from_weights(weights_sd, multiplier, accelerator, transformer, label, str(path))

    def _frozen_lora_from_weights(
        self, weights_sd, multiplier, accelerator, transformer, label: str, source: str, *, attach: bool = True
    ):
        """Attach ``weights_sd`` as a live, frozen LoRA on top of the trainable one.

        Split out of :meth:`_install_frozen_lora` so the curriculum can build a
        teacher from the student's own weights without a checkpoint round-trip;
        ``snapshot_weights`` produces exactly the key convention a saved adapter
        has, so both callers hand this the same shape.
        """
        from musubi_tuner.networks import lora_minimax_h3

        path = source
        network = lora_minimax_h3.create_arch_network_from_weights(
            multiplier,
            weights_sd,
            unet=transformer,
            for_inference=False,
        )
        matched = {lora.lora_name for lora in network.text_encoder_loras + network.unet_loras}
        unmatched = sorted({key.split(".")[0] for key in weights_sd if "." in key} - matched)
        if unmatched:
            raise ValueError(
                f"{path}: {len(unmatched)} of {len(weights_sd)} tensors have no matching module and would be applied "
                "to nothing; a live overlay is never partially applied. Its key convention is probably not the one "
                f"this project expects (`lora_unet_<module_path_with_underscores>.lora_down.weight`), e.g. "
                f"{', '.join(unmatched[:3])}"
            )
        expected = {}
        for lora in network.text_encoder_loras + network.unet_loras:
            expected.update(
                {
                    f"{lora.lora_name}.{key}": value
                    for key, value in lora.state_dict().items()
                    if key == "alpha" or key.startswith(("lora_down.", "lora_up.", "lokr_", "hada_"))
                }
            )
        missing = sorted(set(expected) - set(weights_sd))
        unexpected = sorted(set(weights_sd) - set(expected))
        mismatched = sorted(
            key for key in set(expected) & set(weights_sd) if tuple(expected[key].shape) != tuple(weights_sd[key].shape)
        )
        if missing or unexpected or mismatched:
            raise ValueError(
                f"{path}: {label} LoRA tensor inventory is invalid; missing={missing[:3]}, "
                f"unexpected={unexpected[:3]}, shape_mismatch={mismatched[:3]}"
            )
        for lora in network.text_encoder_loras + network.unet_loras:
            prefix = lora.lora_name + "."
            local = {key[len(prefix) :]: value for key, value in weights_sd.items() if key.startswith(prefix)}
            info = lora.load_state_dict(local, False)
            missing_local = [key for key in info.missing_keys if not key.startswith("org_module.")]
            if missing_local or info.unexpected_keys:
                raise ValueError(
                    f"{path}: {label} LoRA failed validated loading; missing={missing_local[:3]}, "
                    f"unexpected={info.unexpected_keys[:3]}"
                )
        # fp32 matches the trainable network, which stays fp32 and relies on
        # autocast for the matmul dtype, so both deltas are computed alike.
        for lora in network.text_encoder_loras + network.unet_loras:
            if hasattr(lora, "lokr_w1") or hasattr(lora, "hada_w1_a"):
                # The base Linear is still a child until apply_to. Move only adapter factors.
                for parameter in lora.parameters(recurse=False):
                    parameter.data = parameter.data.to(device=accelerator.device, dtype=torch.float32)
            else:
                lora.lora_down.to(device=accelerator.device, dtype=torch.float32)
                lora.lora_up.to(device=accelerator.device, dtype=torch.float32)
            lora.alpha = lora.alpha.to(device=accelerator.device, dtype=torch.float32)
            lora.requires_grad_(False)
            lora.eval()
        if attach:
            network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
            network.requires_grad_(False)
            network.eval()
        ranks = sorted({int(lora.lora_dim) for lora in network.unet_loras})
        alphas = sorted({float(lora.alpha.item()) for lora in network.unet_loras})
        accelerator.print(
            f"MiniMax H3 live {label} from {path}: {len(network.unet_loras)} module(s) matched, "
            f"rank={ranks if len(ranks) > 1 else ranks[0]}, alpha={alphas if len(alphas) > 1 else alphas[0]}, "
            f"multiplier={multiplier}; frozen, never merged, excluded from checkpoints"
        )
        return network

    def snapshot_teacher(self, args, accelerator, network, transformer, global_step: int) -> bool:
        """Freeze the student as the two-teacher teacher once the curriculum says so.

        Called from the post-optimizer hook, where ``global_step`` is still the
        index of the step that just finished, so the snapshot lands after
        ``--h3_two_teacher_snapshot_step`` completed updates. Idempotent: the
        teacher is installed once and its presence is what switches the phase, so
        no step counter has to agree with the loss function about the boundary.
        """
        if not _two_teacher_curriculum(args) or self._teacher_network is not None or network is None:
            return False
        boundary = int(args.h3_two_teacher_snapshot_step)
        # max_train_steps is recomputed from --max_train_epochs after the arguments
        # were validated, so the only place the boundary can be checked against the
        # length the run will actually have is here, on the first update.
        total = int(getattr(args, "max_train_steps", 0) or 0)
        if total and boundary >= total:
            raise ValueError(f"--h3_two_teacher_snapshot_step {boundary} leaves no routing phase: this run is {total} steps")
        if int(global_step) + 1 < boundary:
            return False
        if int(global_step) + 1 > boundary:
            # The phase is carried by the teacher's existence and the teacher is not
            # checkpointed, so a resume past the boundary would snapshot the student
            # again, at the resumed step, against a different target than the run it
            # continues. Refuse rather than train something else under the same name.
            raise ValueError(
                f"--h3_two_teacher_snapshot_step {boundary} was already passed by this resumed run (now at step "
                f"{int(global_step) + 1}) and the frozen teacher is not part of a checkpoint. Resume the routing "
                "phase as the two-command form instead: pass the boundary checkpoint as --h3_two_teacher_weights "
                "and drop --h3_two_teacher_snapshot_step"
            )
        unwrapped = accelerator.unwrap_model(network)
        snapshot = getattr(unwrapped, "snapshot_weights", None)
        if not callable(snapshot):
            raise TypeError("--h3_two_teacher_snapshot_step requires a network with snapshot_weights()")
        weights_sd = {key: value.to(device="cpu", dtype=torch.float32) for key, value in snapshot(torch.float32).items()}
        # The teacher is what the rest of the run is fitted to, so it is written out
        # rather than kept only in memory: it makes the boundary auditable, and a
        # boundary that turns out wrong can be retried as the two-command form
        # against this file or against any acquisition checkpoint, without
        # repeating the acquisition phase.
        teacher_name = f"{args.output_name or 'h3'}-teacher-step{int(global_step) + 1:08d}.safetensors"
        try:
            from musubi_tuner.utils import async_save

            teacher_path = os.path.join(args.output_dir, teacher_name)
            async_save.write_state_dict_file(weights_sd, teacher_path, None)
            written = teacher_path
        except Exception as error:  # a failed side-effect must not lose the run
            logger.warning(f"MiniMax H3 two-teacher curriculum: could not write {teacher_name}: {error}")
            written = "memory only"
        accelerator.print(
            f"MiniMax H3 two-teacher curriculum: acquisition phase ended at step {int(global_step) + 1}; "
            f"the adapter is now frozen as the teacher ({written}) and the objective switches to routing"
        )
        teacher = self._frozen_lora_from_weights(
            weights_sd,
            float(getattr(args, "h3_two_teacher_multiplier", 1.0)),
            accelerator,
            transformer,
            "two-teacher snapshot",
            f"student snapshot at step {int(global_step) + 1}",
        )
        teacher.set_enabled(False)
        self._teacher_network = teacher
        return True

    def install_teacher_weights(self, args, accelerator, transformer):
        """Attach ``--h3_two_teacher_weights`` as a frozen teacher, left DISABLED.

        Unlike the overlay, this network is not part of the model the adapter is
        trained inside: it is switched on for the concept teacher's forward alone
        and off everywhere else, so no other objective sees it.
        """
        path = getattr(args, "h3_two_teacher_weights", None)
        if not path:
            return None
        teacher = self._install_frozen_lora(
            path, float(getattr(args, "h3_two_teacher_multiplier", 1.0)), accelerator, transformer, "two-teacher teacher"
        )
        teacher.set_enabled(False)
        self._teacher_network = teacher
        return teacher

    def install_overlay_weights(self, args, accelerator, transformer):
        """Attach ``--h3_overlay_weights`` as a live, frozen LoRA overlay.

        The overlay is a second :class:`LoRANetwork` applied on top of the
        trainable one. Nothing is written into the transformer's weights, which
        is the entire point: a ConvRot INT8 base cannot absorb a LoRA without a
        dequantize/requantize round trip, so the correction has to stay a
        separate live module. Because ``LoRAModule.apply_to`` chains onto
        whatever forward it finds, applying the overlay *after* the trainable
        network leaves the trainable modules innermost, so they keep the fused
        ConvRot INT8 LoRA path when it is enabled, and the two deltas simply
        add.

        Ownership follows from the object graph rather than from bookkeeping:
        the overlay is not a submodule of the trainable network, is not handed
        to the optimizer, and is not passed to the accelerator, so it cannot
        reach a checkpoint, a saved ``state_dict`` or a gradient. Likewise the
        base-preservation branch toggles ``set_enabled`` on the trainable
        network alone, which leaves the overlay active on the reference forward:
        the preserved field is base+overlay, the field the adapter is actually
        being trained inside.
        """
        path = getattr(args, "h3_overlay_weights", None)
        if not path:
            return None
        multiplier = float(getattr(args, "h3_overlay_weights_multiplier", 1.0))
        if self._reamplify_schedule is not None:
            resolved = Path(path).expanduser().resolve()
            payload = resolved.read_bytes()
            weights = load_safetensors(payload)
            installed_identity = {
                "path": os.path.normcase(str(resolved)),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "multiplier": multiplier,
                "schema": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(weights.items())},
            }
            if not self._strict_json_equal(installed_identity, self._reamplify_overlay_identity_bound):
                raise ValueError("reamplification overlay changed before it was installed")
            normalized = self.convert_weight_keys(weights, "musubi_tuner.networks.lora_minimax_h3")
            overlay = self._frozen_lora_from_weights(normalized, multiplier, accelerator, transformer, "overlay", str(resolved))
        else:
            overlay = self._install_frozen_lora(path, multiplier, accelerator, transformer, "overlay")
        self._overlay_network = overlay
        return overlay

    def _preview_overlay_disabled(self):
        """Temporarily remove only the frozen overlay from sample generation."""
        return self._overlay_disabled(self._overlay_training_only)

    @contextmanager
    def _overlay_disabled(self, active: bool):
        """Temporarily remove only the frozen overlay; the trainable network keeps its state."""
        overlay = self._overlay_network
        if not active or overlay is None:
            yield
            return
        modules = list(getattr(overlay, "text_encoder_loras", ())) + list(getattr(overlay, "unet_loras", ()))
        if modules:
            enabled = [bool(getattr(module, "enabled", True)) for module in modules]
            overlay.set_enabled(False)
            try:
                yield
            finally:
                # Restore every module independently: is_enabled() deliberately
                # collapses a mixed state and cannot reproduce it exactly.
                for module, prior in zip(modules, enabled):
                    module.enabled = prior
            return
        is_enabled = getattr(overlay, "is_enabled", None)
        prior = bool(is_enabled()) if callable(is_enabled) else True
        overlay.set_enabled(False)
        try:
            yield
        finally:
            overlay.set_enabled(prior)

    @contextmanager
    def _overlay_enabled(self, enabled: bool):
        """Force the frozen overlay to one state and restore its exact prior state."""
        overlay = self._overlay_network
        if overlay is None:
            yield
            return
        modules = list(getattr(overlay, "text_encoder_loras", ())) + list(getattr(overlay, "unet_loras", ()))
        if modules:
            prior = [bool(getattr(module, "enabled", True)) for module in modules]
            overlay.set_enabled(enabled)
            try:
                yield
            finally:
                for module, state in zip(modules, prior):
                    module.enabled = state
            return
        is_enabled = getattr(overlay, "is_enabled", None)
        prior = bool(is_enabled()) if callable(is_enabled) else True
        overlay.set_enabled(enabled)
        try:
            yield
        finally:
            overlay.set_enabled(prior)

    @contextmanager
    def _runtime_base_enabled(self, enabled: bool):
        """Force every runtime-attached base adapter to one state, then restore it."""
        saved: list[tuple[object, list[bool] | bool]] = []
        try:
            for network in self._runtime_base_networks:
                modules = list(getattr(network, "text_encoder_loras", ())) + list(getattr(network, "unet_loras", ()))
                if modules:
                    prior: list[bool] | bool = [bool(getattr(module, "enabled", True)) for module in modules]
                else:
                    is_enabled = getattr(network, "is_enabled", None)
                    prior = bool(is_enabled()) if callable(is_enabled) else True
                saved.append((network, prior))
                network.set_enabled(enabled)
            yield
        finally:
            for network, prior in reversed(saved):
                if isinstance(prior, list):
                    modules = list(getattr(network, "text_encoder_loras", ())) + list(getattr(network, "unet_loras", ()))
                    for module, state in zip(modules, prior):
                        module.enabled = state
                else:
                    network.set_enabled(prior)

    def _runtime_base_public_identity(self) -> list[dict[str, object]]:
        return [dict(spec["identity"]) for spec in self._runtime_base_specs]

    def _normalize_runtime_base_weights(self, raw_weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        normalized = self.convert_weight_keys(raw_weights, "musubi_tuner.networks.lora_minimax_h3")
        normalized = {
            key: (
                value.squeeze(3).squeeze(2)
                if key.endswith((".lora_down.weight", ".lora_up.weight")) and value.ndim == 4 and tuple(value.shape[-2:]) == (1, 1)
                else value
            )
            for key, value in normalized.items()
        }
        for key, value in tuple(normalized.items()):
            if not key.endswith(".lora_down.weight"):
                continue
            prefix = key[: -len(".lora_down.weight")]
            alpha_key = prefix + ".alpha"
            if alpha_key not in normalized:
                normalized[alpha_key] = torch.tensor(float(value.shape[0]), dtype=torch.float32)
        # The stock LoRA constructor treats alpha=0 as an omitted alpha and
        # substitutes rank. Runtime attachment defines explicit zero as a zero
        # delta; absent alpha still takes the constructor's rank default.
        for key, value in tuple(normalized.items()):
            if key.endswith(".alpha") and value.numel() == 1 and float(value) == 0.0:
                up_key = key[: -len(".alpha")] + ".lora_up.weight"
                if up_key in normalized:
                    normalized[up_key] = torch.zeros_like(normalized[up_key])
        return normalized

    def install_runtime_base_weights(self, args, accelerator, transformer) -> None:
        if not getattr(args, "h3_base_weights_runtime_attach", False):
            return
        if self._runtime_base_networks:
            raise RuntimeError("H3 runtime base adapters were already installed")
        devices = [accelerator.device] if accelerator.device.type == "cuda" else []
        prepared = []
        try:
            for index, spec in enumerate(self._runtime_base_specs):
                with torch.random.fork_rng(devices=devices):
                    frozen = self._frozen_lora_from_weights(
                        spec["weights"],
                        spec["identity"]["multiplier"],
                        accelerator,
                        transformer,
                        f"runtime base adapter {index}",
                        spec["identity"]["path"],
                        attach=False,
                    )
                prepared.append(frozen)
            original_forwards = [
                (lora.org_module, lora.org_module.forward)
                for frozen in prepared
                for lora in frozen.text_encoder_loras + frozen.unet_loras
            ]
            for frozen in prepared:
                frozen.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
                frozen.requires_grad_(False)
                frozen.eval()
                frozen.set_enabled(True)
        except Exception:
            for module, forward in locals().get("original_forwards", []):
                module.forward = forward
            for frozen in prepared:
                frozen.set_enabled(False)
            raise
        self._runtime_base_networks = prepared

    def _register_runtime_base_state_hooks(self, args, accelerator) -> None:
        state_name = f"h3_runtime_base_adapters-rank{accelerator.process_index}.json"
        active = bool(getattr(args, "h3_base_weights_runtime_attach", False))
        configuration = {
            "dit": None if getattr(args, "dit", None) is None else os.path.normcase(str(Path(args.dit).expanduser().resolve())),
            "training_mode": str(getattr(args, "h3_training_mode", "")),
            "mixed_precision": str(getattr(args, "mixed_precision", "no")),
            "dit_dtype": None if getattr(args, "dit_dtype", None) is None else str(args.dit_dtype),
            "fp8_base": bool(getattr(args, "fp8_base", False)),
            "fp8_scaled": bool(getattr(args, "fp8_scaled", False)),
            "convrot_int8": bool(getattr(args, "h3_convrot_int8", False)),
        }
        if getattr(args, "h3_frozen_nvfp4", False):
            configuration["h3_frozen_nvfp4"] = True

        def identity():
            current = []
            for spec in self._runtime_base_specs:
                path = Path(spec["identity"]["path"])
                payload = path.read_bytes()
                weights = load_safetensors(payload)
                schema = {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(weights.items())}
                item = dict(spec["identity"])
                item.update(sha256=hashlib.sha256(payload).hexdigest(), schema=schema)
                current.append(item)
            return {
                "version": 1,
                "process_index": int(accelerator.process_index),
                "num_processes": int(accelerator.num_processes),
                "configuration": configuration,
                "adapters": current,
            }

        expected = (
            {
                "version": 1,
                "process_index": int(accelerator.process_index),
                "num_processes": int(accelerator.num_processes),
                "configuration": configuration,
                "adapters": self._runtime_base_public_identity(),
            }
            if active
            else None
        )
        if active and not self._strict_json_equal(identity(), expected):
            raise ValueError("runtime base-adapter inputs changed between model loading and attachment")

        def save_state(_models, _weights, output_dir):
            path = Path(output_dir) / state_name
            if not active:
                if path.exists():
                    raise ValueError("runtime base-adapter state exists although runtime attachment is disabled")
                return
            current = identity()
            if not self._strict_json_equal(current, expected):
                raise ValueError("runtime base-adapter inputs changed before checkpoint save")
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(current, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
            os.replace(temporary, path)

        def load_state(_models, input_dir):
            path = Path(input_dir) / state_name
            if not active:
                if path.exists():
                    raise ValueError("checkpoint contains runtime base adapters but this run disabled them")
                return
            if not path.is_file():
                raise ValueError("checkpoint is missing runtime base-adapter state")
            state = json.loads(path.read_text(encoding="utf-8"))
            current = identity()
            if not self._strict_json_equal(state, expected) or not self._strict_json_equal(current, expected):
                raise ValueError("runtime base-adapter checkpoint identity does not match this run")

        accelerator.register_save_state_pre_hook(save_state)
        accelerator.register_load_state_pre_hook(load_state)

    def extra_trainable_params(self, args, accelerator, network, transformer, trainable_params):
        self._adapter_network = network  # Sampling can precede the first training batch.
        if args is not None and (
            args.h3_base_preservation_loss_weight > 0
            or args.h3_dop_loss_weight > 0
            or float(getattr(args, "h3_sparse_teacher_loss_weight", 0.0) or 0.0) > 0
            or float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0) > 0
        ):
            if network is None:
                raise ValueError("H3 auxiliary losses require a trainable network")
            set_enabled = getattr(accelerator.unwrap_model(network), "set_enabled", None)
            if not callable(set_enabled):
                raise TypeError("H3 auxiliary losses require a network with set_enabled()")
        if args is not None:
            self.install_overlay_weights(args, accelerator, transformer)
            self.install_runtime_base_weights(args, accelerator, transformer)
            self._register_runtime_base_state_hooks(args, accelerator)
            self.install_teacher_weights(args, accelerator, transformer)
            if getattr(args, "h3_adapter_ema_decay", 0.0) and network is not None:
                self._register_adapter_ema_state_hooks(accelerator, network)
            if self._reamplify_schedule is not None:
                self._register_reamplify_state_hooks(args, accelerator, transformer, network)
            if getattr(args, "h3_rollout_supervision", False):
                self._register_rollout_inactive_state_hooks(args, accelerator)
                self._register_privileged_teacher_ema_state_hooks(args, accelerator, transformer, network)
            refiner_lr_scale = float(getattr(args, "h3_token_refiner_lr_scale", 1.0))
            lora_lr_multipliers = str(getattr(args, "h3_lora_lr_multipliers", "") or "").strip()
            base_group_template = (
                {k: v for k, v in trainable_params[0].items() if k != "params"}
                if trainable_params and isinstance(trainable_params[0], dict)
                else {"lr": float(getattr(args, "learning_rate", 0.0) or 0.0)}
            )
            lr_groups_split = False
            if lora_lr_multipliers and refiner_lr_scale != 1.0:
                raise ValueError("--h3_lora_lr_multipliers cannot be combined with --h3_token_refiner_lr_scale != 1.0")
            if refiner_lr_scale != 1.0:
                unwrapped_net = accelerator.unwrap_model(network) if network is not None else None
                trainable_params = _apply_token_refiner_lr_scale(
                    trainable_params,
                    unwrapped_net,
                    refiner_lr_scale,
                    float(getattr(args, "learning_rate", 0.0) or 0.0),
                )
                lr_groups_split = True
            elif lora_lr_multipliers:
                unwrapped_net = accelerator.unwrap_model(network) if network is not None else None
                trainable_params = _apply_lora_lr_multipliers(
                    trainable_params,
                    unwrapped_net,
                    lora_lr_multipliers,
                    float(getattr(args, "learning_rate", 0.0) or 0.0),
                )
                lr_groups_split = True
        else:
            base_group_template = (
                {k: v for k, v in trainable_params[0].items() if k != "params"}
                if trainable_params and isinstance(trainable_params[0], dict)
                else {}
            )
            lr_groups_split = False
        del args, network, transformer
        if self._crepa is None:
            return trainable_params
        self._crepa.projector.to(device=accelerator.device, dtype=torch.float32)
        if not trainable_params or not isinstance(trainable_params[0], dict) or "params" not in trainable_params[0]:
            raise TypeError("MiniMax H3 CREPA requires the network optimizer parameters to use named parameter groups")
        groups = [dict(group) for group in trainable_params]
        if lr_groups_split:
            crepa_group = dict(base_group_template)
            crepa_group["params"] = list(self._crepa.projector.parameters())
            groups.append(crepa_group)
        else:
            groups[0]["params"] = [*groups[0]["params"], *self._crepa.projector.parameters()]
        return groups

    def extra_gradient_params(self) -> list[torch.nn.Parameter]:
        return [] if self._crepa is None else list(self._crepa.projector.parameters())

    def process_sample_prompts(self, args: argparse.Namespace, accelerator: Accelerator, sample_prompts: str):
        prompts = load_prompts(sample_prompts)
        logger.info("Encoding %d MiniMax H3 sampling prompt(s)", len(prompts))
        encoder = create_conditioning_encoder(
            text_encoder=Path(args.text_encoder),
            tokenizer=Path(args.tokenizer),
            task="ref2va" if args.h3_training_mode in ("ref2va", "ref2va_omni") else "fl2va",
            device=str(accelerator.device),
            dtype="bfloat16",
            quantization=args.text_encoder_quantization,
            blocks_to_stream=args.h3_text_encoder_blocks_to_stream,
            nvfp4_scaled_mm=args.h3_nvfp4_scaled_mm,
            text_visual_max_pixels=args.h3_text_visual_max_pixels,
        )
        reference_route = getattr(args, "h3_reference_route", "dual")
        keep_dit = route_keeps_dit_rows(reference_route)
        present_images = route_presents_qwen_images(reference_route)
        prepared_images: list[list[Image.Image]] = []
        try:
            for prompt in prompts:
                height = prompt.get("height", 192)
                width = prompt.get("width", 320)
                images = []
                anchors = []
                requested_frames = int(prompt.get("frame_count", 124))
                if reference_route != "dual" and args.h3_training_mode == "fl2va" and requested_frames != 1:
                    raise ValueError("MiniMax H3 nondual FL2VA training samples require --f 1 with image controls")
                if args.h3_training_mode in ("ref2va", "ref2va_omni"):
                    reference_paths = prompt.get("reference_path")
                    if not isinstance(reference_paths, list) or not reference_paths:
                        raise ValueError("MiniMax H3 Ref2VA sample requires at least one --ref reference")
                    if prompt.get("image_path") or prompt.get("end_image_path") or prompt.get("control_image_path"):
                        raise ValueError("MiniMax H3 Ref2VA sample uses --ref rather than --i/--ei/--ci")
                    if requested_frames != 1 and prompt.get("one_frame") is not None:
                        raise ValueError("MiniMax H3 sample --of requires --f 1")
                    target_index, control_indices = _parse_one_frame_sample_options(prompt.get("one_frame"))
                    if control_indices is not None:
                        raise ValueError("MiniMax H3 Ref2VA one-frame sample does not accept control_index")
                    references = tuple(
                        MediaAsset(Path(path), _modality_for_path(Path(path)), "reference", stream_index=index)
                        for index, path in enumerate(reference_paths)
                    )
                    if reference_route != "dual" and any(asset.modality is not MediaModality.IMAGE for asset in references):
                        raise ValueError("MiniMax H3 nondual reference routes require image-only sample references")
                    item = SimpleNamespace(
                        h3_media_assets=references,
                        frame_count=requested_frames,
                        bucket_size=(width, height),
                    )
                    prompt["_h3_prepared_references"] = prepare_references(
                        item,
                        args.reference_image_short_edge,
                        args.reference_image_size_mode,
                        args.reference_image_max_pixels,
                        args.reference_video_short_edge,
                        args.reference_video_max_pixels,
                        args.reference_video_fps,
                    )
                    if requested_frames == 1:
                        prompt["one_frame_target_indices" if isinstance(target_index, tuple) else "one_frame_target_index"] = (
                            target_index
                        )
                elif requested_frames == 1:
                    target_index, control_indices, control_paths = _one_frame_sample_inputs(prompt)
                    for path in control_paths:
                        with Image.open(path) as image:
                            images.append(prepare_keyframe_image(image, height, width, stretch=True))
                    anchors.extend(f"cond_{index:03d}" for index in range(len(images)))
                    prompt["one_frame_target_indices" if isinstance(target_index, tuple) else "one_frame_target_index"] = (
                        target_index
                    )
                    prompt["one_frame_control_indices"] = control_indices
                else:
                    if prompt.get("one_frame") is not None or prompt.get("control_image_path"):
                        raise ValueError("MiniMax H3 sample --of/--ci options require --f 1")
                    if prompt.get("image_path"):
                        with Image.open(prompt["image_path"]) as image:
                            images.append(prepare_keyframe_image(image, height, width, stretch=True))
                        anchors.append("first")
                    if prompt.get("end_image_path"):
                        with Image.open(prompt["end_image_path"]) as image:
                            images.append(prepare_keyframe_image(image, height, width, stretch=False))
                        anchors.append("last")
                if (
                    getattr(args, "h3_target_noise_coupling", "independent") != "independent"
                    and "one_frame_target_indices" not in prompt
                ):
                    raise ValueError("MiniMax H3 shared sample noise requires --of target_indices=A;B with --f 1")
                if reference_route != "dual" and args.h3_training_mode == "fl2va" and not images:
                    raise ValueError("MiniMax H3 nondual FL2VA training samples require image controls")
                prompt["reference_route"] = reference_route
                prompt["target_noise_coupling"] = getattr(args, "h3_target_noise_coupling", "independent")
                prompt["_h3_reference_video_stride_rope"] = bool(getattr(args, "h3_reference_video_stride_rope", False))
                if args.h3_training_mode in ("ref2va", "ref2va_omni"):
                    prompt["_h3_reserved_reference_time"] = 0.0 if keep_dit else float(len(prompt["_h3_prepared_references"]))
                    if present_images:
                        prompt.update(encoder.encode_reference_prompt(prompt.get("prompt", ""), prompt["_h3_prepared_references"]))
                    else:
                        prompt.update(encoder.encode_prompt(prompt.get("prompt", "")))
                else:
                    prompt.update(encoder.encode_prompt(prompt.get("prompt", ""), images if present_images else []))
                prompt[_SAMPLE_KEYFRAME_ANCHORS] = tuple(anchors)
                prepared_images.append(images if keep_dit else [])
        finally:
            encoder.close()
        del encoder
        gc.collect()
        clean_memory_on_device(accelerator.device)
        all_images = (
            [] if args.h3_training_mode in ("ref2va", "ref2va_omni") else [image for images in prepared_images for image in images]
        )
        encoded = iter(encode_keyframe_images(Path(args.vae), all_images, accelerator.device))
        for prompt, images in zip(prompts, prepared_images):
            if args.h3_training_mode in ("ref2va", "ref2va_omni"):
                # Ref2VA conditions retain their own geometry, so encode them
                # through the reference path rather than the target-canvas
                # keyframe path used by FL2VA controls.
                prompt["_h3_encoded_references"] = (
                    encode_reference_media(
                        Path(args.vae),
                        Path(args.audio_vae) if args.audio_vae else None,
                        prompt.pop("_h3_prepared_references"),
                        accelerator.device,
                        **({"video_stride_rope": True} if prompt.get("_h3_reference_video_stride_rope") else {}),
                    )
                    if keep_dit
                    else H3EncodedReferences((), torch.empty(0, 96), torch.empty(0, 32))
                )
                prompt.pop("_h3_prepared_references", None)
                prompt[_SAMPLE_KEYFRAME_ROWS] = None
            else:
                rows = [next(encoded) for _ in images]
                prompt[_SAMPLE_KEYFRAME_ROWS] = torch.cat(rows) if rows else None
        return prompts

    def _generate_sample(
        self,
        accelerator: Accelerator,
        transformer: torch.nn.Module,
        decoder_bundle: _H3DecoderBundle,
        sample_parameter: dict,
    ):
        device = accelerator.device
        height = sample_parameter.get("height", 192)
        width = sample_parameter.get("width", 320)
        requested_frame_count = int(sample_parameter.get("frame_count", 124))
        frame_count = 1 if requested_frame_count == 1 else align_frame_count(requested_frame_count)
        sample_steps = sample_parameter.get("sample_steps", 20)
        seed = sample_parameter.get("seed", 42)
        generator = torch.Generator(device=device).manual_seed(seed)
        conditioning = {
            H3_TEXT_HIDDEN_KEY: sample_parameter[H3_TEXT_HIDDEN_KEY],
            H3_TEXT_TOKEN_TAGS_KEY: sample_parameter[H3_TEXT_TOKEN_TAGS_KEY],
        }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        denoise_started = time.perf_counter()
        common_denoise = dict(
            height=height,
            width=width,
            frame_count=frame_count,
            num_inference_steps=sample_steps,
            generator=generator,
            device=device,
            condition_seed=seed,
            one_frame_target_index=sample_parameter.get("one_frame_target_index"),
            one_frame_target_indices=sample_parameter.get("one_frame_target_indices"),
            target_noise_coupling=sample_parameter.get("target_noise_coupling", "independent"),
        )
        references = sample_parameter.get("_h3_encoded_references")
        with self._preview_overlay_disabled():
            if references is not None:
                video_latents, audio_latents = denoise_ref2va(
                    transformer,
                    conditioning,
                    references,
                    reference_route=sample_parameter.get("reference_route", "dual"),
                    reserved_reference_time=sample_parameter.get("_h3_reserved_reference_time", 0.0),
                    **common_denoise,
                )
            else:
                video_latents, audio_latents = denoise_fl2va(
                    transformer,
                    conditioning,
                    keyframe_rows=sample_parameter.get(_SAMPLE_KEYFRAME_ROWS),
                    keyframe_anchors=sample_parameter.get(_SAMPLE_KEYFRAME_ANCHORS, ())
                    if route_keeps_dit_rows(sample_parameter.get("reference_route", "dual"))
                    else (),
                    one_frame_control_indices=sample_parameter.get("one_frame_control_indices")
                    if route_keeps_dit_rows(sample_parameter.get("reference_route", "dual"))
                    else None,
                    one_frame_placement_indices=sample_parameter.get("one_frame_control_indices", ())
                    if not route_keeps_dit_rows(sample_parameter.get("reference_route", "dual"))
                    else (),
                    **common_denoise,
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sample_metrics = {
            "joint_denoising": {
                "seconds": time.perf_counter() - denoise_started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None,
            }
        }
        video_latents = video_latents.cpu()
        audio_latents = audio_latents.cpu()

        keep_resident = getattr(self, "_h3_sample_keep_dit_resident", False)
        block_swap_suspended = bool(self.blocks_to_swap)
        evacuated = False
        if not keep_resident:
            if block_swap_suspended:
                transformer.offload_block_swap_to_cpu()
            else:
                transformer.to("cpu")
            evacuated = True
        clean_memory_on_device(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        decode_started = time.perf_counter()

        def decode_media():
            if frame_count == 1:
                # The two-latent audio stream is only the model's structural
                # placeholder in image mode. Decoding it wastes memory and can
                # shorten the decoded video through AV duration alignment.
                try:
                    decoder_bundle.video_decoder.to(device).eval()
                    slots = sample_parameter.get("one_frame_target_indices")
                    if slots is None:
                        video = decoder_bundle.video_decoder.decode(video_latents.to(device)).cpu()
                    else:
                        video = torch.cat(
                            [
                                decoder_bundle.video_decoder.decode(video_latents[:, :, index : index + 1].to(device)).cpu()
                                for index in range(len(slots))
                            ],
                            dim=2,
                        )
                finally:
                    decoder_bundle.video_decoder.to("cpu")
                    clean_memory_on_device(device)
                return SimpleNamespace(video=video, audio=None)
            return decode_latents_sequentially(
                decoder_bundle.video_decoder,
                decoder_bundle.audio_decoder,
                video_latents,
                audio_latents,
                device,
            )

        try:
            retry_decode = False
            try:
                media = decode_media()
            except torch.cuda.OutOfMemoryError:
                if not keep_resident:
                    raise
                retry_decode = True
            if retry_decode:
                # Leave the exception handler before reclaiming memory so its
                # traceback no longer retains the failed decoder's tensors.
                if block_swap_suspended:
                    transformer.offload_block_swap_to_cpu()
                else:
                    transformer.to("cpu")
                evacuated = True
                clean_memory_on_device(device)
                media = decode_media()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            sample_metrics["sequential_av_decode"] = {
                "seconds": time.perf_counter() - decode_started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None,
            }
            self._last_sample_metrics = sample_metrics
            logger.info("MiniMax H3 training sample metrics: %s", sample_metrics)
        finally:
            if evacuated:
                if block_swap_suspended:
                    transformer.move_to_device_except_swap_blocks(device)
                    transformer.switch_block_swap_for_inference()
                else:
                    transformer.to(device)
        return media, height, width, frame_count, sample_steps, seed

    def sample_images(self, accelerator, args, epoch, steps, vae, transformer, sample_parameters, dit_dtype):
        if not should_sample_images(args, steps, epoch) or sample_parameters is None:
            return
        model = accelerator.unwrap_model(transformer)
        adapter = self._adapter_network if self._adapter_network is not None else self._validation_network
        roots = [model]
        if adapter is not None:
            roots.append(accelerator.unwrap_model(adapter))
        states = [(module, module.training) for root in roots for module in root.modules()]
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            for root in roots:
                root.eval()
            return super().sample_images(accelerator, args, epoch, steps, vae, transformer, sample_parameters, dit_dtype)
        finally:
            for module, training in states:
                module.training = training
            torch.set_rng_state(rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            model.switch_block_swap_for_training()

    def sample_image_inference(
        self,
        accelerator,
        args,
        transformer,
        dit_dtype,
        vae,
        save_dir,
        sample_parameter,
        epoch,
        steps,
    ):
        del dit_dtype
        self._h3_sample_keep_dit_resident = bool(getattr(args, "h3_sample_keep_dit_resident", False))
        media, height, width, frame_count, sample_steps, seed = self._generate_sample(
            accelerator,
            transformer,
            vae,
            sample_parameter,
        )
        timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
        checkpoint = f"e{epoch:06d}" if epoch is not None else f"{steps:06d}"
        prompt_index = sample_parameter.get("enum", 0)
        prefix = "" if args.output_name is None else args.output_name + "_"
        suffix = ".png" if frame_count == 1 else ".mp4"
        output = Path(save_dir) / f"{prefix}{checkpoint}_{prompt_index:02d}_{timestamp}_{seed}{suffix}"
        if frame_count == 1:
            slots = sample_parameter.get("one_frame_target_indices")
            outputs = target_slot_output_paths(output, slots) if slots is not None else (output,)
            for index, image_output in enumerate(outputs):
                pixels = (media.video[0, :, index].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype("uint8")
                Image.fromarray(pixels).save(image_output)
                image_output.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "training_step": steps,
                            "epoch": epoch,
                            "prompt": sample_parameter.get("prompt", ""),
                            "seed": seed,
                            "height": height,
                            "width": width,
                            "target_index": slots[index] if slots is not None else sample_parameter.get("one_frame_target_index"),
                            "target_indices": slots,
                            "control_indices": sample_parameter.get("one_frame_control_indices"),
                            "reference_route": sample_parameter.get("reference_route", "dual"),
                            "target_noise_coupling": sample_parameter.get("target_noise_coupling", "independent"),
                            "sigma_points": sample_steps,
                            "model_evaluations": sample_steps - 1,
                            "learned_context_composition": sample_parameter.get("learned_context_composition"),
                            "learned_context_tokens": sample_parameter.get("learned_context_tokens"),
                            "metrics": self._last_sample_metrics,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                logger.info("Saved MiniMax H3 image sample to %s", image_output)
            return
        save_av_mp4(
            media,
            output,
            {
                "training_step": steps,
                "epoch": epoch,
                "prompt": sample_parameter.get("prompt", ""),
                "seed": seed,
                "height": height,
                "width": width,
                "frames": frame_count,
                "sigma_points": sample_steps,
                "model_evaluations": sample_steps - 1,
                "keyframe_anchors": list(sample_parameter.get(_SAMPLE_KEYFRAME_ANCHORS, ())),
                "reference_route": sample_parameter.get("reference_route", "dual"),
                "learned_context_composition": sample_parameter.get("learned_context_composition"),
                "learned_context_tokens": sample_parameter.get("learned_context_tokens"),
                "metrics": self._last_sample_metrics,
            },
        )
        logger.info("Saved MiniMax H3 AV sample to %s", output)

    def do_inference(self, *args, **kwargs):
        del args, kwargs
        raise RuntimeError("MiniMax H3 sampling uses its AV-aware sample_image_inference implementation")

    def load_vae(self, args: argparse.Namespace, vae_dtype: torch.dtype, vae_path: str):
        del vae_dtype, vae_path
        logger.info("Loading MiniMax H3 video/audio decoders on CPU for sampling")
        return _H3DecoderBundle(
            load_video_vae_decoder(Path(args.vae), "cpu"),
            load_audio_vae_decoder(Path(args.audio_vae), "cpu"),
        )

    def load_transformer(
        self,
        accelerator: Accelerator,
        args: argparse.Namespace,
        dit_path: str,
        attn_mode: str,
        split_attn: bool,
        loading_device: str,
        dit_weight_dtype: torch.dtype | None,
    ):
        if args.fp8_base and dit_weight_dtype is not None:
            raise ValueError("MiniMax H3 scaled FP8 loading requires dit_weight_dtype=None")
        base_weight_paths = list(getattr(args, "base_weights", None) or [])
        base_lora_multipliers = list(getattr(args, "base_weights_multiplier", None) or [])
        runtime_attach = bool(getattr(args, "h3_base_weights_runtime_attach", False))
        if runtime_attach and len(base_lora_multipliers) > len(base_weight_paths):
            raise ValueError("--base_weights_multiplier has more entries than --base_weights in runtime-attach mode")
        if not runtime_attach and len(base_lora_multipliers) > len(base_weight_paths):
            logger.warning("extra --base_weights_multiplier values are ignored")
        base_lora_multipliers.extend([1.0] * (len(base_weight_paths) - len(base_lora_multipliers)))
        base_lora_multipliers = base_lora_multipliers[: len(base_weight_paths)]
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in base_lora_multipliers):
            raise ValueError("--base_weights_multiplier values must be finite real numbers")
        base_lora_weights = []
        self._runtime_base_specs = []
        if runtime_attach:
            for raw_path, multiplier in zip(base_weight_paths, base_lora_multipliers):
                path = Path(raw_path).expanduser().resolve()
                payload = path.read_bytes()
                raw_weights = load_safetensors(payload)
                if not raw_weights:
                    raise ValueError(f"runtime base adapter is empty: {path}")
                schema = {
                    key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in sorted(raw_weights.items())
                }
                normalized = self._normalize_runtime_base_weights(raw_weights)
                self._runtime_base_specs.append(
                    {
                        "weights": normalized,
                        "identity": {
                            "path": os.path.normcase(str(path)),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                            "multiplier": float(multiplier),
                            "schema": schema,
                        },
                    }
                )
        else:
            base_lora_weights = [
                self.load_network_weights(path, "musubi_tuner.networks.lora_minimax_h3") for path in base_weight_paths
            ]
        backend_kwargs = dict(
            model=Path(dit_path),
            device=str(loading_device),
            dtype=model_utils.dtype_to_str(self.dit_dtype),
            mode=args.h3_training_mode,
            attention_mode=attn_mode,
            split_attention=split_attn,
            fp8_scaled=bool(args.fp8_base),
            fp8_scaled_mm=bool(getattr(args, "h3_fp8_scaled_mm", False)),
            adaln_rank=args.h3_adaln_rank,
            fp8_quantization_mode=args.h3_fp8_quantization_mode,
            convrot_int8=bool(args.h3_convrot_int8),
            convrot_int8_bwd=args.h3_convrot_int8_bwd,
            convrot_int8_fwd=args.h3_convrot_int8_fwd,
            quantization_device=str(accelerator.device),
            int8_convrot=bool(args.int8_convrot_base),
            target_device=str(accelerator.device),
            blocks_to_swap=int(getattr(args, "blocks_to_swap", 0) or 0),
            block_swap_h2d_only=bool(getattr(args, "block_swap_h2d_only", False)),
        )
        if getattr(args, "h3_frozen_nvfp4", False):
            backend_kwargs["frozen_nvfp4"] = True
        reference_image_short_edge = int(getattr(args, "reference_image_short_edge", REFERENCE_IMAGE_SHORT_EDGE))
        if reference_image_short_edge != REFERENCE_IMAGE_SHORT_EDGE:
            backend_kwargs["reference_image_short_edge"] = reference_image_short_edge
        reference_image_size_mode = getattr(args, "reference_image_size_mode", "short_edge")
        reference_image_max_pixels = int(getattr(args, "reference_image_max_pixels", 0) or 0)
        if reference_image_size_mode != "short_edge" or reference_image_max_pixels:
            backend_kwargs["reference_image_size_mode"] = reference_image_size_mode
            backend_kwargs["reference_image_max_pixels"] = reference_image_max_pixels
        reference_video_short_edge = int(getattr(args, "reference_video_short_edge", REFERENCE_VIDEO_SHORT_EDGE))
        reference_video_max_pixels = int(getattr(args, "reference_video_max_pixels", REFERENCE_VIDEO_MAX_PIXELS))
        if reference_video_short_edge != REFERENCE_VIDEO_SHORT_EDGE or reference_video_max_pixels != REFERENCE_VIDEO_MAX_PIXELS:
            backend_kwargs["reference_video_short_edge"] = reference_video_short_edge
            backend_kwargs["reference_video_max_pixels"] = reference_video_max_pixels
        reference_video_fps = float(getattr(args, "reference_video_fps", REFERENCE_VIDEO_FPS) or REFERENCE_VIDEO_FPS)
        if reference_video_fps != REFERENCE_VIDEO_FPS:
            backend_kwargs["reference_video_fps"] = reference_video_fps
        if getattr(args, "h3_reference_video_stride_rope", False):
            backend_kwargs["reference_video_stride_rope"] = True
        text_visual_max_pixels = int(getattr(args, "h3_text_visual_max_pixels", 0) or 0)
        if text_visual_max_pixels:
            backend_kwargs["text_visual_max_pixels"] = text_visual_max_pixels
        max_caption_tokens = int(getattr(args, "h3_max_caption_tokens", 0) or 0)
        if max_caption_tokens:
            backend_kwargs["max_caption_tokens"] = max_caption_tokens
        if base_lora_weights:
            backend_kwargs["base_lora_weights"] = base_lora_weights
            backend_kwargs["base_lora_multipliers"] = base_lora_multipliers
        self.backend = create_training_backend(**backend_kwargs)
        reference_route = getattr(args, "h3_reference_route", "dual")
        if reference_route != "dual":
            self.backend.reference_route = reference_route
        transformer = self.backend.get_training_transformer()
        if not isinstance(transformer, torch.nn.Module):
            raise TypeError("H3 backend get_training_transformer() must return a torch.nn.Module")
        if args.h3_attn_auto_dispatch:
            transformer.enable_attention_auto_dispatch()
        if getattr(args, "h3_attn_autotune", False):
            transformer.enable_attention_autotune()
        if getattr(args, "h3_varlen_padding", False):
            transformer.enable_varlen_padding()
        if base_weight_paths:
            args.base_weights = None
            args.base_weights_multiplier = None
            if runtime_attach:
                accelerator.print("H3 base weights queued as frozen runtime adapters: " + ", ".join(base_weight_paths))
            else:
                # Remembered because the argument is cleared here and nothing downstream can
                # tell afterwards that the model it was handed is no longer the checkpoint.
                self._merged_base_weight_paths = list(base_weight_paths)
                accelerator.print("all H3 base weights merged during model loading: " + ", ".join(base_weight_paths))
        return transformer

    @staticmethod
    def _compile_opaque_attention(args) -> bool:
        """Whether compiled blocks call the attention kernel through the Dynamo-opaque wrapper.

        ``inline`` (the default) traces the call as every --compile run did before the option
        existed. ``auto`` hides FlashAttention (its Python binding graph-breaks inside the call,
        which cascades into fragments around every block's kernel) and leaves SDPA traced, since
        it stays in the graph on its own; ``fullgraph`` forbids any break, so auto never hides."""
        mode = getattr(args, "h3_compile_attention", "inline")
        if mode == "opaque":
            return True
        if mode == "inline":
            return False
        return not getattr(args, "sdpa", False) and not getattr(args, "compile_fullgraph", False)

    def compile_transformer(self, args, transformer):
        target_blocks = model_utils.resolve_compile_block_lists(transformer, ("blocks", "token_refiner.blocks"))
        count = sum(len(blocks) for blocks in target_blocks)
        logger.info("MiniMax H3: resolved %d regional torch.compile blocks", count)
        if count == 0:
            raise RuntimeError("--compile set but no H3 transformer blocks were resolved")
        opaque = self._compile_opaque_attention(args)
        set_opaque = getattr(transformer, "set_compile_opaque_attention", None)
        if callable(set_opaque):
            set_opaque(opaque)
            logger.info(
                "MiniMax H3: attention kernel %s to Dynamo (--h3_compile_attention %s)",
                "opaque, one graph break per block at the kernel" if opaque else "inline, traced into the block graph",
                getattr(args, "h3_compile_attention", "inline"),
            )
        return model_utils.compile_transformer(
            args,
            transformer,
            target_blocks,
            disable_linear=self.blocks_to_swap > 0,
        )

    def scale_shift_latents(self, latents):
        # H3 latent caches are written in the model's normalized latent space.
        return latents

    def _base_sigma(
        self,
        args: argparse.Namespace,
        noise_scheduler,
        timesteps: torch.Tensor,
        device: torch.device,
        schedule_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Recover the *unshifted* schedule coordinate for this step.

        Both branches are unshifted only because ``--discrete_flow_shift`` is
        pinned to 1.0 (enforced in ``handle_model_specific_args``): the direct
        modes never apply it, and the scheduler branch builds
        ``FlowMatchDiscreteScheduler(shift=discrete_flow_shift)``. The chosen
        ``--timestep_sampling`` therefore only picks the *shape* of the base
        distribution; H3's own shifts are applied downstream.

        Both branches resolve in fp32. Reading the schedule in the DiT dtype
        would quantize the base coordinate to the ~256 distinct BF16 values in
        [0, 1] before H3's 12/3 shifts are applied downstream.
        """
        if args.timestep_sampling in _DIRECT_SIGMA_SAMPLING:
            return ((timesteps.to(device=device, dtype=torch.float32) - 1.0) / 1000.0).clamp(0.0, 1.0)
        return get_sigmas(noise_scheduler, timesteps, device, n_dim=1, dtype=torch.float32, indices=schedule_indices)

    def _apply_frame_sigma_jitter(self, args, inputs, video_latents, video_noise, base_sigma, is_image):
        """Give each latent frame its own noise level around the shared schedule.

        One sigma per step supervises one point of the schedule per step. Drawing
        a nearby sigma per frame supervises a spread of the schedule in the same
        forward, which is worth most when data is scarce. The flow target
        ``x0 - noise`` does not depend on sigma, so only the noised input and the
        per-row timesteps change.
        """
        if self._frame_sigma_jitter <= 0 or inputs.video is None or is_image:
            return inputs, None
        frames = video_latents.shape[2]
        rows_per_frame_h, rows_per_frame_w = VIDEO_DIT_PATCH_SIZE[-2:]
        rows_per_frame = (video_latents.shape[-2] // rows_per_frame_h) * (video_latents.shape[-1] // rows_per_frame_w)
        base = float(base_sigma.reshape(-1)[0])
        epsilon = min(1e-4, self._frame_sigma_jitter * 0.5)
        lower = max(epsilon, base - self._frame_sigma_jitter)
        upper = min(1.0 - epsilon, base + self._frame_sigma_jitter)
        frame_base = lower + torch.rand(frames, device="cpu") * (upper - lower)
        frame_sigma = shift_sigma(frame_base, 1.0 if is_image else args.h3_shift_video)
        sigma = frame_sigma.to(device=video_latents.device, dtype=video_latents.dtype).view(1, 1, frames, 1, 1)
        noisy = (1.0 - sigma) * video_latents + sigma * video_noise
        row_timestep = (1.0 - frame_sigma).repeat_interleave(rows_per_frame)
        mean_sigma = frame_sigma.mean().reshape(1).to(device=inputs.video_sigma.device, dtype=inputs.video_sigma.dtype)
        return (
            replace(
                inputs,
                video=noisy,
                video_sigma=mean_sigma,
                video_timestep=1.0 - mean_sigma,
                video_frame_sigma=frame_sigma,
            ),
            row_timestep,
        )

    def _draw_spatial_density_scale(self):
        """Draw this step's spatial packing density.

        H3's spatial RoPE is area-normalized, so token spacing is fixed by the
        latent area and a single-resolution dataset teaches exactly one spacing.
        Perturbing the effective area per step synthesizes the range of spacings
        a multi-resolution dataset would supply, without re-caching anything.

        The factor is drawn log-uniformly so denser and sparser packing are
        equally likely, and one draw covers every spatial grid in the sequence so
        reference and target rows stay in coordinate correspondence.
        """
        if self._spatial_density_jitter <= 0:
            return None
        span = math.log1p(self._spatial_density_jitter)
        return float(torch.exp((torch.rand((), device="cpu") * 2 - 1) * span))

    def _resolve_keyframe_anchors(self, video):
        """Resolve this step's conditioning anchors.

        Returns ``(anchors, indices)``. ``anchors`` is what the packer receives
        and keeps ``"first"``/``"last"`` as themselves, because ``"last"`` names
        the final *pixel* frame while the integer ``frames - 1`` names the final
        latent window's start -- collapsing them would silently move the released
        anchor. ``indices`` says which latent frame supplies the content, where
        ``"last"`` does take the final window.
        """
        if video is None and (self._keyframe_anchors or self._keyframe_random_count):
            raise ValueError("H3 keyframe conditioning requires a video target")
        if video is None:
            return (), ()
        frames = video.shape[-3]
        if self._keyframe_random_count:
            count = min(self._keyframe_random_count, frames)
            drawn = sorted(int(index) for index in torch.randperm(frames, device="cpu")[:count])
            return tuple(drawn), tuple(drawn)
        anchors: list[int | str] = []
        indices: list[int] = []
        for anchor in self._keyframe_anchors:
            index = 0 if anchor == "first" else frames - 1 if anchor == "last" else int(anchor)
            if isinstance(anchor, int) and anchor < 0:
                index = frames + anchor
            if not 0 <= index < frames:
                raise ValueError(f"H3 keyframe anchor {anchor} is outside the {frames} target latent frames")
            anchors.append(index if isinstance(anchor, int) and anchor < 0 else anchor)
            indices.append(index)
        # Mirror the packer's identity rule: "first" and an explicit 0 name the
        # same coordinate and collide, while "last" is its own coordinate and
        # never collides with an index.
        identities = [0 if anchor == "first" else anchor for anchor in anchors]
        if len(set(identities)) != len(identities):
            raise ValueError("H3 keyframe anchors resolved to duplicate latent frames")
        order = sorted(range(len(indices)), key=lambda position: indices[position])
        return tuple(anchors[position] for position in order), tuple(indices[position] for position in order)

    def _resolve_guide_specs(self, video, audio):
        """Resolve authored pixel-frame guide recipes against this target."""
        specs = getattr(self, "_guide_specs", ())
        if not specs:
            return ()
        if video is None:
            raise ValueError("H3 guide training requires a video target timeline")
        latent_frames = int(video.shape[-3])
        pixel_spans = tuple((1, 4, 4, 4, 4)[index % 5] for index in range(latent_frames))
        boundaries = [0]
        for span in pixel_spans:
            boundaries.append(boundaries[-1] + span)
        frame_count = boundaries[-1]
        resolved = []
        starts = set()
        for authored_start, video_length, audio_length in specs:
            start = authored_start if authored_start >= 0 else frame_count + authored_start
            if not 0 <= start < frame_count:
                raise ValueError(f"H3 guide frame {authored_start} is outside the {frame_count}-frame target")
            if start in starts:
                raise ValueError(f"H3 guide frame {start} is listed twice")
            starts.add(start)
            video_start = None
            if video_length:
                if start not in boundaries[:-1]:
                    raise ValueError(
                        f"H3 visual guide frame {start} is not a cached VAE-window boundary; "
                        f"use one of {boundaries[:-1]} or cache an external guide clip"
                    )
                video_start = boundaries.index(start)
                if video_start + video_length > latent_frames:
                    raise ValueError(f"H3 {video_length}-latent visual guide at frame {start} does not fit the target")
            audio_start = math.floor((5.0 / 3.0) * start)
            if audio_length:
                if audio is None:
                    raise ValueError("H3 audio guide training requires target audio latents")
                if (5 * start) % 3:
                    raise ValueError(
                        f"H3 audio guide frame {start} is not a cached audio-latent boundary; "
                        "target-derived audio guide starts must be multiples of 3 pixel frames"
                    )
                if audio_start + audio_length > audio.shape[-1]:
                    raise ValueError(f"H3 {audio_length}-latent audio guide at frame {start} does not fit the target")
            resolved.append((MiniMaxH3GuideGeometry(start, video_length, audio_length), video_start, audio_start))
        return tuple(resolved)

    def _clean_latents(self, noisy, target, sigma):
        """Recover x0 from the noised latents and their flow target."""
        key = (id(noisy), id(target), id(sigma))
        cached = self._clean_latent_cache.get(key)
        if cached is not None:
            return cached[3]
        shape = [1] * noisy.ndim
        shape[0] = sigma.shape[0]
        clean = noisy + sigma.to(device=noisy.device, dtype=noisy.dtype).view(shape) * target
        # Keeping the inputs in the entry means its id key cannot be recycled while
        # the entry exists; the cache is reset once per optimizer step in process_batch.
        if len(self._clean_latent_cache) < 8:
            self._clean_latent_cache[key] = (noisy, target, sigma, clean)
        return clean

    @staticmethod
    def _dataset_observed_mask(batch, inputs):
        """Read the item's authored observed mask out of the batch.

        Dataset masks are static per item, so they are decoded and reduced to the
        latent grid by the collator; here they only have to be checked against the
        latents they claim to mask.
        """
        mask = None if batch is None else batch.get(H3_CONDITIONING_MASK_KEY)
        if mask is None or (isinstance(mask, (list, tuple)) and any(slot is None for slot in mask)):
            raise ValueError(
                "--h3_mask_mode dataset reads the observed region from the dataset, so every dataset needs "
                "conditioning_mask_directory or a per-record conditioning_mask_path"
            )
        mask = mask.to(device="cpu", dtype=torch.bool)
        if mask.ndim == 4:
            # Observed rows are one flag per packed row, shared by the whole
            # batch, so a batch may only carry one authored region.
            if mask.shape[0] > 1 and not bool((mask == mask[:1]).all()):
                raise ValueError(
                    "--h3_mask_mode dataset pins one observed region per step; a batch whose items carry "
                    "different masks needs batch_size = 1"
                )
            mask = mask[0]
        if mask.ndim != 3:
            raise ValueError(f"H3 conditioning mask must be [frames, height, width], got {tuple(mask.shape)}")
        expected = tuple(int(value) for value in inputs.video.shape[-3:])
        if tuple(mask.shape) != expected:
            raise ValueError(f"H3 conditioning mask has shape {tuple(mask.shape)} for {expected} video latents")
        return mask

    def _draw_step_mask(self, inputs, patch_size, batch=None):
        """Draw one conditioning mask per step, shared by every forward it needs.

        The teacher, empty and trainable branches must all see the same observed
        region; drawing per forward would let them disagree about what is given.
        ``dataset`` mode reads the region the dataset authored instead of drawing
        one, which is the only difference: everything downstream is identical.
        """
        if self._mask_mode == "off" and not self._mask_audio:
            return None
        # A mixed run draws one recipe per step; a step that drew extension or the
        # plain objective must present no masked rows at all.
        if self._step_recipe not in (None, "mask"):
            return None
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        video_rows = audio_rows = video_latent = audio_latent = None
        if self._mask_mode != "off" and inputs.video is not None:
            frames, height, width = inputs.video.shape[-3:]
            if self._mask_mode == "dataset":
                # The authored mask marks observed context; the samplers return
                # True where the model generates, so it enters inverted.
                latent = ~self._dataset_observed_mask(batch, inputs)
            else:
                latent = sample_video_mask(
                    mode=self._mask_mode,
                    latent_frames=frames,
                    latent_height=height,
                    latent_width=width,
                    generator=generator,
                    minimum=self._mask_bounds[0],
                    maximum=self._mask_bounds[1],
                )
            rows = video_mask_to_rows(latent, patch_size)
            # A patch counts as generated when any latent inside it is, so the
            # loss must score the whole patch rather than the drawn region.
            video_latent = rows_to_latent_video_mask(
                rows, latent_frames=frames, latent_height=height, latent_width=width, patch_size=patch_size
            )
            video_rows = ~rows
        if self._mask_audio and inputs.audio is not None:
            latent = sample_audio_mask(
                num_audio_latents=inputs.audio.shape[-1],
                generator=generator,
                minimum=self._mask_bounds[0],
                maximum=self._mask_bounds[1],
            )
            audio_rows = ~audio_mask_to_rows(latent, channels=AUDIO_CHANNELS)
            audio_latent = latent
        if video_rows is None and audio_rows is None:
            return None
        return SimpleNamespace(video_rows=video_rows, audio_rows=audio_rows, video_latent=video_latent, audio_latent=audio_latent)

    @staticmethod
    def _mask_to_loss(mask, target, generated, *, axis: int):
        """Restrict a modality's loss to the generated region."""
        if generated is None or target is None:
            return mask
        shape = [1] * target.ndim
        if generated.ndim == 1:
            shape[axis] = generated.shape[0]
        else:
            shape[-generated.ndim :] = list(generated.shape)
        keep = generated.to(device=target.device).view(shape).expand_as(target)
        if mask is None:
            return keep
        mask = mask.to(device=target.device)
        return torch.where(keep, mask, torch.zeros((), device=mask.device, dtype=mask.dtype))

    def _clean_context(self, noisy, target, sigma, context_length: int, *, axis: int):
        """Recover the clean leading latents the observed context must present.

        The packed rows are already noised, so the context has to be rebuilt.
        H3's flow gives it exactly: ``x_t = (1 - s) * x0 + s * noise`` and
        ``target = x0 - noise`` imply ``x0 = x_t + s * target``, so no separate
        cache of the clean span is needed.
        """
        if noisy is None or target is None:
            raise ValueError("H3 extension needs both the noisy latents and their flow target")
        clean = self._clean_latents(noisy, target, sigma)
        index = [slice(None)] * noisy.ndim
        index[axis] = slice(0, context_length)
        return clean[tuple(index)].contiguous()

    @staticmethod
    def _extension_masked(mask, target, context_length: int, *, axis: int):
        """Drop the observed leading context from a modality's loss mask."""
        if not context_length or target is None:
            return mask
        length = target.shape[axis]
        if context_length >= length:
            raise ValueError(f"H3 extension context {context_length} covers the whole {length}-long target")
        keep = torch.ones(length, dtype=torch.bool, device=target.device)
        keep[:context_length] = False
        shape = [1] * target.ndim
        shape[axis] = length
        keep = keep.view(shape).expand_as(target)
        if mask is None:
            return keep
        mask = mask.to(device=target.device)
        return torch.where(keep, mask, torch.zeros((), device=mask.device, dtype=mask.dtype))

    def _sample_weight(self, args: argparse.Namespace, sigma: torch.Tensor, modality: str = "video") -> torch.Tensor | None:
        """Per-sample loss weight at this modality's SHIFTED sigma; ``None`` means uniform."""
        weight = None
        if args.weighting_scheme == "sigma_sqrt":
            # H3 samples a continuous base coordinate, so the generic
            # sigma^-2 weighting has no finite upper bound. Clamp sigma at
            # the equivalent configured maximum before taking the inverse.
            sigma_floor = float(args.h3_sigma_sqrt_max_weight) ** -0.5
            weight = sigma.clamp_min(sigma_floor).pow(-2.0)
        elif args.weighting_scheme == "cosmap":
            weight = 2.0 / (math.pi * (1.0 - 2.0 * sigma + 2.0 * sigma.square()))
        curve = getattr(self, "_measured_variance_curve", None)
        if curve and modality in curve:
            sigmas, weights = curve[modality]
            measured = interpolate_curve(sigmas, weights, sigma)
            weight = measured if weight is None else weight * measured
        return weight

    def _validate_soar_args(self, args: argparse.Namespace) -> None:
        weight = float(getattr(args, "h3_soar_weight", 0.0) or 0.0)
        points = int(getattr(args, "h3_soar_aux_points", 1))
        steps = int(getattr(args, "h3_soar_rollout_steps", 20))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("--h3_soar_weight must be finite and non-negative; 0 disables SOAR")
        if points < 1:
            raise ValueError("--h3_soar_aux_points must be at least 1")
        if steps < 1:
            raise ValueError("--h3_soar_rollout_steps must be at least 1")
        if weight == 0:
            return
        incompatible = []
        if args.h3_guidance_distillation_scale is not None:
            incompatible.append("guidance distillation")
        if getattr(args, "h3_guidance_scale_range", None) is not None:
            incompatible.append("guidance scale range")
        if bool(getattr(args, "h3_teacher_matching", False)):
            incompatible.append("teacher matching")
        if bool(getattr(args, "h3_rollout_supervision", False)):
            incompatible.append("rollout supervision")
        if float(getattr(args, "h3_cfg_consistency_weight", 0.0) or 0.0) > 0:
            incompatible.append("CFG consistency")
        if float(getattr(args, "h3_base_preservation_loss_weight", 0.0) or 0.0) > 0:
            incompatible.append("base preservation")
        if float(getattr(args, "h3_dop_loss_weight", 0.0) or 0.0) > 0:
            incompatible.append("DOP")
        if float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0) > 0:
            incompatible.append("two-teacher training")
        if float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0) > 0:
            incompatible.append("null anchoring")
        if args.h3_observed_modality is not None:
            incompatible.append("observed-modality training")
        if args.h3_frame_sigma_jitter > 0:
            incompatible.append("frame sigma jitter")
        if args.h3_caption_dropout_rate > 0:
            incompatible.append("caption dropout")
        if float(getattr(args, "h3_qwen_control_dropout_rate", 0.0) or 0.0) > 0:
            incompatible.append("Qwen control dropout")
        if args.crepa is not None:
            incompatible.append("CREPA")
        if args.h3_mask_mode != "off" or args.h3_mask_audio:
            incompatible.append("mask conditioning")
        if args.h3_extension_video_frames or args.h3_extension_audio_latents:
            incompatible.append("extension conditioning")
        if args.h3_keyframe_anchors or args.h3_keyframe_random_count:
            incompatible.append("keyframe conditioning")
        if getattr(args, "h3_guide_specs", ""):
            incompatible.append("guide conditioning")
        if incompatible:
            raise ValueError(
                "--h3_soar_weight currently supports the plain data objective only; incompatible with " + ", ".join(incompatible)
            )

    def _validate_rollout_args(self, args: argparse.Namespace) -> None:
        """Reject every incoherent rollout-supervision configuration before loading.

        Rollout supervision replaces the *video* half of the data objective on an
        active step with a regression onto a privileged teacher evaluated at a
        state the model's own sampler produced from noise. Two consequences drive
        everything below. First, on an active step there is no data state for
        video at all, so every recipe that presents part of the target as observed
        has nothing to observe. Second, the teacher forward needs the trainable
        network switched off, which only an adapter can do.
        """
        rollout = bool(getattr(args, "h3_rollout_supervision", False))
        teacher_config = getattr(args, "h3_rollout_teacher_config", None)
        # KNOWN WEAKNESS, left as it was found: "did the user write this flag" is a
        # comparison against the default value, so a dial written with exactly its
        # default slips through the check below without --h3_rollout_supervision.
        # A sentinel default would settle it for the command line, but these
        # namespaces are also built programmatically with concrete values, and a
        # presence test then rejects a caller that set nothing unusual.
        flags = {
            "--h3_rollout_teacher_config": teacher_config is not None,
            "--h3_rollout_probability": args.h3_rollout_probability != _ROLLOUT_PROBABILITY_DEFAULT,
            "--h3_rollout_steps": args.h3_rollout_steps != _ROLLOUT_STEPS_DEFAULT,
            "--h3_rollout_window": args.h3_rollout_window != _ROLLOUT_WINDOW_DEFAULT,
            "--h3_rollout_stop_shifted": bool(getattr(args, "h3_rollout_stop_shifted", False)),
            "--h3_rollout_teacher_privilege": getattr(args, "h3_rollout_teacher_privilege", "auto") != "auto",
            "--h3_rollout_fused_teacher": bool(getattr(args, "h3_rollout_fused_teacher", False)),
            "--h3_rollout_field_floor": float(getattr(args, "h3_rollout_field_floor", 0.0) or 0.0) != 0.0,
            "--h3_rollout_field_floor_direction": getattr(args, "h3_rollout_field_floor_direction", "self") != "self",
            "--h3_rollout_field_floor_sigma_max": float(getattr(args, "h3_rollout_field_floor_sigma_max", 1.0)) != 1.0,
            "--h3_rollout_field_floor_sigma_min": float(getattr(args, "h3_rollout_field_floor_sigma_min", 0.0) or 0.0) != 0.0,
            "--h3_rollout_stop_min": float(getattr(args, "h3_rollout_stop_min", 0.0) or 0.0) != 0.0,
            "--h3_rollout_teacher_magnitude_weight": float(getattr(args, "h3_rollout_teacher_magnitude_weight", 1.0)) != 1.0,
            "--h3_rollout_prefix": getattr(args, "h3_rollout_prefix", "student") != "student",
            "--h3_rollout_null_anchor_weight": float(getattr(args, "h3_rollout_null_anchor_weight", 0.0) or 0.0) != 0.0,
            "--h3_rollout_field_cap": float(getattr(args, "h3_rollout_field_cap", 0.0) or 0.0) != 0.0,
            "--h3_rollout_inactive_supervision": getattr(args, "h3_rollout_inactive_supervision", "off") != "off",
            "--h3_rollout_inactive_weight": float(getattr(args, "h3_rollout_inactive_weight", _ROLLOUT_INACTIVE_WEIGHT_DEFAULT))
            != _ROLLOUT_INACTIVE_WEIGHT_DEFAULT,
            "--h3_rollout_inactive_probability": float(
                getattr(args, "h3_rollout_inactive_probability", _ROLLOUT_INACTIVE_PROBABILITY_DEFAULT)
            )
            != _ROLLOUT_INACTIVE_PROBABILITY_DEFAULT,
            "--h3_teacher_ema_decay": float(getattr(args, "h3_teacher_ema_decay", 0.0) or 0.0) != 0.0,
            **{flag: value != default for flag, value, default in _teacher_match_settings(args)},
        }
        if not rollout:
            for flag, changed in flags.items():
                if changed:
                    raise ValueError(f"{flag} requires --h3_rollout_supervision")
            return

        if teacher_config is None:
            raise ValueError(
                "--h3_rollout_supervision requires --h3_rollout_teacher_config: the objective is defined by a "
                "teacher conditioned on the target's own frames, and there is no default for that cache"
            )
        if not Path(teacher_config).is_file():
            raise FileNotFoundError(f"--h3_rollout_teacher_config file not found: {teacher_config}")
        if args.h3_rollout_steps < 1:
            raise ValueError("--h3_rollout_steps must be at least 1")
        if not 1 <= args.h3_rollout_window <= MAX_ROLLOUT_WINDOW:
            raise ValueError(f"--h3_rollout_window must lie in [1, {MAX_ROLLOUT_WINDOW}]")
        inactive_mode = getattr(args, "h3_rollout_inactive_supervision", "off")
        if inactive_mode not in _ROLLOUT_INACTIVE_MODES:
            raise ValueError("--h3_rollout_inactive_supervision must be off, teacher_velocity, teacher_gap, or teacher_match")
        minimum_rollout_probability = 0.0 if inactive_mode in {"teacher_gap", "teacher_match"} else math.nextafter(0.0, 1.0)
        if not math.isfinite(args.h3_rollout_probability) or not minimum_rollout_probability <= args.h3_rollout_probability <= 1:
            raise ValueError("--h3_rollout_probability must lie in [0, 1] for teacher_gap/teacher_match and (0, 1] otherwise")
        raw_inactive_weight = getattr(args, "h3_rollout_inactive_weight", _ROLLOUT_INACTIVE_WEIGHT_DEFAULT)
        raw_inactive_probability = getattr(args, "h3_rollout_inactive_probability", _ROLLOUT_INACTIVE_PROBABILITY_DEFAULT)
        if isinstance(raw_inactive_weight, bool) or isinstance(raw_inactive_probability, bool):
            raise ValueError("inactive rollout weight and probability must be real numbers, not booleans")
        inactive_weight = float(raw_inactive_weight)
        inactive_probability = float(raw_inactive_probability)
        if inactive_mode == "off":
            if inactive_weight != _ROLLOUT_INACTIVE_WEIGHT_DEFAULT or inactive_probability != _ROLLOUT_INACTIVE_PROBABILITY_DEFAULT:
                raise ValueError("inactive rollout weight/probability requires --h3_rollout_inactive_supervision")
        elif not math.isfinite(inactive_weight) or inactive_weight <= 0:
            raise ValueError("--h3_rollout_inactive_weight must be finite and greater than 0")
        if inactive_mode != "off" and (not math.isfinite(inactive_probability) or not 0 < inactive_probability <= 1):
            raise ValueError("--h3_rollout_inactive_probability must be finite and lie in (0, 1]")
        raw_teacher_ema_decay = getattr(args, "h3_teacher_ema_decay", 0.0)
        if isinstance(raw_teacher_ema_decay, bool):
            raise ValueError("--h3_teacher_ema_decay must be a real number, not a boolean")
        teacher_ema_decay = float(raw_teacher_ema_decay)
        if not math.isfinite(teacher_ema_decay) or not (teacher_ema_decay == 0 or 0 < teacher_ema_decay < 1):
            raise ValueError("--h3_teacher_ema_decay must be 0 or lie in (0, 1)")
        if teacher_ema_decay > 0:
            if inactive_mode == "off":
                raise ValueError("--h3_teacher_ema_decay requires privileged depth-zero inactive supervision")
            if getattr(args, "resume_as_new_shard", False):
                raise ValueError("--h3_teacher_ema_decay cannot use --resume_as_new_shard because its update clock is continued")
            if getattr(args, "network_module", None) not in (
                "networks.lora_minimax_h3",
                "musubi_tuner.networks.lora_minimax_h3",
            ):
                raise ValueError("--h3_teacher_ema_decay requires the stock MiniMax H3 LoRA network")
            if any(
                str(value).lower().startswith("sds=") and str(value).split("=", 1)[1].lower() in ("true", "1")
                for value in (getattr(args, "network_args", None) or ())
            ):
                raise ValueError("--h3_teacher_ema_decay does not support SDS-LoRA")
        for flag, value, default in _teacher_match_settings(args):
            if value != default and inactive_mode != "teacher_match":
                raise ValueError(f"{flag} requires --h3_rollout_inactive_supervision teacher_match")
            if not math.isfinite(value):
                raise ValueError(f"{flag} must be finite")
        if inactive_mode == "teacher_match":
            if not 0 <= args.h3_rollout_teacher_match_sigma_max <= 1:
                raise ValueError("--h3_rollout_teacher_match_sigma_max must lie in [0, 1]")
            if args.h3_rollout_teacher_match_dc_weight < 0 or args.h3_rollout_teacher_match_mag_weight < 0:
                raise ValueError("teacher-match DC and magnitude weights must be non-negative")
            if args.h3_rollout_teacher_match_preservation_weight <= 0:
                raise ValueError("--h3_rollout_teacher_match_preservation_weight must be greater than 0")
            if args.h3_guidance_distillation_scale is not None or bool(getattr(args, "h3_guidance_scale_range", "")):
                raise ValueError("teacher_match replaces the video data loss and cannot combine with guidance distillation")
        if inactive_mode == "teacher_gap" and bool(getattr(args, "h3_adapter_prompt_only", False)):
            raise ValueError("teacher_gap requires live prompt and empty adapter branches; disable --h3_adapter_prompt_only")
        if getattr(args, "h3_rollout_fused_teacher", False):
            scalar_dropout = float(getattr(args, "network_dropout", 0.0) or 0.0)
            dropout_values = {}
            for value in getattr(args, "network_args", None) or ():
                key, separator, raw = str(value).partition("=")
                if separator and key in {"dropout", "rank_dropout", "module_dropout"}:
                    dropout_values[key] = raw
            try:
                configured_dropouts = (scalar_dropout, *(float(value) for value in dropout_values.values()))
            except ValueError as error:
                raise ValueError("invalid network dropout value") from error
            if any(not math.isfinite(value) or value != 0 for value in configured_dropouts):
                raise ValueError("--h3_rollout_fused_teacher requires network, rank, and module dropout to be disabled")
        if (
            bool(args.blocks_to_swap or 0)
            and not getattr(args, "block_swap_h2d_only", False)
            and getattr(args, "fused_backward_pass", False)
        ):
            raise ValueError(
                "rollout supervision with classic block swap stages backward passes within the batch "
                "and cannot use --fused_backward_pass"
            )
        if args.h3_video_loss_weight <= 0:
            raise ValueError("--h3_rollout_supervision trains the video field and therefore needs --h3_video_loss_weight > 0")
        field_floor = float(getattr(args, "h3_rollout_field_floor", 0.0) or 0.0)
        if not math.isfinite(field_floor) or field_floor < 0:
            # Gated on "> 0" below, so a negative weight would configure the floor
            # and then quietly train without it.
            raise ValueError("--h3_rollout_field_floor must be finite and non-negative; 0 disables it")
        stop_min = float(getattr(args, "h3_rollout_stop_min", 0.0) or 0.0)
        if not math.isfinite(stop_min) or not 0 <= stop_min < 1:
            raise ValueError("--h3_rollout_stop_min must be finite and lie in [0, 1)")
        floor_sigma_max = float(getattr(args, "h3_rollout_field_floor_sigma_max", 1.0))
        if not math.isfinite(floor_sigma_max) or not 0 < floor_sigma_max <= 1:
            raise ValueError("--h3_rollout_field_floor_sigma_max must be finite and lie in (0, 1]")
        floor_sigma_min = float(getattr(args, "h3_rollout_field_floor_sigma_min", 0.0) or 0.0)
        if not math.isfinite(floor_sigma_min) or not 0 <= floor_sigma_min < 1:
            raise ValueError("--h3_rollout_field_floor_sigma_min must be finite and lie in [0, 1)")
        if floor_sigma_min >= floor_sigma_max:
            raise ValueError("--h3_rollout_field_floor_sigma_min must lie below --h3_rollout_field_floor_sigma_max")
        rollout_anchor = float(getattr(args, "h3_rollout_null_anchor_weight", 0.0) or 0.0)
        if not math.isfinite(rollout_anchor) or rollout_anchor < 0:
            raise ValueError("--h3_rollout_null_anchor_weight must be finite and non-negative; 0 disables it")
        if rollout_anchor > 0 and getattr(args, "h3_adapter_prompt_only", False):
            raise ValueError(
                "--h3_rollout_null_anchor_weight holds the student's empty branch, which --h3_adapter_prompt_only "
                "already pins to the frozen one; drop one of the two"
            )
        field_cap = float(getattr(args, "h3_rollout_field_cap", 0.0) or 0.0)
        if field_cap != 0.0 and (not math.isfinite(field_cap) or field_cap <= 1.0):
            raise ValueError("--h3_rollout_field_cap must be finite and above 1 (0 disables it)")
        magnitude_weight = float(getattr(args, "h3_rollout_teacher_magnitude_weight", 1.0))
        if not math.isfinite(magnitude_weight) or not 0.0 <= magnitude_weight <= 1.0:
            raise ValueError("--h3_rollout_teacher_magnitude_weight must lie in [0, 1]; 1 (default) matches the teacher whole")
        if magnitude_weight < 1.0 and field_floor <= 0:
            raise ValueError(
                "--h3_rollout_teacher_magnitude_weight below 1 matches the teacher's field in direction only and leaves "
                "its length to the floor; it needs --h3_rollout_field_floor above 0 (which also supplies the frozen empty "
                "branch the field is measured against)"
            )
        if field_floor <= 0 and (
            getattr(args, "h3_rollout_field_floor_direction", "self") != "self"
            or floor_sigma_max != 1.0
            or floor_sigma_min != 0.0
            or field_cap != 0.0
        ):
            raise ValueError(
                "--h3_rollout_field_floor_direction, --h3_rollout_field_floor_sigma_max, --h3_rollout_field_floor_sigma_min "
                "and --h3_rollout_field_cap shape the field floor and need --h3_rollout_field_floor above 0"
            )
        if (
            field_floor > 0
            and float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0) <= 0
            and float(getattr(args, "h3_rollout_null_anchor_weight", 0.0) or 0.0) <= 0
        ):
            # The floor measures the student's prompted prediction against the
            # FROZEN empty branch. What inference amplifies is the gap to the
            # student's OWN empty branch, and nothing in the floor stops that
            # branch from drifting toward the prompted one; the anchor is what
            # holds it. Without the anchor the floor is a displacement floor on
            # the prompted branch alone, which is a weaker statement.
            logger.warning(
                "--h3_rollout_field_floor holds the prompted prediction's distance from the FROZEN empty branch; the "
                "field inference amplifies is the distance to the student's own empty branch, which only an anchor "
                "(--h3_guidance_null_anchor_weight or --h3_rollout_null_anchor_weight) holds. Without one the floor "
                "does not bound that field"
            )
        # --h3_int8_attention aux composes with the fused teacher: each frozen
        # arm's per-stage context enters the INT8 bracket around its own block
        # calls alone (``_aux_int8_run``), so the student arm keeps the dense
        # kernel while the teacher and floor/anchor arms quantize -- the same
        # per-arm coverage the unfused window gives them.
        if getattr(args, "h3_rollout_fused_teacher", False) and (
            float(getattr(args, "h3_block_sparse_kv_fraction", 0.0) or 0.0) > 0
            or float(getattr(args, "h3_block_sparse_threshold", 0.0) or 0.0) > 0
        ):
            # The block-sparse tile plan is built per packed sequence and stored on
            # the attention modules themselves. The fused pass prepares every arm
            # before it runs the first block, so the plan installed last -- the
            # teacher's, whose privileged sequence is usually the longer one -- is
            # the one every arm's attention would read.
            raise ValueError(
                "--h3_rollout_fused_teacher runs the student and the teacher through one pass over the blocks, whose "
                "block-sparse attention plan is built per sequence and shared by the modules; with "
                "--h3_block_sparse_kv_fraction or --h3_block_sparse_threshold above 0 every arm would attend under "
                "the plan of the arm prepared last. Drop the fusion or the block-sparse attention"
            )
        # Combining rollout supervision with guidance distillation is allowed so
        # inactive rollout steps can still constrain the mid-sigma band where
        # high-sigma rollout stops do not reach. The two never claim one slot: on
        # an ACTIVE step the video target is the teacher's and the guidance
        # correction applies to audio only, which is the half the rollout leaves
        # on its data loss anyway.
        if args.h3_observed_modality is not None:
            raise ValueError(
                "--h3_rollout_supervision generates both modalities from noise, so it has no observed side; "
                "drop --h3_observed_modality"
            )
        conditioning_flags = {
            "--h3_mask_mode/--h3_mask_audio": args.h3_mask_mode != "off" or args.h3_mask_audio,
            "--h3_extension_video_frames/--h3_extension_audio_latents": bool(
                args.h3_extension_video_frames or args.h3_extension_audio_latents
            ),
            "--h3_keyframe_anchors/--h3_keyframe_random_count": bool(args.h3_keyframe_anchors or args.h3_keyframe_random_count),
            "--h3_guide_specs": bool(getattr(args, "h3_guide_specs", "")),
        }
        for flag, configured in conditioning_flags.items():
            if configured:
                raise ValueError(
                    f"{flag} presents part of the target as observed, which a rollout from pure noise has no clean "
                    "latents to build; disable it or drop --h3_rollout_supervision"
                )
        if args.h3_frame_sigma_jitter > 0:
            raise ValueError("--h3_frame_sigma_jitter gives each frame its own noise level, which a rollout state has no room for")
        if args.crepa is not None:
            # CREPA captures activations of one trainable forward per step and
            # holds them until backward. The window's forwards would overwrite the
            # capture the data forward made, silently aligning against the wrong
            # state.
            raise ValueError("--crepa captures one trainable forward per step and cannot be combined with --h3_rollout_supervision")

    @staticmethod
    def _runtime_network_toggle(accelerator, network, requirement: str):
        """Return the ``set_enabled`` of the trainable network for a frozen-base forward."""
        if network is None:
            raise ValueError(f"{requirement} requires a trainable network")
        unwrapped_network = accelerator.unwrap_model(network)
        set_enabled = getattr(unwrapped_network, "set_enabled", None)
        if not callable(set_enabled):
            raise TypeError(f"{requirement} requires a network with set_enabled()")
        is_enabled = getattr(unwrapped_network, "is_enabled", None)

        # Every frozen-base forward in this trainer takes its toggle from here, so
        # recording the requested state on the network is enough for the
        # prompt-only wrapper in ``_predict`` to know whether the adapter is
        # already off and leave it alone.
        def tracked(enabled: bool) -> None:
            unwrapped_network._h3_adapter_enabled = bool(enabled)
            set_enabled(enabled)

        tracked.is_enabled = lambda: (
            bool(is_enabled()) if callable(is_enabled) else bool(getattr(unwrapped_network, "_h3_adapter_enabled", True))
        )
        tracked.network = unwrapped_network

        return tracked

    def _guidance_null_context(self, args, accelerator, network):
        if args.h3_guidance_null_source == "frozen":
            return self._network_enabled(accelerator, network, False, "--h3_guidance_null_source frozen")
        return nullcontext()

    def _inactive_rollout_teachers(self, accelerator, transformer, network, batch, inputs, *, gap: bool, anchor: bool = False):
        presentation = batch if anchor else self._teacher_presentation(batch, include_empty=gap)
        devices = [accelerator.device] if accelerator.device.type == "cuda" else []
        int8_context = getattr(transformer, "int8_attention_context", None)

        def evaluate(branch):
            with (
                torch.random.fork_rng(devices=devices),
                torch.no_grad(),
                int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                self._network_enabled(accelerator, network, False, "--h3_rollout_inactive_supervision"),
                self._privileged_teacher_ema_enabled(not anchor),
            ):
                return self._predict(accelerator, transformer, presentation, inputs, conditioning=branch)

        auxiliary_swap = bool(self.blocks_to_swap) and not getattr(self, "_block_swap_h2d_only", False)
        with self._auxiliary_block_swap(transformer, auxiliary_swap):
            prompted = evaluate("prompt")
            return prompted, evaluate("empty") if gap else None

    @classmethod
    @contextmanager
    def _network_enabled(cls, accelerator, network, enabled: bool, requirement: str):
        """Temporarily toggle the trainable adapter and restore its actual prior state."""
        if network is None:
            raise ValueError(f"{requirement} requires a trainable network")
        unwrapped = accelerator.unwrap_model(network)
        modules = list(getattr(unwrapped, "text_encoder_loras", ())) + list(getattr(unwrapped, "unet_loras", ()))
        module_states = [bool(getattr(module, "enabled", True)) for module in modules]
        is_enabled = getattr(unwrapped, "is_enabled", None)
        prior = bool(is_enabled()) if callable(is_enabled) else bool(getattr(unwrapped, "_h3_adapter_enabled", True))
        toggle = cls._runtime_network_toggle(accelerator, network, requirement)
        toggle(enabled)
        try:
            yield
        finally:
            if modules:
                for module, state in zip(modules, module_states, strict=True):
                    module.enabled = state
                unwrapped._h3_adapter_enabled = all(module_states)
            else:
                toggle(prior)

    @contextmanager
    def _privileged_teacher_ema_enabled(self, enabled: bool):
        teacher = self._privileged_teacher_ema_network
        if teacher is None or not enabled:
            yield
            return
        modules = list(getattr(teacher, "text_encoder_loras", ())) + list(getattr(teacher, "unet_loras", ()))
        prior = [bool(getattr(module, "enabled", True)) for module in modules]
        teacher.set_enabled(True)
        try:
            yield
        finally:
            for module, state in zip(modules, prior, strict=True):
                module.enabled = state

    @staticmethod
    @contextmanager
    def _trainable_block_swap(transformer, active: bool):
        """Return to the TRAINING swap contract for one graph-carrying forward.

        The inverse of ``_auxiliary_block_swap``. The auxiliary section brackets a
        run of no-grad forwards into the cyclic forward-only schedule, which is
        correct for every forward that has no backward -- but the null anchor's
        student pass lives inside that same section and DOES carry a graph. Under
        classic block swap its activations would then be produced under the
        forward-only contract while backward expects the training one, which
        restores the wrong blocks. Bracketing just that forward back costs two
        mode switches and keeps the surrounding no-grad run unchanged.
        """
        if active:
            transformer.switch_block_swap_for_training()
        try:
            yield
        finally:
            if active:
                transformer.switch_block_swap_for_inference()

    @staticmethod
    @contextmanager
    def _auxiliary_block_swap(transformer, active: bool):
        """Run one no-grad forward on the cyclic forward-only swap schedule.

        Classic block swap in training mode leaves the forward prefix on CPU for
        its backward hooks to restore, so an auxiliary forward with no backward
        must enter forward-only mode and return to the training layout before the
        next graph-carrying forward. The rollout interleaves the two, so unlike
        the guidance branch it brackets each auxiliary forward rather than one
        contiguous group.
        """
        if active:
            transformer.switch_block_swap_for_inference()
        try:
            yield
        finally:
            if active:
                transformer.switch_block_swap_for_training()

    def _rollout_state(
        self,
        *,
        video: torch.Tensor | None,
        audio: torch.Tensor | None,
        video_sigma: torch.Tensor,
        audio_sigma: torch.Tensor,
    ) -> H3JointNoisyInputs:
        """One point of a rollout, in the shape ``_predict`` reads.

        The flow targets are ``None`` on purpose: a rollout state has no data
        behind it, so there is no ``x0 - noise`` to point at. Every consumer of
        those fields -- keyframe anchors, guides, masked conditioning, extension
        context -- is rejected at argument time for exactly this reason.
        """
        return H3JointNoisyInputs(
            video=video,
            audio=audio,
            video_target=None,
            audio_target=None,
            video_sigma=video_sigma,
            audio_sigma=audio_sigma,
            video_timestep=1.0 - video_sigma,
            audio_timestep=1.0 - audio_sigma,
        )

    @staticmethod
    def _frozen_arm_context(set_enabled, teacher_network=None):
        """The context a frozen arm of a fused forward is evaluated under.

        Re-entered around every stage of that arm -- its embedding, each of its
        block calls, its final layer -- so it must be cheap and idempotent.
        ``torch.no_grad()`` is what keeps the teacher's activations out of the
        graph, and disabling the adapter is what makes it the frozen base rather
        than a second copy of the student.
        """

        @contextmanager
        def enter():
            with torch.no_grad():
                is_enabled = getattr(set_enabled, "is_enabled", None)
                prior = bool(is_enabled()) if callable(is_enabled) else True
                live_network = getattr(set_enabled, "network", None)
                live_modules = (
                    []
                    if live_network is None
                    else list(getattr(live_network, "text_encoder_loras", ())) + list(getattr(live_network, "unet_loras", ()))
                )
                live_prior = [bool(getattr(module, "enabled", True)) for module in live_modules]
                teacher_modules = (
                    []
                    if teacher_network is None
                    else list(getattr(teacher_network, "text_encoder_loras", ())) + list(getattr(teacher_network, "unet_loras", ()))
                )
                teacher_prior = [bool(getattr(module, "enabled", True)) for module in teacher_modules]
                try:
                    set_enabled(False)
                    if teacher_network is not None:
                        teacher_network.set_enabled(True)
                    yield
                finally:
                    if teacher_network is not None:
                        for module, state in zip(teacher_modules, teacher_prior, strict=True):
                            module.enabled = state
                    if live_modules:
                        for module, state in zip(live_modules, live_prior, strict=True):
                            module.enabled = state
                        live_network._h3_adapter_enabled = all(live_prior)
                    else:
                        set_enabled(prior)

        return enter

    @contextmanager
    def _audio_preservation_backend_layout(self):
        """Force a pure FL2VA dual-route layout while an audio-preservation arm packs.

        The arm is a data-free ``[text | audio]`` T2VA sequence regardless of the
        run's training mode, so ref2va, ref2va_omni and non-default reference
        routes must not reach its packing. The original values are restored even
        when the build raises.
        """
        backend = self.backend
        original_mode = getattr(backend, "mode", None)
        original_route = getattr(backend, "reference_route", None)
        backend.mode = "fl2va"
        backend.reference_route = "dual"
        try:
            yield
        finally:
            backend.mode = original_mode
            backend.reference_route = original_route

    def _audio_preservation_arm_build(self, fork_devices: list, cpu_rng: torch.Tensor, cuda_rng: list, set_enabled):
        """One fresh build context per invocation for an audio-preservation fused arm.

        The RNG fork replays the primary arm's entry state, so the student and
        frozen arms draw identical stochastic conditioning rows, and restoring on
        exit keeps the ambient stream exactly where the unfused primary forward
        alone would have left it. ``set_enabled`` is the network toggle for the
        frozen arm and ``None`` for the graph-carrying student.
        """

        @contextmanager
        def combined():
            if set_enabled is None:
                inner = _forked_build_replay(fork_devices, cpu_rng, cuda_rng)
            else:
                inner = _forked_frozen_build(fork_devices, set_enabled, cpu_rng, cuda_rng)
            with inner, self._audio_preservation_backend_layout():
                yield

        return combined

    @staticmethod
    def _one_audio_preservation_item(batch: dict, key: str, *, expected_ndim: int) -> torch.Tensor:
        if key not in batch:
            raise KeyError(f"MiniMax H3 training cache is missing {key}")
        value = batch[key]
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError(f"H3 {key} must contain exactly one batch item")
            value = value[0]
        elif isinstance(value, torch.Tensor) and value.ndim == expected_ndim + 1 and value.shape[0] == 1:
            value = value[0]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"H3 {key} must be a tensor or one-element tensor sequence")
        if value.ndim != expected_ndim:
            raise ValueError(f"H3 {key} must have {expected_ndim} dimensions after selecting one batch item")
        return value

    def _audio_preservation_arms(self, args, accelerator, transformer, network, batch, video_latents):
        """Build the student and frozen arms of the synthetic ``[text | audio]`` preservation pair.

        Everything about the pair is data-free: the clean audio latents, the noise
        and the sigma are drawn from the arm's private CPU generator, so neither
        the global torch stream nor any CUDA stream advances, and the batch is a
        minimal t2va presentation of the current item's caption with every visual,
        one-frame, keyframe, reference and control row stripped.
        """
        unwrapped = accelerator.unwrap_model(transformer)
        config = getattr(unwrapped, "config", None)
        audio_channels = int(getattr(config, "audio_in_channels", 32))
        patch_size = tuple(getattr(config, "patch_size", VIDEO_DIT_PATCH_SIZE))
        frames = int(getattr(args, "h3_audio_preservation_frames", 56))
        num_audio_latents = temporal_shape(frames).audio_latent_frames
        device = accelerator.device
        latent_dtype = self.dit_dtype
        generator = self._audio_preservation_noise_stream(accelerator)
        shape = (1, 2, audio_channels, num_audio_latents)
        z0 = torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=latent_dtype)
        eps = torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=latent_dtype)
        u = torch.rand((1,), generator=generator, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4).to(device=device)
        inputs = prepare_joint_noisy_inputs(
            None,
            z0,
            None,
            eps,
            u,
            video_shift=float(args.h3_shift_video),
            audio_shift=float(args.h3_shift_audio),
        )

        text_hidden = self._one_audio_preservation_item(batch, H3_TEXT_HIDDEN_KEY, expected_ndim=2)
        text_tags = None
        if H3_TEXT_TOKEN_TAGS_KEY in batch:
            text_tags = self._one_audio_preservation_item(batch, H3_TEXT_TOKEN_TAGS_KEY, expected_ndim=1)
        if text_tags is not None:
            # Strip the Qwen <Picture>/<Video> rows fl2va/i2va/ref2va caches carry:
            # the arm is a pure T2VA text presentation, so only TEXT-tagged rows
            # survive. A degenerate all-visual cache has no text rows to condition
            # on and skips the arm cleanly instead of packing visual rows.
            keep = text_tags == int(MiniMaxH3TokenTag.TEXT)
            if not bool(keep.any()):
                return None, None
            text_hidden = text_hidden[keep]
            text_tags = text_tags[keep]
        if video_latents is not None:
            latent_height, latent_width = (int(value) for value in video_latents.shape[-2:])
        elif H3_VIDEO_GEOMETRY_KEY in batch:
            geometry = self._one_audio_preservation_item(batch, H3_VIDEO_GEOMETRY_KEY, expected_ndim=1)
            latent_height, latent_width = int(geometry[0]), int(geometry[1])
        else:
            latent_height, latent_width = 30, 52
        patch_h, patch_w = int(patch_size[-2]), int(patch_size[-1])
        latent_height = max(patch_h, (latent_height // patch_h) * patch_h)
        latent_width = max(patch_w, (latent_width // patch_w) * patch_w)
        audio_batch = {
            H3_TEXT_HIDDEN_KEY: [text_hidden],
            H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"], dtype=torch.long)],
            H3_VIDEO_GEOMETRY_KEY: [torch.tensor([latent_height, latent_width], dtype=torch.long)],
        }
        if text_tags is not None:
            audio_batch[H3_TEXT_TOKEN_TAGS_KEY] = [text_tags]
        # The cache identity keys the packer validates against the backend, when
        # the primary cache carries them. One-frame, keyframe, reference and
        # Qwen-control visuals keys are deliberately omitted: the arm must stay a
        # pure [text | audio] layout even for image or reference training runs.
        for key in (H3_MAX_CAPTION_TOKENS_KEY, H3_TEXT_VISUAL_MAX_PIXELS_KEY):
            if key in batch:
                audio_batch[key] = batch[key]

        call = {
            "batch": audio_batch,
            "video_hidden_states": None,
            "audio_hidden_states": inputs.audio.to(device=device, dtype=latent_dtype),
            "video_timestep": inputs.video_timestep.to(device),
            "audio_timestep": inputs.audio_timestep.to(device),
            "conditioning": "prompt",
        }
        set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_audio_preservation_loss_weight")
        fork_devices = [device] if device.type == "cuda" else []
        entry_cpu_rng = torch.get_rng_state()
        entry_cuda_rng = [torch.cuda.get_rng_state(fork_device) for fork_device in fork_devices]
        student = H3FusedArm(
            call=call,
            build=self._audio_preservation_arm_build(fork_devices, entry_cpu_rng, entry_cuda_rng, None),
            run=lambda: torch.random.fork_rng(devices=fork_devices),
        )
        frozen = H3FusedArm(
            call=call,
            build=self._audio_preservation_arm_build(fork_devices, entry_cpu_rng, entry_cuda_rng, set_enabled),
            run=self._frozen_arm_context(set_enabled),
        )
        return student, frozen

    def _fused_rollout_pair(
        self,
        accelerator: Accelerator,
        transformer,
        batch: dict,
        teacher_presentation: dict,
        state,
        *,
        conditioning: str,
        set_enabled,
        fork_devices: list,
        frozen_base: bool = False,
        frozen_empty: bool = False,
        student_empty: bool = False,
    ) -> list[H3ModelPrediction]:
        """One supervised sub-step evaluated in a single pass over the blocks.

        Returns ``[student, teacher]``, followed by the frozen base's prompted and
        empty predictions at the same state when ``frozen_base`` is set: the two
        arms ``--h3_rollout_field_floor`` reads, riding the same block loop.

        The student and the teacher pack different sequences -- the privileged
        presentation is the longer one, which is the entire point of it -- so they
        cannot share a batch axis. They share the *block loop* instead: each
        swapped block is streamed from CPU once and both arms consume it before it
        is released, which is where the time goes under ``--blocks_to_swap``.

        The two arms never touch each other's tensors, so attention is isolated by
        construction rather than by a mask, and nothing about either arm's own
        attention changes. The teacher arm's rows stay out of the graph because
        its whole evaluation -- embedding, blocks, final layer -- runs inside
        ``torch.no_grad()`` with the adapter off.

        No auxiliary block-swap bracket is taken here on purpose: the fused call
        runs on the *training* layout that the student's graph-carrying arm needs,
        and the teacher simply rides it. That is the bracket the unfused path pays
        twice per sub-step and this one pays not at all.
        """
        run = self._frozen_arm_context(set_enabled)
        int8_context = getattr(transformer, "int8_attention_context", None)
        if callable(int8_context) and getattr(transformer, "int8_attention_mode", "off") == "aux":
            # INT8 on the auxiliary arms only: ``run`` is re-entered around every
            # stage of exactly the arms it is attached to, so the kernel flag
            # toggles per attention call of the teacher and floor/anchor arms
            # alone -- the same coverage the unfused window gives those arms.
            # The student and its empty branch keep the dense kernel.
            run = _aux_int8_run(run, int8_context)
        entry_cpu_rng = torch.get_rng_state()
        entry_cuda_rng = [torch.cuda.get_rng_state(device) for device in fork_devices]
        student = H3FusedArm(call=self._predict_call(accelerator, batch, state, conditioning=conditioning))
        teacher = H3FusedArm(
            call=self._predict_call(
                accelerator,
                teacher_presentation,
                state,
                # The teacher's privilege lives in its prompt presentation; there
                # is no privileged null branch, so an active step is always a
                # prompted one.
                conditioning="prompt",
            ),
            # Forking the RNG leaves the teacher's stochastic conditioning
            # identical to the student's at this state, so the pair describes one
            # state and not two. It brackets the teacher's packed-sequence build,
            # which is the only stage that draws; the block loop draws nothing,
            # which is why ``run`` must not fork and does not.
            build=lambda: _forked_frozen_build(fork_devices, set_enabled, entry_cpu_rng, entry_cuda_rng),
            run=run,
        )
        arms = [student, teacher]
        # Frozen arms after the pair: the base's prompted and empty predictions
        # for the floor, or the empty one alone for the rollout anchor.
        frozen_branches = ("prompt", "empty") if frozen_base else (("empty",) if frozen_empty else ())
        arms.extend(
            H3FusedArm(
                call=self._predict_call(accelerator, batch, state, conditioning=branch),
                build=lambda: _forked_frozen_build(fork_devices, set_enabled, entry_cpu_rng, entry_cuda_rng),
                run=run,
            )
            for branch in frozen_branches
        )
        if student_empty:
            # Graded, adapter on: the student's own empty branch at this state.
            arms.append(
                H3FusedArm(
                    call=self._predict_call(accelerator, batch, state, conditioning="empty"),
                    build=lambda: _forked_build_replay(fork_devices, entry_cpu_rng, entry_cuda_rng),
                )
            )
        return self._predict_fused(accelerator, transformer, arms)

    def _fused_depth_zero_arms(self, accelerator, transformer, network, batch, inputs, *, gap: bool, anchor: bool = False):
        """Evaluate inactive depth-zero supervision in one actual fused traversal."""
        presentation = batch if anchor else self._teacher_presentation(batch, include_empty=gap)
        devices = [accelerator.device] if accelerator.device.type == "cuda" else []
        set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_rollout_inactive_supervision")
        teacher_ema = None if anchor else self._privileged_teacher_ema_network
        run = self._frozen_arm_context(set_enabled, teacher_ema)
        int8_context = getattr(transformer, "int8_attention_context", None)
        if callable(int8_context) and getattr(transformer, "int8_attention_mode", "off") == "aux":
            run = _aux_int8_run(run, int8_context)
        entry_cpu_rng = torch.get_rng_state()
        entry_cuda_rng = [torch.cuda.get_rng_state(device) for device in devices]
        arms = [H3FusedArm(call=self._predict_call(accelerator, batch, inputs, conditioning="prompt"))]
        if gap:
            arms.append(
                H3FusedArm(
                    call=self._predict_call(accelerator, batch, inputs, conditioning="empty"),
                    build=lambda: _forked_build_replay(devices, entry_cpu_rng, entry_cuda_rng),
                )
            )
        arms.append(
            H3FusedArm(
                call=self._predict_call(accelerator, presentation, inputs, conditioning="prompt"),
                build=lambda: _forked_frozen_build(devices, set_enabled, entry_cpu_rng, entry_cuda_rng, teacher_ema),
                run=run,
            )
        )
        if gap:
            arms.append(
                H3FusedArm(
                    call=self._predict_call(accelerator, presentation, inputs, conditioning="empty"),
                    build=lambda: _forked_frozen_build(devices, set_enabled, entry_cpu_rng, entry_cuda_rng, teacher_ema),
                    run=run,
                )
            )
        return self._predict_fused(accelerator, transformer, arms)

    def _teacher_presentation(self, batch: dict, *, include_empty: bool = False) -> dict:
        """The privileged teacher's conditioning, presented through this batch.

        The reference bundle is the teacher's under variant B and empty under
        variant A; either way the target latents stay the student's, so the two
        arms are always compared at one and the same state -- which is what makes
        the supervision a statement about the model rather than about two
        different clips.
        """
        if self._rollout_teacher is None:
            raise RuntimeError("--h3_rollout_supervision was configured without a teacher cache")
        item_key = batch_item_key(batch)
        presentation = teacher_batch(
            batch,
            self._rollout_teacher.entries(item_key),
            self._rollout_teacher.reference_entries(item_key),
        )
        if include_empty:
            for key, tensor in self._rollout_teacher.empty_entries(item_key).items():
                presentation[key] = [tensor]
        return presentation

    def _rollout_supervision(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        transformer,
        network,
        batch: dict,
        *,
        video_latents: torch.Tensor | None,
        audio_latents: torch.Tensor | None,
        video_shift: float,
        audio_shift: float,
        conditioning: str,
        auxiliary_block_swap: bool,
    ) -> tuple[
        list[tuple[H3ModelPrediction, H3ModelPrediction]],
        float,
        list[torch.Tensor],
        list[tuple[H3ModelPrediction | None, H3ModelPrediction]] | None,
        list[H3ModelPrediction] | None,
    ]:
        """Roll the student's own sampler out from noise and supervise the tail.

        Returns one ``(student, teacher)`` prediction pair per supervision
        sub-step, the unshifted base sigma the rollout stopped at, each
        sub-step's shifted video sigma so the loss can weight on the noise level
        it was actually taken at rather than the data step's, and -- under
        ``--h3_rollout_field_floor`` or ``--h3_rollout_null_anchor_weight`` -- one
        ``(base_prompted, base_empty)`` pair of frozen predictions per sub-step at
        that same state (``base_prompted`` is ``None`` when only the anchor asked),
        else ``None``; and under the rollout anchor the student's own graded
        empty-prompt prediction per sub-step, else ``None``.
        Both branches of every pair are evaluated at the SAME state:
        the student with the ordinary conditioning it trains under, the teacher --
        the frozen base, adapter disabled -- with the privileged presentation that
        also shows the conditioner frames of the target clip.

        Cost, per active step: ``steps`` no-grad forwards to reach the supervised
        state -- walked by the student (on-policy, default) or by the frozen
        privileged teacher (``--h3_rollout_prefix teacher``) -- then ``window``
        grad forwards and ``window`` no-grad teacher forwards. Gradient checkpointing applies to the grad forwards without
        anything extra: the transformer gates its checkpoint wrapper on
        ``torch.is_grad_enabled()``, which is exactly what separates the two
        populations here.

        ``--h3_rollout_fused_teacher`` folds each sub-step's two forwards into one
        pass over the blocks. It changes no arithmetic -- both arms compute what
        they computed before, bit for bit -- only the order the weights are
        touched in, which is what ``--blocks_to_swap`` charges for.
        """
        teacher_presentation = self._teacher_presentation(batch)
        set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_rollout_supervision")
        int8_context = getattr(transformer, "int8_attention_context", None)
        fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
        field_floor = float(getattr(args, "h3_rollout_field_floor", 0.0) or 0.0) > 0
        rollout_anchor = float(getattr(args, "h3_rollout_null_anchor_weight", 0.0) or 0.0) > 0
        if field_floor or rollout_anchor:
            missing_empty = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
            if missing_empty:
                raise ValueError(
                    "--h3_rollout_field_floor evaluates the frozen base's EMPTY branch at every supervised state and "
                    "needs the empty presentation in the student's text cache; re-cache with --cache_guidance_empty "
                    f"(missing {', '.join(missing_empty)})"
                )

        stop_sigma = self._draw_rollout_stop_sigma(args, video_shift)
        base = torch.tensor(rollout_base_sigmas(stop_sigma, args.h3_rollout_steps, args.h3_rollout_window), dtype=torch.float32)
        # Each modality rides its own shift off the shared unshifted coordinate,
        # exactly as a data step does, so the joint rollout stays synchronized.
        video_sigmas = shift_sigma(base, video_shift)
        audio_sigmas = shift_sigma(base, audio_shift)

        video_state = None if video_latents is None else self._slot_coupled_noise(args, batch, self._rollout_noise(video_latents))
        audio_state = None if audio_latents is None else self._rollout_noise(audio_latents)

        def state_at(index: int) -> H3JointNoisyInputs:
            return self._rollout_state(
                video=video_state,
                audio=audio_state,
                video_sigma=video_sigmas[index : index + 1],
                audio_sigma=audio_sigmas[index : index + 1],
            )

        def advance(index: int, velocity: H3ModelPrediction) -> None:
            nonlocal video_state, audio_state
            if index + 1 >= base.shape[0]:
                return
            if video_state is not None:
                video_state = euler_advance(video_state, velocity.video, float(video_sigmas[index]), float(video_sigmas[index + 1]))
            if audio_state is not None:
                audio_state = euler_advance(audio_state, velocity.audio, float(audio_sigmas[index]), float(audio_sigmas[index + 1]))

        # Reaching the supervised state costs nothing but forwards: the prefix
        # policy is the current model, adapter included (on-policy), or the frozen
        # privileged teacher under --h3_rollout_prefix teacher, and none of it is
        # differentiated through. The whole prefix shares one swap bracket because
        # it is contiguous; the window below cannot, since its trainable forwards
        # must run on the training layout.
        teacher_prefix = getattr(args, "h3_rollout_prefix", "student") == "teacher"
        with (
            self._auxiliary_block_swap(transformer, auxiliary_block_swap),
            torch.no_grad(),
            int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
        ):
            if teacher_prefix:
                # The frozen privileged teacher walks to the anchor states; the
                # student's window below refines them. Its stochastic conditioning
                # draws are forked away from the student's stream, as for every
                # other frozen forward.
                with torch.random.fork_rng(devices=fork_devices):
                    try:
                        set_enabled(False)
                        for index in range(args.h3_rollout_steps):
                            advance(
                                index,
                                self._predict(
                                    accelerator,
                                    transformer,
                                    teacher_presentation,
                                    state_at(index),
                                    conditioning="prompt",
                                    role="rollout",
                                ),
                            )
                    finally:
                        set_enabled(True)
            else:
                for index in range(args.h3_rollout_steps):
                    advance(
                        index,
                        self._predict(accelerator, transformer, batch, state_at(index), conditioning=conditioning, role="rollout"),
                    )

        fused = bool(getattr(args, "h3_rollout_fused_teacher", False))
        pairs: list[tuple[H3ModelPrediction, H3ModelPrediction]] = []
        bases: list[tuple[H3ModelPrediction | None, H3ModelPrediction]] = []
        student_empties: list[H3ModelPrediction] = []
        for index in range(args.h3_rollout_steps, base.shape[0]):
            state = state_at(index)
            if fused:
                student, teacher, *frozen = self._fused_rollout_pair(
                    accelerator,
                    transformer,
                    batch,
                    teacher_presentation,
                    state,
                    conditioning=conditioning,
                    set_enabled=set_enabled,
                    fork_devices=fork_devices,
                    frozen_base=field_floor,
                    frozen_empty=rollout_anchor and not field_floor,
                    student_empty=rollout_anchor,
                )
                if rollout_anchor:
                    student_empties.append(frozen.pop())
                if field_floor:
                    bases.append((frozen[0], frozen[1]))
                elif rollout_anchor:
                    bases.append((None, frozen[0]))
            else:
                # Captured BEFORE the student runs, then replayed for the teacher.
                # ``fork_rng`` alone would only restore the state the student left
                # behind, so the teacher would draw the CONTINUATION of the
                # student's sequence rather than the same one, and any stochastic
                # conditioning would differ between the two halves of a pair that
                # is supposed to describe a single state.
                entry_cpu_rng = torch.get_rng_state()
                entry_cuda_rng = [torch.cuda.get_rng_state(device) for device in fork_devices]
                student = self._predict(accelerator, transformer, batch, state, conditioning=conditioning)
                if rollout_anchor:
                    # The student's own empty branch at the same state, graded and
                    # with the adapter on; its conditioning draws replay the entry
                    # RNG so the arm describes this state and not the next.
                    with torch.random.fork_rng(devices=fork_devices):
                        torch.set_rng_state(entry_cpu_rng)
                        for device, rng_state in zip(fork_devices, entry_cuda_rng):
                            torch.cuda.set_rng_state(rng_state, device)
                        student_empties.append(self._predict(accelerator, transformer, batch, state, conditioning="empty"))
                with (
                    torch.random.fork_rng(devices=fork_devices),
                    self._auxiliary_block_swap(transformer, auxiliary_block_swap),
                    torch.no_grad(),
                    int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                ):
                    torch.set_rng_state(entry_cpu_rng)
                    for device, rng_state in zip(fork_devices, entry_cuda_rng):
                        torch.cuda.set_rng_state(rng_state, device)
                    # Disabled inside the try, so a failure in the toggle itself
                    # still reaches the restore rather than leaving the adapter in
                    # whatever state it stopped in.
                    try:
                        set_enabled(False)
                        teacher = self._predict(
                            accelerator,
                            transformer,
                            teacher_presentation,
                            state,
                            # The teacher's privilege lives in its prompt
                            # presentation; there is no privileged null branch, so
                            # an active step is always a prompted one (enforced by
                            # the caller, which skips a caption-dropout step).
                            conditioning="prompt",
                        )
                        if field_floor or rollout_anchor:
                            # The frozen arms describe the same state as the pair
                            # above, so each replays the entry RNG the way the
                            # teacher did rather than continuing its draws.
                            frozen = {}
                            for branch in ("prompt", "empty") if field_floor else ("empty",):
                                torch.set_rng_state(entry_cpu_rng)
                                for device, rng_state in zip(fork_devices, entry_cuda_rng):
                                    torch.cuda.set_rng_state(rng_state, device)
                                frozen[branch] = self._predict(accelerator, transformer, batch, state, conditioning=branch)
                            bases.append((frozen.get("prompt"), frozen["empty"]))
                    finally:
                        set_enabled(True)
            pairs.append((student, teacher))
            # Stop-grad on the advance: the window supervises m independent states,
            # not a differentiable m-step unroll, whose graph would grow with m and
            # whose gradient would flow through states the teacher never scored.
            advance(
                index,
                H3ModelPrediction(
                    video=None if student.video is None else student.video.detach(),
                    audio=None if student.audio is None else student.audio.detach(),
                ),
            )
        window = slice(args.h3_rollout_steps, base.shape[0])
        return (
            pairs,
            stop_sigma,
            [video_sigmas[window][index : index + 1] for index in range(len(pairs))],
            bases if (field_floor or rollout_anchor) else None,
            student_empties if rollout_anchor else None,
        )

    def _rollout_state_loss_terms(
        self,
        args,
        student,
        teacher,
        base_pair,
        student_empty,
        sigma,
        audio_prediction,
        audio_target,
        video_mask,
        audio_mask,
        video_sample_weight,
        audio_sample_weight,
        video_weight,
        audio_weight,
    ):
        """Build every differentiable term for one supervised rollout state."""
        magnitude_weight = float(getattr(args, "h3_rollout_teacher_magnitude_weight", 1.0))
        decompose = magnitude_weight < 1.0 and base_pair is not None
        base_prompt, base_empty = base_pair if base_pair is not None else (None, None)
        scored_video = student.video
        magnitude_term = None
        length_sum = torch.zeros((), device=student.video.device)
        length_count = torch.zeros((), device=student.video.device)
        if decompose:
            scored_video, _gap, _authored, ratio, directed_valid = self._directed_field_residual(
                student.video, teacher.video, base_empty.video, video_mask
            )
            empty = base_empty.video.detach()
            student_field = student.video - empty
            student_length, _ = self._masked_field_lengths(student_field, video_mask)
            teacher_length, _ = self._masked_field_lengths((teacher.video - empty).detach(), video_mask)
            eps = torch.finfo(torch.float32).eps * 64
            radial_scale = (teacher_length / student_length.clamp_min(eps)).detach()
            shape = (-1,) + (1,) * (student_field.dim() - 1)
            radial_target = empty + (student_field.detach().float() * radial_scale.reshape(shape)).to(student.video.dtype)
            radial_target = torch.where(directed_valid.reshape(shape), radial_target, teacher.video.detach())
            magnitude_term = (
                magnitude_weight
                * joint_prediction_loss(
                    H3ModelPrediction(student.video, audio_prediction),
                    H3ModelPrediction(radial_target, None if audio_prediction is None else audio_prediction.detach()),
                    video_mask=video_mask,
                    audio_mask=audio_mask,
                    video_sample_weight=video_sample_weight,
                    audio_sample_weight=audio_sample_weight,
                    balance=args.h3_loss_balance,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=video_weight,
                    audio_weight=audio_weight,
                ).loss
            )
            length_sum = (ratio * directed_valid.to(ratio.dtype)).sum().detach()
            length_count = directed_valid.sum().detach()
        teacher_result = joint_prediction_loss(
            H3ModelPrediction(scored_video, audio_prediction),
            H3ModelPrediction(teacher.video, audio_target),
            video_mask=video_mask,
            audio_mask=audio_mask,
            video_sample_weight=video_sample_weight,
            audio_sample_weight=audio_sample_weight,
            balance=args.h3_loss_balance,
            mask_normalization=args.h3_loss_mask_normalization,
            video_weight=video_weight,
            audio_weight=audio_weight,
        )
        null_anchor_term = None
        if student_empty is not None:
            null_anchor_term = (
                float(args.h3_rollout_null_anchor_weight)
                * joint_prediction_loss(
                    student_empty,
                    base_empty,
                    video_mask=video_mask,
                    audio_mask=audio_mask,
                    video_sample_weight=video_sample_weight,
                    audio_sample_weight=audio_sample_weight,
                    balance=args.h3_loss_balance,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=video_weight,
                    audio_weight=audio_weight,
                ).loss
            )
        floor_ratio = floor_valid = None
        diagnostics = None
        if base_prompt is not None:
            empty = base_empty.video.detach()
            adapted = student.video - empty
            base_field = base_prompt.video - empty
            if getattr(args, "h3_rollout_field_floor_direction", "self") == "teacher":
                floor_ratio, floor_valid = self._field_projection_ratio(adapted, base_field, teacher.video - empty, video_mask)
            else:
                floor_ratio, floor_valid = self._field_length_ratio(adapted, base_field, video_mask)
            with torch.no_grad():
                teacher_field = teacher.video - base_empty.video
                base_gap = self._masked_rms(base_prompt.video - student.video.detach(), video_mask)
                diagnostics = {
                    "cos": self._masked_cosine(teacher_field, base_field, video_mask),
                    "ratio": None
                    if base_gap <= 0
                    else self._masked_rms(teacher.video - student.video.detach(), video_mask) / base_gap,
                }
        return {
            "teacher_result": teacher_result,
            "magnitude_term": magnitude_term,
            "length_sum": length_sum,
            "length_count": length_count,
            "null_anchor_term": null_anchor_term,
            "floor_ratio": floor_ratio,
            "floor_valid": floor_valid,
            "diagnostics": diagnostics,
            "sigma": sigma,
        }

    def _classic_staged_rollout_supervision(
        self,
        args,
        accelerator,
        transformer,
        network,
        batch,
        *,
        video_latents,
        audio_latents,
        video_shift,
        audio_shift,
        conditioning,
        video_mask,
        audio_mask,
        audio_sample_weight,
        video_weight,
        audio_weight,
        auxiliary_backward_scale,
    ):
        """Apply a classic block-swap rollout one live traversal at a time.

        Classic swap cannot retain several transformer graphs: a later traversal
        repoints the streamed parameter slots needed by a pending backward.  The
        no-grad probes below consume each state's stochastic-conditioning slot,
        teachers replay that slot under a fork, and the live student replays it
        once more and is backpropagated before the next live traversal.
        """
        teacher_presentation = self._teacher_presentation(batch)
        set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_rollout_supervision")
        int8_context = getattr(transformer, "int8_attention_context", None)
        devices = [accelerator.device] if accelerator.device.type == "cuda" else []
        field_floor_weight = float(getattr(args, "h3_rollout_field_floor", 0.0) or 0.0)
        anchor_weight = float(getattr(args, "h3_rollout_null_anchor_weight", 0.0) or 0.0)
        magnitude_weight = float(getattr(args, "h3_rollout_teacher_magnitude_weight", 1.0))
        needs_base = field_floor_weight > 0 or magnitude_weight < 1.0
        needs_empty = needs_base or anchor_weight > 0

        stop_sigma = self._draw_rollout_stop_sigma(args, video_shift)
        base = torch.tensor(rollout_base_sigmas(stop_sigma, args.h3_rollout_steps, args.h3_rollout_window), dtype=torch.float32)
        video_sigmas = shift_sigma(base, video_shift)
        audio_sigmas = shift_sigma(base, audio_shift)
        video_state = None if video_latents is None else self._slot_coupled_noise(args, batch, self._rollout_noise(video_latents))
        audio_state = None if audio_latents is None else self._rollout_noise(audio_latents)

        def state_at(index):
            return self._rollout_state(
                video=video_state,
                audio=audio_state,
                video_sigma=video_sigmas[index : index + 1],
                audio_sigma=audio_sigmas[index : index + 1],
            )

        def advance(index, prediction):
            nonlocal video_state, audio_state
            if index + 1 >= base.shape[0]:
                return
            if video_state is not None:
                video_state = euler_advance(
                    video_state, prediction.video, float(video_sigmas[index]), float(video_sigmas[index + 1])
                )
            if audio_state is not None:
                audio_state = euler_advance(
                    audio_state, prediction.audio, float(audio_sigmas[index]), float(audio_sigmas[index + 1])
                )

        teacher_prefix = getattr(args, "h3_rollout_prefix", "student") == "teacher"
        with (
            self._auxiliary_block_swap(transformer, True),
            torch.no_grad(),
            int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
        ):
            if teacher_prefix:
                with torch.random.fork_rng(devices=devices):
                    try:
                        set_enabled(False)
                        for index in range(args.h3_rollout_steps):
                            advance(
                                index,
                                self._predict(
                                    accelerator,
                                    transformer,
                                    teacher_presentation,
                                    state_at(index),
                                    conditioning="prompt",
                                    role="rollout",
                                ),
                            )
                    finally:
                        set_enabled(True)
            else:
                for index in range(args.h3_rollout_steps):
                    advance(
                        index,
                        self._predict(accelerator, transformer, batch, state_at(index), conditioning=conditioning, role="rollout"),
                    )

        records = []
        for index in range(args.h3_rollout_steps, base.shape[0]):
            state = state_at(index)
            cpu_rng = torch.get_rng_state()
            cuda_rng = [torch.cuda.get_rng_state(device) for device in devices]
            with (
                self._auxiliary_block_swap(transformer, True),
                torch.no_grad(),
            ):
                probe = self._predict(accelerator, transformer, batch, state, conditioning=conditioning)

            def frozen(presentation, branch):
                with (
                    torch.random.fork_rng(devices=devices),
                    self._auxiliary_block_swap(transformer, True),
                    torch.no_grad(),
                    int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                ):
                    torch.set_rng_state(cpu_rng)
                    for device, rng in zip(devices, cuda_rng, strict=True):
                        torch.cuda.set_rng_state(rng, device)
                    try:
                        set_enabled(False)
                        return self._predict(accelerator, transformer, presentation, state, conditioning=branch)
                    finally:
                        set_enabled(True)

            teacher = frozen(teacher_presentation, "prompt")
            base_prompt = frozen(batch, "prompt") if needs_base else None
            base_empty = frozen(batch, "empty") if needs_empty else None
            records.append((index, state, cpu_rng, cuda_rng, probe, teacher, base_prompt, base_empty))
            advance(
                index,
                H3ModelPrediction(
                    None if probe.video is None else probe.video.detach(),
                    None if probe.audio is None else probe.audio.detach(),
                ),
            )

        window = float(len(records))
        # The floor's denominator is independent of the live prompt values.  Find
        # it from the probes so each serialized backward receives its exact share
        # of the original across-window reduction.
        floor_valid = []
        if field_floor_weight > 0:
            along_teacher = getattr(args, "h3_rollout_field_floor_direction", "self") == "teacher"
            sigma_max = float(getattr(args, "h3_rollout_field_floor_sigma_max", 1.0))
            sigma_min = float(getattr(args, "h3_rollout_field_floor_sigma_min", 0.0) or 0.0)
            for index, _state, _cpu, _cuda, probe, teacher, base_prompt, base_empty in records:
                adapted = probe.video - base_empty.video
                base_field = base_prompt.video - base_empty.video
                measured = (
                    self._field_projection_ratio(adapted, base_field, teacher.video - base_empty.video, video_mask)
                    if along_teacher
                    else self._field_length_ratio(adapted, base_field, video_mask)
                )
                valid = measured[1]
                if not sigma_min <= float(video_sigmas[index]) <= sigma_max:
                    valid = torch.zeros_like(valid)
                floor_valid.append(valid)
            floor_denominator = sum(flag.to(torch.float32).sum() for flag in floor_valid).clamp_min(1.0)
        else:
            floor_denominator = None

        teacher_total = torch.zeros((), device=accelerator.device)
        teacher_video_total = torch.zeros((), device=accelerator.device)
        magnitude_total = torch.zeros((), device=accelerator.device)
        anchor_total = torch.zeros((), device=accelerator.device)
        floor_total = torch.zeros((), device=accelerator.device)
        length_numerator = torch.zeros((), device=accelerator.device)
        length_count = torch.zeros((), device=accelerator.device)
        floor_numerator = torch.zeros((), device=accelerator.device)
        floor_count = torch.zeros((), device=accelerator.device)
        diagnostic_cos = []
        diagnostic_ratio = []
        fused = bool(getattr(args, "h3_rollout_fused_teacher", False))
        for record_index, (index, state, cpu_rng, cuda_rng, _probe, teacher, base_prompt, base_empty) in enumerate(records):
            state_sigma = video_sigmas[index : index + 1]
            sample_weight = self._sample_weight(args, state_sigma)

            def replay_rng():
                torch.set_rng_state(cpu_rng)
                for device, rng in zip(devices, cuda_rng, strict=True):
                    torch.cuda.set_rng_state(rng, device)

            if anchor_weight > 0 and not fused:
                with torch.random.fork_rng(devices=devices):
                    replay_rng()
                    student_empty = self._predict(accelerator, transformer, batch, state, conditioning="empty")
                    anchor_terms = self._rollout_state_loss_terms(
                        args,
                        _probe,
                        teacher,
                        (base_prompt, base_empty),
                        student_empty,
                        state_sigma,
                        student_empty.audio.detach() if student_empty.audio is not None else None,
                        student_empty.audio.detach() if student_empty.audio is not None else None,
                        video_mask,
                        audio_mask,
                        sample_weight,
                        audio_sample_weight,
                        video_weight,
                        audio_weight,
                    )
                    anchor = anchor_terms["null_anchor_term"] / window
                    self._internal_backward(accelerator, anchor * auxiliary_backward_scale)
                    anchor_total = anchor_total + anchor.detach()

            with torch.random.fork_rng(devices=devices):
                replay_rng()
                student_empty = None
                if fused:
                    student, teacher, *siblings = self._fused_rollout_pair(
                        accelerator,
                        transformer,
                        batch,
                        teacher_presentation,
                        state,
                        conditioning=conditioning,
                        set_enabled=set_enabled,
                        fork_devices=devices,
                        frozen_base=needs_base,
                        frozen_empty=anchor_weight > 0 and not needs_base,
                        student_empty=anchor_weight > 0,
                    )
                    if anchor_weight > 0:
                        student_empty = siblings.pop()
                    if needs_base:
                        base_prompt, base_empty = siblings
                    elif anchor_weight > 0:
                        base_empty = siblings[0]
                else:
                    student = self._predict(accelerator, transformer, batch, state, conditioning=conditioning)
                zero_audio = student.audio.detach() if student.audio is not None else None
                terms = self._rollout_state_loss_terms(
                    args,
                    student,
                    teacher,
                    (base_prompt, base_empty) if needs_base else None,
                    student_empty,
                    state_sigma,
                    zero_audio,
                    zero_audio,
                    video_mask,
                    audio_mask,
                    sample_weight,
                    audio_sample_weight,
                    video_weight,
                    audio_weight,
                )
                teacher_loss = terms["teacher_result"].loss / window
                magnitude = None if terms["magnitude_term"] is None else terms["magnitude_term"] / window
                length_numerator += terms["length_sum"]
                length_count += terms["length_count"]
                prompt_loss = teacher_loss if magnitude is None else teacher_loss + magnitude
                anchor = None if terms["null_anchor_term"] is None else terms["null_anchor_term"] / window
                if anchor is not None:
                    prompt_loss = prompt_loss + anchor
                floor = None
                if field_floor_weight > 0:
                    ratios = terms["floor_ratio"]
                    valid = floor_valid[record_index].to(ratios.dtype)
                    band = torch.relu(1.0 - ratios).pow(2)
                    cap = float(getattr(args, "h3_rollout_field_cap", 0.0) or 0.0)
                    if cap > 0:
                        band = band + torch.relu(ratios - cap).pow(2)
                    floor = field_floor_weight * (band * valid).sum() / floor_denominator
                    prompt_loss = prompt_loss + floor
                    floor_numerator += (ratios.detach() * valid).sum()
                    floor_count += valid.sum()
                self._internal_backward(accelerator, prompt_loss * auxiliary_backward_scale)
                teacher_total = teacher_total + teacher_loss.detach()
                teacher_video_total = teacher_video_total + terms["teacher_result"].video_loss.detach() / window
                if magnitude is not None:
                    magnitude_total = magnitude_total + magnitude.detach()
                if anchor is not None:
                    anchor_total = anchor_total + anchor.detach()
                if floor is not None:
                    floor_total = floor_total + floor.detach()
                if terms["diagnostics"] is not None:
                    diagnostic_cos.append(terms["diagnostics"]["cos"])
                    if terms["diagnostics"]["ratio"] is not None:
                        diagnostic_ratio.append(terms["diagnostics"]["ratio"])

        return {
            "stop_sigma": stop_sigma,
            "video_sigmas": [video_sigmas[index : index + 1] for index, *_rest in records],
            "video": teacher_total,
            "video_metric": teacher_video_total,
            "magnitude": magnitude_total if magnitude_weight < 1.0 else None,
            "length_ratio": length_numerator / length_count.clamp_min(1.0),
            "anchor": anchor_total if anchor_weight > 0 else None,
            "floor": floor_total if field_floor_weight > 0 else None,
            "floor_ratio": floor_numerator / floor_count.clamp_min(1.0),
            "teacher_cos_base": None if not diagnostic_cos else sum(diagnostic_cos) / len(diagnostic_cos),
            "teacher_vs_base": None if not diagnostic_ratio else sum(diagnostic_ratio) / len(diagnostic_ratio),
        }

    @staticmethod
    def _masked_field_lengths(tensor: torch.Tensor, mask) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample RMS length over the authored elements, graph kept, with a
        per-sample validity flag (a sample with no authored element has no length).
        ``sqrt(sum(x^2 * m) / sum(m))``: the same weighting the joint loss applies,
        so a soft mask enters once, not squared."""
        flat = tensor.float().flatten(1)
        if mask is None:
            count = torch.full((flat.shape[0],), float(flat.shape[1]), device=flat.device)
            return torch.linalg.vector_norm(flat, dim=1) / count.sqrt(), count > 0
        valid = mask.to(device=tensor.device, dtype=torch.float32).expand_as(tensor).flatten(1)
        count = valid.sum(dim=1)
        return (flat.square() * valid).sum(dim=1).div(count.clamp_min(1e-12)).sqrt(), count > 0

    @classmethod
    def _directed_field_residual(
        cls, student_video: torch.Tensor, teacher_video: torch.Tensor, empty_video: torch.Tensor, mask
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split the teacher match in field space against the frozen empty branch.

        Returns the student's prediction with its field ``g' - e`` rescaled to the
        teacher's field length (scale-invariant in the student's field, so the
        residual against the teacher carries no gradient on that length), the
        per-sample squared length gap ``(||g' - e|| - ||t - e||)^2`` (graph kept),
        the per-sample authored flag, the per-sample length ratio (detached) and the
        per-sample flag of the samples whose direction was scored.
        """
        empty = empty_video.detach().float()
        student_field = student_video.float() - empty
        teacher_field = (teacher_video.float() - empty).detach()
        student_length, authored = cls._masked_field_lengths(student_field, mask)
        teacher_length, _ = cls._masked_field_lengths(teacher_field, mask)
        # A direction exists only where both fields have one; where either is
        # (numerically) zero the directed prediction is set to the teacher's, so
        # the direction residual is zero there and carries no gradient. The length
        # gap is scored wherever the sample is authored: a zero field against a
        # non-zero one is exactly the case the magnitude term (or the floor) must
        # see.
        eps = torch.finfo(torch.float32).eps * 64
        directed_valid = authored & (student_length > eps) & (teacher_length > eps)
        scale = torch.where(directed_valid, teacher_length / student_length.clamp_min(eps), torch.ones_like(student_length))
        shape = (-1,) + (1,) * (student_field.dim() - 1)
        directed = torch.where(
            directed_valid.reshape(shape), empty + student_field * scale.reshape(shape), (empty + teacher_field)
        ).to(student_video.dtype)
        gap = (student_length - teacher_length).pow(2) * authored.to(student_length.dtype)
        with torch.no_grad():
            ratio = torch.where(directed_valid, student_length / teacher_length.clamp_min(eps), torch.ones_like(student_length))
        return directed, gap, authored, ratio, directed_valid

    @staticmethod
    def _field_length_ratio(adapted: torch.Tensor, base: torch.Tensor, mask) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample ``||adapted|| / ||base||`` over the authored elements, graph kept.

        Returns the ratio and a per-sample validity flag: a sample with no
        authored element has no field to measure and must not be scored.
        ``vector_norm`` rather than ``sqrt(mean(x^2))`` because the floor bites
        hardest at an exactly zero field, where the latter's derivative is
        singular and the former's is defined (zero).
        """

        def length(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            flat = tensor.float().flatten(1)
            if mask is None:
                count = torch.full((flat.shape[0],), float(flat.shape[1]), device=flat.device)
                return torch.linalg.vector_norm(flat, dim=1) / count.sqrt(), count > 0
            valid = mask.to(device=tensor.device, dtype=torch.float32).expand_as(tensor).flatten(1)
            count = valid.sum(dim=1)
            return torch.linalg.vector_norm(flat * valid, dim=1) / count.clamp_min(1.0).sqrt(), count > 0

        adapted_length, adapted_valid = length(adapted)
        base_length, base_valid = length(base.detach())
        return adapted_length / base_length.clamp_min(1e-6), adapted_valid & base_valid

    @staticmethod
    def _field_projection_ratio(
        adapted: torch.Tensor, base: torch.Tensor, direction: torch.Tensor, mask
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample ``<adapted, d> / (||d|| ||base||)`` over the authored elements, graph kept.

        The length of the student's field measured along ``direction`` (the
        teacher's field at the same state) against the base's plain length, so a
        field pointing the wrong way scores short however long it is, and the
        gradient on ``adapted`` is the unit teacher direction rather than the
        student's own. Invalid where a sample has no authored element or either
        reference vector vanishes.
        """
        flat_adapted = adapted.float().flatten(1)
        flat_base = base.detach().float().flatten(1)
        flat_direction = direction.detach().float().flatten(1)
        if mask is None:
            valid_elements = torch.ones_like(flat_base)
        else:
            valid_elements = mask.to(device=base.device, dtype=torch.float32).expand_as(base).flatten(1)
        base_norm = torch.linalg.vector_norm(flat_base * valid_elements, dim=1)
        direction_norm = torch.linalg.vector_norm(flat_direction * valid_elements, dim=1)
        projection = (flat_adapted * flat_direction * valid_elements).sum(dim=1) / direction_norm.clamp_min(1e-6)
        valid = (valid_elements.sum(dim=1) > 0) & (base_norm > 0) & (direction_norm > 0)
        return projection / base_norm.clamp_min(1e-6), valid

    def _configured_guidance_scale(self, args, accelerator, inputs):
        """Resolve the guidance scale this step distills towards.

        Without ``--h3_guidance_scale_range`` this is the single authoritative
        ``--h3_guidance_distillation_scale`` float, unchanged. With the range it
        is a per-sample vector drawn uniformly in ``[lower, upper]``, so one step
        teaches the adapter several points of the guidance family at once.

        ``accelerator is None`` marks a replayed evaluation forward: validation
        must stay comparable between runs, so it reads the range's midpoint
        instead of consuming a draw.
        """
        if self._guidance_scale_range is None:
            return args.h3_guidance_distillation_scale
        lower, upper = self._guidance_scale_range
        if accelerator is None:
            return 0.5 * (lower + upper)
        return self._draw_guidance_scale(accelerator, int(inputs.video_sigma.shape[0]))

    def _guidance_loss_inputs(self, args, prediction, empty_prediction, inputs, accelerator=None, *, configured_scale=None):
        if configured_scale is None:
            configured_scale = self._configured_guidance_scale(args, accelerator, inputs)
        per_sample = isinstance(configured_scale, torch.Tensor)
        video_sigma = inputs.video_frame_sigma if inputs.video_frame_sigma is not None else inputs.video_sigma
        if inputs.video_frame_sigma is not None and per_sample:
            # A per-frame sigma indexes frames, a drawn scale indexes samples:
            # the schedule is evaluated on their outer product so the resulting
            # [batch, 1, frames, 1, 1] grid broadcasts over the video latents.
            video_scale = guidance_scale_for_sigma(
                configured_scale.reshape(-1, 1),
                video_sigma.reshape(1, -1),
                args.h3_guidance_loss_schedule,
                sigma_max=float(getattr(args, "h3_guidance_scale_sigma_max", 1.0)),
            ).reshape(configured_scale.shape[0], 1, video_sigma.shape[0], 1, 1)
        else:
            video_scale = guidance_scale_for_sigma(
                configured_scale,
                video_sigma,
                args.h3_guidance_loss_schedule,
                sigma_max=float(getattr(args, "h3_guidance_scale_sigma_max", 1.0)),
            )
            if inputs.video_frame_sigma is not None:
                video_scale = video_scale.reshape(1, 1, -1, 1, 1)
        # The audio field of the released checkpoints is not a clean amplification
        # (its noise-averaged residual is nearly all systematic at the top of the
        # schedule), so the audio half may take its own scale; 1 leaves the audio
        # target plain while the video target keeps the guidance form.
        audio_configured = getattr(args, "h3_guidance_audio_scale", None)
        audio_scale = guidance_scale_for_sigma(
            configured_scale if audio_configured is None else float(audio_configured),
            inputs.audio_sigma,
            args.h3_guidance_loss_schedule,
            sigma_max=float(getattr(args, "h3_guidance_scale_sigma_max", 1.0)),
        )
        if args.h3_guidance_loss_form == "contrastive":
            true_target = H3ModelPrediction(inputs.video_target, inputs.audio_target)
            if args.h3_guidance_cfg_zero:
                # The contrastive form extrapolates away from the null field toward
                # the true flow target, so that target is the reference the null
                # branch is projected onto.
                empty_prediction = cfg_zero_rescaled_empty(empty_prediction, true_target)
            target = contrastive_guidance_target(
                true_target,
                empty_prediction,
                video_scale,
                audio_guidance_scale=audio_scale,
            )
            return prediction, replace(inputs, video_target=target.video, audio_target=target.audio)
        if args.h3_guidance_cfg_zero:
            # The normalized form de-guides the model's own guided field, so the
            # guided prediction is the reference. It enters the projection
            # detached, matching the anchor treatment of the null branch itself.
            empty_prediction = cfg_zero_rescaled_empty(empty_prediction, prediction)
        return (
            guidance_consistent_prediction(
                prediction,
                empty_prediction,
                video_scale,
                audio_guidance_scale=audio_scale,
            ),
            inputs,
        )

    def _teacher_matching_batch(self, args, batch, inputs, conditioned: bool):
        expected = _TEACHER_CONDITION_IDS[args.h3_teacher_conditions]
        missing = [key for key in (_TEACHER_HIDDEN_KEY, _TEACHER_TAGS_KEY, _TEACHER_ID_KEY) if key not in batch]
        if missing:
            raise KeyError("H3 teacher matching requires teacher text caches; missing " + ", ".join(missing))
        identity = self.backend._one_conditioning_item(batch, _TEACHER_ID_KEY, expected_ndim=0)
        if identity.dtype != torch.int64 or int(identity) != expected:
            raise ValueError("H3 teacher cache conditions do not match --h3_teacher_conditions; re-cache text")
        student_task = self.backend._one_conditioning_item(batch, H3_CONDITIONING_TASK_KEY, expected_ndim=0)
        if student_task.dtype != torch.int64 or int(student_task) != H3_CONDITIONING_TASK_IDS["t2va"]:
            raise ValueError("H3 teacher matching requires T2VA student text conditioning; re-cache text")
        if not conditioned:
            return batch, self.backend.mode
        teacher = dict(batch)
        teacher[H3_TEXT_HIDDEN_KEY] = batch[_TEACHER_HIDDEN_KEY]
        teacher[H3_TEXT_TOKEN_TAGS_KEY] = batch[_TEACHER_TAGS_KEY]
        mode = "fl2va" if expected == 1 else "ref2va"
        teacher[H3_CONDITIONING_TASK_KEY] = torch.tensor([H3_CONDITIONING_TASK_IDS[mode]], dtype=torch.long)
        if expected == 2:
            teacher["mmh3_teacher_reference_video"] = self._clean_latents(inputs.video, inputs.video_target, inputs.video_sigma)
            if inputs.audio is not None:
                teacher["mmh3_teacher_reference_audio"] = self._clean_latents(inputs.audio, inputs.audio_target, inputs.audio_sigma)
        return teacher, mode

    def _predict_call(
        self,
        accelerator: Accelerator,
        batch,
        inputs,
        *,
        conditioning: str | tuple[str, ...],
    ) -> dict:
        """The arguments one training forward is made of, without running it.

        Split out so a fused pair can be described before either arm is
        evaluated: the two arms of a rollout sub-step differ only in the batch
        they present and in their conditioning branch, and everything the step's
        recipe pinned -- the mask, the keyframes, the guides, the extension
        context, the reference modality, the control dropout -- is shared between
        them by construction because it is read from the same step state.
        """
        # Checkpointing is not a per-call argument here: the model reads its own
        # ``gradient_checkpointing`` flag (set once from ``--gradient_checkpointing``)
        # and both ``MiniMaxH3Transformer.forward`` and ``MiniMaxH3TokenRefiner.forward``
        # additionally gate the wrapper on ``torch.is_grad_enabled()``. The teacher
        # forwards therefore already run unwrapped under ``torch.no_grad()``.
        if self.backend is None:
            raise RuntimeError("H3 training backend is not loaded")
        video = inputs.video.to(device=accelerator.device, dtype=self.dit_dtype) if inputs.video is not None else None
        audio = inputs.audio.to(device=accelerator.device, dtype=self.dit_dtype) if inputs.audio is not None else None
        extension_kwargs = {}
        if self._step_row_video_timestep is not None:
            extension_kwargs["video_row_schedule"] = self._step_row_video_timestep
        if self._step_spatial_density_scale is not None:
            extension_kwargs["spatial_density_scale"] = self._step_spatial_density_scale
        anchors, anchor_indices = self._step_keyframes or ((), ())
        if anchors:
            extension_kwargs["condition_video_anchors"] = anchors
            extension_kwargs["extension_video_context"] = self._clean_latents(
                inputs.video, inputs.video_target, inputs.video_sigma
            ).index_select(-3, torch.tensor(anchor_indices, device=inputs.video.device))
        resolved_guides = self._step_guides or ()
        if resolved_guides:
            clean_video = self._clean_latents(inputs.video, inputs.video_target, inputs.video_sigma)
            clean_audio = (
                self._clean_latents(inputs.audio, inputs.audio_target, inputs.audio_sigma) if inputs.audio is not None else None
            )
            extension_kwargs["guide_geometries"] = tuple(item[0] for item in resolved_guides)
            extension_kwargs["guide_video_latents"] = tuple(
                clean_video[:, :, video_start : video_start + geometry.num_video_latents]
                for geometry, video_start, _ in resolved_guides
                if geometry.num_video_latents
            )
            extension_kwargs["guide_audio_latents"] = tuple(
                clean_audio[..., audio_start : audio_start + geometry.num_audio_latents]
                for geometry, _, audio_start in resolved_guides
                if geometry.num_audio_latents
            )
        if self._step_mask is not None:
            if self._step_mask.video_rows is not None:
                extension_kwargs["observed_video_rows"] = self._step_mask.video_rows
                extension_kwargs["clean_video_latents"] = self._clean_latents(inputs.video, inputs.video_target, inputs.video_sigma)
            if self._step_mask.audio_rows is not None:
                extension_kwargs["observed_audio_rows"] = self._step_mask.audio_rows
                extension_kwargs["clean_audio_latents"] = self._clean_latents(inputs.audio, inputs.audio_target, inputs.audio_sigma)
        # Zero on a step whose recipe draw did not select extension, which leaves
        # the packed layout identical to a run without the extension flags.
        extension_video_frames = self._active_extension_video_frames
        extension_audio_latents = self._active_extension_audio_latents
        if extension_video_frames or extension_audio_latents:
            extension_kwargs["extension_route"] = self._extension_route
        if extension_video_frames:
            extension_kwargs["extension_video_frames"] = extension_video_frames
            extension_kwargs["extension_video_context"] = self._clean_context(
                inputs.video, inputs.video_target, inputs.video_sigma, extension_video_frames, axis=-3
            )
        if extension_audio_latents:
            extension_kwargs["extension_audio_latents"] = extension_audio_latents
            extension_kwargs["extension_audio_context"] = self._clean_context(
                inputs.audio, inputs.audio_target, inputs.audio_sigma, extension_audio_latents, axis=-1
            )
        if self._step_reference_modality != "av":
            extension_kwargs["reference_modality"] = self._step_reference_modality
        # Read here, so the guidance empty branch and the base-preservation
        # teacher condition on the same presentation as the trainable branch --
        # the same sharing the mask, the keyframes and the modality variant use.
        if self._step_qwen_control_dropout and "dop" not in conditioning:
            extension_kwargs["qwen_control_dropout"] = True
        return {
            "batch": batch,
            "video_hidden_states": video,
            "audio_hidden_states": audio,
            "video_timestep": inputs.video_timestep.to(accelerator.device),
            "audio_timestep": inputs.audio_timestep.to(accelerator.device),
            "conditioning": conditioning,
            # Forwarded only when extension is active so a backend that does not
            # implement it keeps its existing signature.
            **extension_kwargs,
        }

    def _predict(
        self,
        accelerator: Accelerator,
        transformer,
        batch,
        inputs,
        *,
        conditioning: str | tuple[str, ...],
        role: str | None = None,
    ) -> H3ModelPrediction:
        """One forward. ``role`` names it in the ``--h3_profile_steps`` scope table (``h3.forward.<role>``):
        by default a graph-carrying forward is the ``student`` and a no-grad one a ``teacher``."""
        call = self._predict_call(accelerator, batch, inputs, conditioning=conditioning)
        if role is None:
            role = "student" if torch.is_grad_enabled() else "teacher"
        # --h3_adapter_prompt_only: an empty-prompt forward is the frozen base's.
        # Left alone when the adapter is already off (a frozen bracket around
        # this call), so the restore below never re-enables it inside one.
        restore = None
        if getattr(self, "_adapter_prompt_only", False) and conditioning == "empty":
            network = getattr(self, "_adapter_network", None) or getattr(self, "_validation_network", None)
            if network is not None:
                unwrapped = accelerator.unwrap_model(network)
                # Ask the network when it can say (LoRA networks can); fall back to
                # the state the tracking toggle recorded, so a bracket made with the
                # raw set_enabled() is still respected wherever the network reports.
                is_enabled = getattr(unwrapped, "is_enabled", None)
                enabled = bool(is_enabled()) if callable(is_enabled) else getattr(unwrapped, "_h3_adapter_enabled", True)
                if enabled:
                    restore = self._runtime_network_toggle(accelerator, network, "--h3_adapter_prompt_only")
                    restore(False)
        try:
            with accelerator.autocast(), h3_profile_scope(f"h3.forward.{role}"):
                # Positional for the five arguments every backend has carried since
                # the first one, so a backend that named its parameters differently
                # keeps working.
                prediction = self.backend.predict_training(
                    transformer,
                    call["batch"],
                    call["video_hidden_states"],
                    call["audio_hidden_states"],
                    call["video_timestep"],
                    call["audio_timestep"],
                    **{key: value for key, value in call.items() if key not in _PREDICT_POSITIONAL_KEYS},
                )
        finally:
            if restore is not None:
                restore(True)
        if not isinstance(prediction, H3ModelPrediction):
            raise TypeError("H3 backend predict_training() must return H3ModelPrediction")
        return prediction

    def _predict_fused(self, accelerator: Accelerator, transformer, arms: list[H3FusedArm]) -> list[H3ModelPrediction]:
        """Run several described forwards through one pass over the blocks."""
        if self.backend is None:
            raise RuntimeError("H3 training backend is not loaded")
        fused = getattr(self.backend, "predict_training_fused", None)
        if not callable(fused):
            raise TypeError(
                "--h3_rollout_fused_teacher requires a training backend implementing predict_training_fused(); "
                "drop the flag to use the ordinary two-forward path"
            )
        with accelerator.autocast(), h3_profile_scope("h3.forward.fused"):
            predictions = fused(transformer, arms)
        if len(predictions) != len(arms) or not all(isinstance(item, H3ModelPrediction) for item in predictions):
            raise TypeError("H3 backend predict_training_fused() must return one H3ModelPrediction per arm")
        return list(predictions)

    @staticmethod
    def _split_paired_prediction(prediction: H3ModelPrediction) -> tuple[H3ModelPrediction, H3ModelPrediction]:
        present = [value for value in (prediction.video, prediction.audio) if value is not None]
        if not present or any(value.shape[0] != 2 for value in present):
            raise TypeError("H3 paired teacher prediction must contain a batch of two for every present modality")
        return tuple(
            H3ModelPrediction(
                None if prediction.video is None else prediction.video[index : index + 1],
                None if prediction.audio is None else prediction.audio[index : index + 1],
            )
            for index in range(2)
        )

    def get_primary_latents(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if "latents" in batch:
            return batch["latents"]
        if H3_AUDIO_LATENTS_KEY in batch:
            return batch[H3_AUDIO_LATENTS_KEY]
        raise KeyError("MiniMax H3 cache contains neither video nor audio target latents")

    @staticmethod
    def _draw_reference_modality(batch) -> str:
        probabilities = batch.get(H3_REFERENCE_MODALITY_PROBABILITIES_KEY)
        if probabilities is None:
            return "av"
        if isinstance(probabilities, (list, tuple)):
            if len(probabilities) != 1:
                raise ValueError("H3 reference modality probabilities must contain one batch item")
            probabilities = probabilities[0]
        if probabilities.ndim == 2 and probabilities.shape[0] == 1:
            probabilities = probabilities[0]
        probabilities = probabilities.detach().to(device="cpu", dtype=torch.float32)
        if probabilities.shape != (3,):
            raise ValueError("H3 reference modality probabilities must have shape [3]")
        selected = int(torch.multinomial(probabilities, 1).item())
        return ("av", "video", "audio")[selected]

    def _sample_step_sigma(self, args, accelerator, batch, latents, noise, noise_scheduler, dit_dtype, is_image):
        scheduler_args = args
        if is_image:
            patch_h, patch_w = VIDEO_DIT_PATCH_SIZE[-2:]
            latent_height, latent_width = latents.shape[-2:]
            if latent_height % patch_h or latent_width % patch_w:
                raise ValueError("MiniMax H3 image latent dimensions must be divisible by the spatial patch size")
            scheduler_args = _image_scheduler_args(args)

        _, scheduler_timesteps, schedule_indices = super().get_noisy_model_input_and_timesteps(
            scheduler_args,
            noise,
            latents,
            batch["timesteps"],
            noise_scheduler,
            accelerator.device,
            dit_dtype,
            return_noisy=False,
            return_schedule_indices=True,
        )
        base_sigma = self._base_sigma(scheduler_args, noise_scheduler, scheduler_timesteps, accelerator.device, schedule_indices)
        if is_image and _image_needs_post_sampling_shift(args):
            base_sigma = shift_sigma(base_sigma, args.h3_image_flow_shift)
        if not is_image:
            base_sigma = _apply_timestep_focus(
                base_sigma,
                args.h3_timestep_focus_min,
                args.h3_timestep_focus_max,
                args.h3_timestep_focus_probability,
            )
        return base_sigma

    def _bind_step_conditioning(self, inputs, batch, recipe):
        self._step_spatial_density_scale = self._draw_spatial_density_scale()
        self._step_recipe = recipe
        self._step_mask = self._draw_step_mask(inputs, tuple(VIDEO_DIT_PATCH_SIZE), batch)
        self._step_keyframes = self._resolve_keyframe_anchors(inputs.video)
        self._step_guides = self._resolve_guide_specs(inputs.video, inputs.audio)

    def _can_batch_plain_objective(self, args, independent):
        return _H3Objective.from_args(args).plain and not (
            args.h3_guidance_distillation_scale is not None
            or getattr(args, "h3_repair_reference", None) is not None
            or self._reamplify_schedule is not None
            or float(args.h3_base_preservation_loss_weight) > 0
            or float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0) > 0
            or float(getattr(args, "h3_field_preservation_weight", 0.0) or 0.0) > 0
            or float(getattr(args, "h3_cfg_consistency_weight", 0.0) or 0.0) > 0
            or float(args.h3_dop_loss_weight) > 0
            or float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0) > 0
            or bool(getattr(args, "h3_rollout_supervision", False))
            or float(getattr(args, "h3_soar_weight", 0.0) or 0.0) > 0
            or bool(getattr(args, "h3_teacher_matching", False))
            or float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0) > 0
            or self._crepa is not None
            or self._teacher_network is not None
            or float(getattr(args, "h3_qwen_control_dropout_rate", 0.0)) > 0
            or args.h3_observed_modality is not None
            or (args.h3_caption_dropout_rate > 0 and not independent)
            or self._frame_sigma_jitter > 0
            or bool(getattr(self, "_adapter_prompt_only", False))
        )

    def _try_batched_plain_step(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        transformer,
        network,
        batch: dict[str, torch.Tensor],
        latents: torch.Tensor,
        noise: torch.Tensor,
        noise_scheduler,
        dit_dtype: torch.dtype,
        global_step: int,
        *,
        recipe=None,
    ) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]] | None:
        """Run one plain data step for the whole batch through a single forward.

        Returns ``None`` whenever anything about the step deviates from the
        plain objective -- an auxiliary branch active, caption dropout, a drawn
        per-frame sigma jitter, a teacher or CREPA install -- and the caller
        falls back to the per-item loop, which keeps every one of those paths
        exactly as it is. Structural incompatibilities (heterogeneous packed
        layouts) replay the prepared calls individually. Multiple groups
        backpropagate here, while one group returns a live loss.
        """
        del global_step
        batch_size = int(latents.shape[0])
        if batch_size < 2 or not getattr(args, "h3_batched_microbatch", False):
            return None
        independent = getattr(args, "h3_multi_timestep_per_clip", False)
        batched = getattr(self.backend, "predict_training_batched", None)
        if not callable(batched):
            return None
        if not self._can_batch_plain_objective(args, independent) or getattr(self, "_batch_read_only", False):
            return None
        has_video = "latents" in batch or latents.ndim == 5
        if not has_video:
            return None

        items = []
        for index in range(batch_size):
            item_batch = self._slice_batch_item(batch, index, batch_size)
            video_latents = item_batch.get("latents", latents[index : index + 1] if latents.ndim == 5 else None)
            if video_latents is None:
                return None
            # A zero batch stride identifies a repeated clean clip. Reuse its
            # device conversion only for that layout, never for distinct samples.
            video_source = batch.get("latents", latents)
            if independent and index and isinstance(video_source, torch.Tensor) and video_source.stride(0) == 0:
                video_latents = items[0][1]
            else:
                video_latents = video_latents.to(device=accelerator.device, dtype=dit_dtype)
            audio_latents = item_batch.get(H3_AUDIO_LATENTS_KEY)
            audio_source = batch.get(H3_AUDIO_LATENTS_KEY)
            if independent and index and isinstance(audio_source, torch.Tensor) and audio_source.stride(0) == 0:
                audio_latents = items[0][2]
            elif audio_latents is not None:
                audio_latents = audio_latents.to(device=accelerator.device, dtype=dit_dtype)
            if index and (
                video_latents.shape != items[0][1].shape
                or (audio_latents is None) != (items[0][2] is None)
                or (audio_latents is not None and audio_latents.shape != items[0][2].shape)
            ):
                return None
            video_noise = self._slot_coupled_noise(
                args, item_batch, noise[index : index + 1].to(device=accelerator.device, dtype=dit_dtype)
            )
            audio_noise = torch.randn_like(audio_latents) if audio_latents is not None else None
            items.append((item_batch, video_latents, audio_latents, video_noise, audio_noise))

        # A bucket pool supplies a uniform draw per item. Only an unpooled
        # ordinary batch can share the sampled sigma.
        per_item_sigma = independent or batch["timesteps"] is not None
        base_sigma = None
        inputs_items = []
        modalities = []
        for item_batch, video_latents, audio_latents, video_noise, audio_noise in items:
            _require_one_frame_opt_in(args, item_batch, video_latents)
            is_image = video_latents.shape[2] == 1 or _one_frame_target_slot_count(item_batch) > 0
            # A multi-timestep pair repeats one clip with shared conditioning.
            modalities.append(modalities[0] if independent and modalities else self._draw_reference_modality(item_batch))
            if per_item_sigma or base_sigma is None:
                base_sigma = self._sample_step_sigma(
                    args, accelerator, item_batch, video_latents, video_noise, noise_scheduler, dit_dtype, is_image
                )
            inputs_items.append(
                prepare_joint_noisy_inputs(
                    video_latents,
                    audio_latents,
                    video_noise,
                    audio_noise,
                    base_sigma,
                    video_shift=1.0 if is_image else args.h3_shift_video,
                    audio_shift=1.0 if is_image else args.h3_shift_audio,
                )
            )
        self._step_row_video_timestep = None
        self._step_qwen_control_dropout = False
        first_inputs = inputs_items[0]
        self._step_reference_modality = modalities[0]
        self._bind_step_conditioning(first_inputs, batch, recipe)

        conditioning = "prompt"
        tag_key = H3_TEXT_TOKEN_TAGS_KEY
        if args.h3_caption_dropout_rate > 0:
            required = (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY)
            for item_batch, *_ in items:
                missing = [key for key in required if key not in item_batch]
                if missing:
                    raise KeyError("--h3_caption_dropout_rate requires --cache_guidance_empty; missing " + ", ".join(missing))
            # The two sigma draws are for one clip, so keep its conditioning shared.
            if float(torch.rand((), device="cpu")) < args.h3_caption_dropout_rate:
                conditioning = "empty"
                tag_key = H3_EMPTY_TEXT_TOKEN_TAGS_KEY

        calls = []
        token_counts = []
        for (item_batch, *_), inputs, modality in zip(items, inputs_items, modalities, strict=True):
            self._step_reference_modality = modality
            calls.append(self._predict_call(accelerator, item_batch, inputs, conditioning=conditioning))
            tags = item_batch[tag_key]
            tags = tags[0] if isinstance(tags, (list, tuple)) else tags
            token_counts.append(int(tags.numel()))

        # Long packed sequences: any attention mask drops SDPA from its flash
        # backend, which there costs more than the shared forward saves. The
        # batch is grouped by exact text token count instead: every group pads
        # nothing, needs no mask and keeps the fast kernels, and singleton
        # groups are ordinary single-item forwards. Short sequences (images
        # above all) keep the one padded group, where the mask is cheap and
        # the batching win is large.
        patch_h, patch_w = VIDEO_DIT_PATCH_SIZE[-2:]
        first_video = items[0][1]
        latent_rows = (
            int(first_video.shape[2]) * (int(first_video.shape[3]) // patch_h) * (int(first_video.shape[4]) // patch_w)
            if first_video is not None and first_video.ndim == 5
            else 0
        )
        groups: dict[tuple[int, str], list[int]] = {}
        max_tokens = max(token_counts)
        for index, count in enumerate(token_counts):
            padded_to = count if latent_rows > _BATCHED_MASKLESS_ROW_LIMIT else max_tokens
            groups.setdefault((padded_to, modalities[index]), []).append(index)

        def run_group(indices: list[int], padded_to: int):
            padding = tuple(padded_to - token_counts[index] for index in indices)
            with accelerator.autocast(), h3_profile_scope("h3.forward.batched"), batched_text_padding(padding):
                selected = [calls[index] for index in indices]
                if per_item_sigma:
                    return batched(transformer, selected, padded_to, independent_timesteps=True)
                return batched(transformer, selected, padded_to)

        video_weight = args.h3_video_loss_weight
        audio_weight = args.h3_audio_loss_weight

        def item_loss(prediction, index: int):
            inputs = inputs_items[index]
            item_batch = items[index][0]
            effective_video_mask = self._mask_to_loss(
                self._extension_masked(
                    item_batch.get("video_loss_mask"), inputs.video_target, self._active_extension_video_frames, axis=-3
                ),
                inputs.video_target,
                None if self._step_mask is None else self._step_mask.video_latent,
                axis=-3,
            )
            effective_audio_mask = self._mask_to_loss(
                self._extension_masked(
                    item_batch.get("audio_loss_mask"), inputs.audio_target, self._active_extension_audio_latents, axis=-1
                ),
                inputs.audio_target,
                None if self._step_mask is None else self._step_mask.audio_latent,
                axis=-1,
            )
            result = joint_velocity_loss(
                prediction,
                inputs,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=self._sample_weight(args, inputs.video_sigma),
                audio_sample_weight=(
                    self._sample_weight(args, inputs.audio_sigma, modality="audio") if inputs.audio_target is not None else None
                ),
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
            return result, inputs, effective_video_mask

        losses: list[torch.Tensor] = []
        item_metrics: list[dict[str, float | torch.Tensor]] = []
        group_plan = sorted(groups.items())
        multi_group = len(group_plan) > 1
        if multi_group:
            self._check_multi_backward(args, "Splitting the batch by text length")
        for group_position, ((padded_to, _), indices) in enumerate(group_plan):
            try:
                group_predictions = run_group(indices, padded_to)
            except ValueError as error:
                if independent:
                    raise ValueError("multi-timestep clip requires a shared packed layout") from error
                if not getattr(self, "_batched_layout_fallback_warned", False):
                    logger.warning("H3 batched micro-batch group fell back to single-item forwards: %s", error)
                    self._batched_layout_fallback_warned = True
                # The failed group contributed no gradients yet, so replaying
                # its items one at a time keeps the step's gradient exact.
                group_predictions = [prediction for index in indices for prediction in run_group([index], token_counts[index])]
            group_loss = None
            for index, prediction in zip(indices, group_predictions, strict=True):
                result, inputs, item_video_mask = item_loss(prediction, index)
                scaled = result.loss / batch_size
                losses.append(scaled)
                item = _H3StepMetrics(result)
                item.update(
                    {
                        "loss/video": result.video_loss.detach(),
                        "loss/audio": result.audio_loss.detach(),
                        "h3/sigma_video": inputs.video_sigma.mean().detach(),
                        "h3/sigma_audio": inputs.audio_sigma.mean().detach() if inputs.audio_sigma is not None else 0.0,
                        **_target_slot_metrics(
                            prediction.video,
                            inputs.video_target,
                            item_video_mask,
                            _one_frame_target_slot_count(items[index][0]),
                            args.h3_loss_mask_normalization,
                        ),
                    }
                )
                item_metrics.append(item)
                group_loss = scaled if group_loss is None else group_loss + scaled
            if multi_group:
                # One backward per group bounds live-graph memory exactly like
                # the per-item loop; non-final groups skip the DDP reduction.
                final_group = group_position + 1 == len(group_plan)
                if not final_group and getattr(accelerator, "num_processes", 1) > 1:
                    with accelerator.no_sync(network if network is not None else transformer):
                        self._internal_backward(accelerator, group_loss)
                else:
                    self._internal_backward(accelerator, group_loss, final=final_group)
        metrics = self._average_batch_metrics(item_metrics)
        metrics["h3/batched_microbatch"] = 1.0
        if multi_group:
            # Each item was already divided by batch_size before backward.
            self._batch_backward_performed = True
            mean_loss = torch.stack([term.detach() for term in losses]).sum()
            metrics[LOSS_FOR_AVERAGE_KEY] = mean_loss
            return mean_loss, metrics
        # A single group returns the live loss for backward_loss to run.
        mean_loss = torch.stack(losses).sum()
        metrics[LOSS_FOR_AVERAGE_KEY] = mean_loss.detach()
        return mean_loss, metrics

    def process_batch(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        transformer,
        network,
        batch: dict[str, torch.Tensor],
        latents: torch.Tensor,
        noise: torch.Tensor,
        noise_scheduler,
        dit_dtype: torch.dtype,
        network_dtype: torch.dtype,
        vae,
        global_step: int,
    ) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        self._batch_backward_performed = False
        self._batch_read_only = self.skip_optimizer_step(args, accelerator, network, transformer, global_step)
        self._adapter_network = network
        self._reamplify_last_global_step = int(global_step)
        self._step_reamplify_active = False
        if self._reamplify_schedule is not None and int(global_step) >= int(args.h3_reamplify_after):
            self._resolve_reamplify_schedule(args)
            self._take_reamplify_snapshot(args, accelerator, transformer, network, int(global_step))
            self._step_reamplify_active = self._reamplify_active(accelerator, float(args.h3_reamplify_probability))
        self._adapter_prompt_only = bool(getattr(args, "h3_adapter_prompt_only", False))
        self._clean_latent_cache = {}
        # The block-swap arm gate is balanced by construction -- one hook firing
        # per announced invocation -- but a step that raises between forward and
        # backward leaves announcements nothing will consume. An H2D-only ring
        # never re-prepares mid-training, so without this its gate would stay
        # poisoned for the rest of the run. The previous step's backward is done
        # by the time we get here, so nothing pending is ever discarded.
        offloader = getattr(transformer, "offloader", None)
        reset_backward_arms = getattr(offloader, "reset_backward_arms", None)
        if callable(reset_backward_arms):
            reset_backward_arms()
        _finish_previous_backward(transformer, getattr(args, "h3_defer_ring_writeback", False))
        batch_size = int(latents.shape[0])
        if batch_size < 1:
            raise ValueError("MiniMax H3 training received an empty batch")
        preservation_active = args.h3_base_preservation_loss_weight > 0 and self._base_preservation_active(
            accelerator, args.h3_base_preservation_probability
        )
        self._audio_preservation_seed = getattr(args, "seed", None)
        audio_preservation_weight = float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0)
        audio_preservation_active = audio_preservation_weight > 0 and self._audio_preservation_active(
            accelerator, float(getattr(args, "h3_audio_preservation_probability", 1.0))
        )
        dop_active = args.h3_dop_loss_weight > 0 and self._dop_probability_active(accelerator, args.h3_dop_probability)
        guidance_active = args.h3_guidance_distillation_scale is not None and self._guidance_distillation_active(
            accelerator, args.h3_guidance_distillation_probability
        )
        # One recipe per optimizer step: every item of a batch trains the same
        # conditioning objective, exactly as the preservation and guidance draws
        # above are shared. Its stream is independent of theirs, so the draw order
        # here does not couple the three.
        recipe = self._draw_step_recipe(accelerator, args)
        # One control-dropout decision per step, on its own stream, for the same
        # reason: every item of a batch trains the same presentation.
        qwen_control_dropout = args.h3_qwen_control_dropout_rate > 0 and self._qwen_control_dropout_active(
            accelerator, args.h3_qwen_control_dropout_rate
        )
        # One rollout decision per optimizer step, on its own stream, so every
        # item of a batch optimizes the same objective -- the same contract the
        # guidance, preservation and recipe draws follow.
        rollout_active = getattr(args, "h3_rollout_supervision", False) and self._rollout_supervision_active(
            accelerator, args.h3_rollout_probability
        )
        inactive_drawn = getattr(args, "h3_rollout_inactive_supervision", "off") != "off" and (
            self._rollout_inactive_supervision_active(accelerator, args.h3_rollout_inactive_probability)
        )
        self._cfg_consistency_seed = getattr(args, "seed", None)
        cfg_consistency_weight = float(getattr(args, "h3_cfg_consistency_weight", 0.0) or 0.0)
        cfg_consistency_drawn = cfg_consistency_weight > 0 and self._cfg_consistency_active(
            accelerator, float(getattr(args, "h3_cfg_consistency_probability", 1.0))
        )
        null_anchor_drawn = float(
            getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0
        ) > 0 and self._null_anchor_probability_active(accelerator, _anchor_probability(args))
        guidance_scale_range = getattr(self, "_guidance_scale_range", None)
        if guidance_scale_range is not None:
            guidance_scale = 0.5 * sum(guidance_scale_range) if accelerator is None else self._draw_guidance_scale(accelerator, 1)
        else:
            guidance_scale = args.h3_guidance_distillation_scale
        if batch_size == 1:
            loss, metrics = self._process_single_batch(
                args,
                accelerator,
                transformer,
                network,
                batch,
                latents,
                noise,
                noise_scheduler,
                dit_dtype,
                network_dtype,
                vae,
                global_step,
                preservation_active_override=preservation_active,
                dop_active_override=dop_active,
                audio_preservation_active_override=audio_preservation_active,
                cfg_consistency_active_override=cfg_consistency_drawn,
                auxiliary_backward_scale=1.0,
                guidance_active_override=guidance_active,
                null_anchor_active_override=null_anchor_drawn,
                guidance_scale_override=guidance_scale,
                recipe_override=recipe,
                qwen_control_dropout_override=qwen_control_dropout,
                rollout_active_override=rollout_active,
                rollout_inactive_drawn_override=inactive_drawn,
            )
            return loss, metrics

        # One shared forward for the whole batch when the step is the plain
        # data objective and the items pack onto one layout; anything else
        # falls through to the per-item loop below. The returned loss is live,
        # so backward_loss drives it in one call.
        batched = self._try_batched_plain_step(
            args, accelerator, transformer, network, batch, latents, noise, noise_scheduler, dit_dtype, global_step, recipe=recipe
        )
        if batched is not None:
            # The fast path itself decides whether the backward already ran
            # (multi-group case) or the live loss still owes one.
            return batched

        if getattr(args, "h3_multi_timestep_per_clip", False):
            raise ValueError("--h3_multi_timestep_per_clip requires the native plain batched objective")

        if not self._batch_read_only:
            self._check_multi_backward(args, f"Serial batch_size={batch_size}")
        # The released H3 transformer accepts one shared packed layout, while
        # prompts, references and task presentations are variable-length. Run
        # each packed item independently and backpropagate its scaled loss
        # immediately, so padding cannot leak through attention and only one
        # block-swap/checkpoint graph is alive at a time.
        losses: list[torch.Tensor] = []
        item_metrics: list[dict[str, float | torch.Tensor]] = []
        crepa_alignments: list[float] = []
        for index in range(batch_size):
            # DDP decides whether to synchronize while its forward hooks run,
            # so no_sync must cover both the forward and matching backward.
            sync_context = (
                accelerator.no_sync(network if network is not None else transformer)
                if index + 1 < batch_size and getattr(accelerator, "num_processes", 1) > 1
                else nullcontext()
            )
            with sync_context:
                item_loss, metrics = self._process_single_batch(
                    args,
                    accelerator,
                    transformer,
                    network,
                    self._slice_batch_item(batch, index, batch_size),
                    latents[index : index + 1],
                    noise[index : index + 1],
                    noise_scheduler,
                    dit_dtype,
                    network_dtype,
                    vae,
                    global_step,
                    preservation_active_override=preservation_active,
                    dop_active_override=dop_active,
                    audio_preservation_active_override=audio_preservation_active,
                    cfg_consistency_active_override=cfg_consistency_drawn,
                    auxiliary_backward_scale=1.0 / batch_size,
                    guidance_active_override=guidance_active,
                    null_anchor_active_override=null_anchor_drawn,
                    guidance_scale_override=guidance_scale,
                    recipe_override=recipe,
                    qwen_control_dropout_override=qwen_control_dropout,
                    rollout_active_override=rollout_active,
                    rollout_inactive_drawn_override=inactive_drawn,
                    crepa_update_similarity_threshold=False,
                )
                if not self._batch_read_only:
                    self._internal_backward(accelerator, item_loss / batch_size, final=index + 1 == batch_size)
            if "crepa/alignment" in metrics:
                crepa_alignments.append(metrics["crepa/alignment"])
            losses.append(item_loss.detach())
            item_metrics.append(metrics)

        averaged_metrics = self._average_batch_metrics(item_metrics)
        if self._crepa is not None and crepa_alignments:
            self._crepa.update_similarity_threshold(sum(crepa_alignments) / len(crepa_alignments))
            averaged_metrics["crepa/cutoff"] = float(self._crepa._cutoff_active)
            if self._crepa._similarity_ema is not None:
                averaged_metrics["crepa/alignment_ema"] = self._crepa._similarity_ema
        self._batch_backward_performed = not self._batch_read_only
        return torch.stack(losses).mean(), averaged_metrics

    def _step_telemetry_metrics(self, batch: dict, inputs, *, conditioning: str = "prompt") -> dict[str, float | torch.Tensor]:
        """Lightweight per-step observability for --h3_log_step_telemetry.

        CUDA tensors stay deferred as 0-D device scalars so they are resolved
        alongside loss in ``_materialize_metrics`` without adding a pre-backward
        host sync; CPU inputs resolve immediately to Python floats.
        """
        out: dict[str, float | torch.Tensor] = {}
        force_defer = bool(getattr(self, "_h3_force_deferred_telemetry", False))
        if getattr(inputs, "video_sigma", None) is not None:
            sigma = inputs.video_frame_sigma if getattr(inputs, "video_frame_sigma", None) is not None else inputs.video_sigma
            mean_sigma = sigma.detach().float().reshape(-1).mean()
            out["h3/video_sigma_effective"] = mean_sigma if (mean_sigma.is_cuda or force_defer) else float(mean_sigma.item())
        task_raw = batch.get(H3_CONDITIONING_TASK_KEY)
        defer_device = None
        if isinstance(task_raw, torch.Tensor) and task_raw.numel() > 0 and (task_raw.is_cuda or force_defer):
            defer_device = task_raw.device
        elif isinstance(task_raw, (list, tuple)):
            for elem in task_raw:
                if isinstance(elem, torch.Tensor) and elem.numel() > 0 and (elem.is_cuda or force_defer):
                    defer_device = elem.device
                    break
        if defer_device is not None:
            parts: list[torch.Tensor] = []
            if isinstance(task_raw, torch.Tensor):
                parts.append(task_raw.detach().reshape(-1).to(device=defer_device, dtype=torch.long))
            else:
                for elem in task_raw:
                    if isinstance(elem, torch.Tensor) and elem.numel() > 0:
                        parts.append(elem.detach().reshape(-1).to(device=defer_device, dtype=torch.long))
                    elif isinstance(elem, (int, float)):
                        parts.append(torch.tensor([int(elem)], device=defer_device, dtype=torch.long))
            if parts:
                flat_tasks = parts[0] if len(parts) == 1 else torch.cat(parts)
                out["h3/mode_t2va"] = (flat_tasks == H3_CONDITIONING_TASK_IDS["t2va"]).float().mean()
                out["h3/mode_i2va"] = (flat_tasks == H3_CONDITIONING_TASK_IDS["i2va"]).float().mean()
        else:
            task_ids: list[int] = []
            if isinstance(task_raw, torch.Tensor):
                if task_raw.numel() > 0:
                    task_ids = [int(v) for v in task_raw.detach().reshape(-1).tolist()]
            elif isinstance(task_raw, (list, tuple)):
                for elem in task_raw:
                    if isinstance(elem, torch.Tensor) and elem.numel() > 0:
                        task_ids.extend(int(v) for v in elem.detach().reshape(-1).tolist())
                    elif isinstance(elem, (int, float)):
                        task_ids.append(int(elem))
            elif isinstance(task_raw, (int, float)):
                task_ids = [int(task_raw)]
            if task_ids:
                out["h3/mode_t2va"] = sum(1.0 for t in task_ids if t == H3_CONDITIONING_TASK_IDS["t2va"]) / len(task_ids)
                out["h3/mode_i2va"] = sum(1.0 for t in task_ids if t == H3_CONDITIONING_TASK_IDS["i2va"]) / len(task_ids)
        out["h3/caption_dropped"] = float(conditioning == "empty")
        return out

    def backward_loss(self, accelerator: Accelerator, loss: torch.Tensor) -> None:
        try:
            if getattr(self, "_batch_backward_performed", False):
                self._batch_backward_performed = False
                return
            scaled_loss = self._scale_backward_loss(loss)
            self._guard_loss_before_backward(accelerator, scaled_loss, context="in backward_loss")
            try:
                accelerator.backward(scaled_loss)
            except BaseException:
                self._clear_deferred_loss_guard()
                raise
        finally:
            # Checkpoint recomputation needs the hook capture through backward,
            # but keeping it until the next step wastes the exact headroom used
            # by validation and sampling between optimizer steps.
            if self._crepa is not None:
                self._crepa.clear_step()

    def _resolve_step_metrics(self, loss: torch.Tensor, metrics: dict) -> tuple[float, dict]:
        deferred = getattr(self, "_h3_deferred_loss_finite", None)
        if deferred is None:
            return super()._resolve_step_metrics(loss, metrics)
        sample = getattr(self, "_h3_deferred_loss_sample", None)
        context = getattr(self, "_h3_deferred_loss_context", None) or "in backward_loss"
        guard_key = "__h3_deferred_loss_finite__"
        sample_key = "__h3_deferred_loss_sample__"
        if isinstance(metrics, _H3StepMetrics):
            metrics_with_guard: dict = _H3StepMetrics()
            metrics_with_guard.update(metrics)
            metrics_with_guard.element_counts = list(metrics.element_counts)
        else:
            metrics_with_guard = dict(metrics)
        if metrics_with_guard.get(LOSS_FOR_AVERAGE_KEY) is None:
            metrics_with_guard[LOSS_FOR_AVERAGE_KEY] = loss.detach()
        metrics_with_guard[guard_key] = deferred.detach().to(dtype=torch.float32).reshape(())
        if isinstance(sample, torch.Tensor):
            metrics_with_guard[sample_key] = sample.detach().to(dtype=torch.float32).reshape(())
        try:
            resolved = self._materialize_metrics(metrics_with_guard)
        finally:
            self._clear_deferred_loss_guard()
        loss_ok = resolved.pop(guard_key)
        sample_val = resolved.pop(sample_key, float("nan"))
        if not bool(loss_ok):
            raise FloatingPointError(f"Non-finite H3 training loss detected {context}: {sample_val!r}")
        value = resolved.pop(LOSS_FOR_AVERAGE_KEY)
        return float(value.item() if hasattr(value, "item") else value), resolved

    def skip_optimizer_step(self, args, accelerator, network, transformer, global_step: int) -> bool:
        del accelerator, network, transformer, global_step
        return _H3Objective.from_args(args).eval_only

    @staticmethod
    def _materialize_metrics(metrics: dict) -> dict[str, float]:
        """Resolve every deferred tensor metric to a host float in one sync per device."""
        counts = metrics.element_counts if isinstance(metrics, _H3StepMetrics) else ()
        tensor_keys = [key for key, value in metrics.items() if torch.is_tensor(value)]
        tensors = [metrics[key].detach().reshape(()) for key in tensor_keys]
        tensors.extend(count for pair in counts for count in pair if torch.is_tensor(count))
        if not tensors and not counts:
            return metrics
        if not tensors:
            resolved_values: list[float] = []
        elif len({t.device for t in tensors}) == 1:
            resolved_values = torch.stack(tensors).tolist()
        else:
            resolved_values = [0.0] * len(tensors)
            by_device: dict[torch.device, list[tuple[int, torch.Tensor]]] = {}
            for idx, tensor in enumerate(tensors):
                by_device.setdefault(tensor.device, []).append((idx, tensor))
            for items in by_device.values():
                vals = torch.stack([t for _, t in items]).tolist()
                for (idx, _), val in zip(items, vals):
                    resolved_values[idx] = val
        resolved = iter(resolved_values)
        materialized = dict(metrics)
        for key in tensor_keys:
            materialized[key] = float(next(resolved))
        for video, audio in counts:
            video = next(resolved) if torch.is_tensor(video) else video
            audio = next(resolved) if torch.is_tensor(audio) else audio
            if video == 0 and audio == 0:
                materialized["h3/no_active_target"] = 1.0
        return materialized

    @classmethod
    def _average_batch_metrics(cls, item_metrics: list[dict[str, float | torch.Tensor]]) -> dict[str, float | torch.Tensor]:
        # Average deferred tensor metrics on the device and keep them deferred:
        # callers resolve everything in ONE host sync instead of one per item.
        metric_keys = set().union(*(metrics.keys() for metrics in item_metrics))
        averaged = _H3StepMetrics()
        for item in item_metrics:
            if isinstance(item, _H3StepMetrics):
                averaged.element_counts.extend(item.element_counts)
        for key in metric_keys:
            values = [metrics[key] for metrics in item_metrics if key in metrics]
            if any(torch.is_tensor(value) for value in values):
                first = next(value for value in values if torch.is_tensor(value))
                device = first.device
                stacked = [
                    value.detach().reshape(()).float()
                    if torch.is_tensor(value)
                    else torch.tensor(value, device=device, dtype=torch.float32)
                    for value in values
                ]
                averaged[key] = torch.stack(stacked).mean()
            else:
                averaged[key] = sum(values) / len(values)
        return averaged

    @staticmethod
    def _slice_batch_item(batch: dict, index: int, batch_size: int) -> dict:
        # Partially populated fields have one slot per item. Restore the batch
        # axis for their tensors so fixed-size readers (e.g. masks) see [1, ...].
        item = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
                item[key] = value[index : index + 1]
            elif isinstance(value, (list, tuple)) and len(value) == batch_size:
                slot = value[index]
                if slot is None:
                    continue
                if isinstance(slot, torch.Tensor) and any(entry is None for entry in value):
                    item[key] = slot.unsqueeze(0)
                else:
                    item[key] = value[index : index + 1]
            else:
                item[key] = value
        return item

    @staticmethod
    def _target_has_valid_elements(batch: dict, key: str, present: bool) -> bool:
        if not present:
            return False
        mask = batch.get(key)
        if mask is None:
            return True
        if isinstance(mask, (list, tuple)):
            if len(mask) != 1:
                raise ValueError(f"H3 {key} must contain one batch item")
            mask = mask[0]
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"H3 {key} must be a tensor")
        return bool(mask.any())

    def _process_single_batch(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        transformer,
        network,
        batch: dict[str, torch.Tensor],
        latents: torch.Tensor,
        noise: torch.Tensor,
        noise_scheduler,
        dit_dtype: torch.dtype,
        network_dtype: torch.dtype,
        vae,
        global_step: int,
        *,
        preservation_active_override: bool | None = None,
        dop_active_override: bool | None = None,
        audio_preservation_active_override: bool | None = None,
        cfg_consistency_active_override: bool | None = None,
        auxiliary_backward_scale: float = 1.0,
        guidance_active_override: bool | None = None,
        null_anchor_active_override: bool | None = None,
        guidance_scale_override: float | torch.Tensor | None = None,
        recipe_override: str | None = None,
        qwen_control_dropout_override: bool | None = None,
        rollout_active_override: bool | None = None,
        rollout_inactive_drawn_override: bool | None = None,
        crepa_update_similarity_threshold: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        del network_dtype, vae
        # EXPERIMENTAL: one presentation per step. A dropped step feeds the
        # control-free twin cached beside the control presentation to every
        # branch; no loss is rescaled, exactly as caption dropout does not.
        if qwen_control_dropout_override is None:
            self._step_qwen_control_dropout = args.h3_qwen_control_dropout_rate > 0 and self._qwen_control_dropout_active(
                accelerator, args.h3_qwen_control_dropout_rate
            )
        else:
            self._step_qwen_control_dropout = qwen_control_dropout_override
        # Keep the draw synchronized across ranks even when this item has no controls.
        self._step_qwen_control_dropout = self._step_qwen_control_dropout and H3_QWEN_CONTROL_VISUALS_KEY in batch
        self._step_reference_modality = self._draw_reference_modality(batch)
        has_video = "latents" in batch or latents.ndim == 5
        has_audio = H3_AUDIO_LATENTS_KEY in batch
        if not has_video and not has_audio:
            raise KeyError("MiniMax H3 cache contains no target modality")
        video_source = batch.get("latents", latents if latents.ndim == 5 else None)
        video_latents = video_source.to(device=accelerator.device, dtype=dit_dtype) if has_video else None
        audio_latents = batch[H3_AUDIO_LATENTS_KEY].to(device=accelerator.device, dtype=dit_dtype) if has_audio else None
        spatial_tokens = bool(args.h3_audio_only_spatial_tokens and not has_video and has_audio)
        if spatial_tokens:
            video_latents = self._build_audio_only_spatial_tokens(audio_latents)
        video_noise = (
            torch.randn_like(video_latents)
            if spatial_tokens
            else noise.to(device=accelerator.device, dtype=dit_dtype)
            if video_latents is not None
            else None
        )
        audio_noise = (
            noise.to(device=accelerator.device, dtype=dit_dtype)
            if audio_latents is not None and not has_video
            else torch.randn_like(audio_latents)
            if audio_latents is not None
            else None
        )
        # One-frame caches include a silent audio placeholder for packed-layout
        # parity, but their target remains an image and uses the image schedule.
        # Target slots are images too, one per latent frame.
        target_slots = _one_frame_target_slot_count(batch) if has_video else 0
        is_image = has_video and (video_latents.shape[2] == 1 or target_slots > 0)
        _require_one_frame_opt_in(args, batch, video_latents)
        if target_slots:
            video_noise = self._slot_coupled_noise(args, batch, video_noise)

        observed = args.h3_observed_modality
        if observed == "random":
            # One adapter covering joint generation, audio-driven video and
            # video-to-audio: the task is redrawn per step rather than fixed for
            # the run, so the model keeps all three rather than specialising.
            # Do not select a direction whose generated side is fully masked
            # (most commonly video-to-audio on a silent clip), because that
            # would spend a complete optimizer step on an exactly zero loss.
            valid_video = self._target_has_valid_elements(batch, "video_loss_mask", has_video)
            valid_audio = self._target_has_valid_elements(batch, "audio_loss_mask", has_audio)
            candidates = []
            if (valid_video and args.h3_video_loss_weight > 0) or (valid_audio and args.h3_audio_loss_weight > 0):
                candidates.append(None)
            if has_video and has_audio and valid_audio and args.h3_audio_loss_weight > 0:
                candidates.append("video")
            if has_video and has_audio and valid_video and args.h3_video_loss_weight > 0:
                candidates.append("audio")
            observed = candidates[int(torch.randint(0, len(candidates), (1,), device="cpu").item())] if candidates else None
        if observed is not None and not (has_video and has_audio):
            present = "video" if has_video else "audio" if has_audio else "neither"
            raise ValueError(
                f"--h3_observed_modality reads one modality while training the other, so batches must "
                f"carry both; this batch carries {present}. Cache the dataset with target_modalities = ['video', 'audio']."
            )

        base_sigma = self._sample_step_sigma(args, accelerator, batch, latents, noise, noise_scheduler, dit_dtype, is_image)
        inputs = prepare_joint_noisy_inputs(
            video_latents,
            audio_latents,
            video_noise,
            audio_noise,
            base_sigma,
            # Image sampling already returned its final shifted sigma. Video
            # batches instead receive H3's synchronized 12/3 shifts here.
            video_shift=1.0 if is_image else args.h3_shift_video,
            audio_shift=1.0 if is_image else args.h3_shift_audio,
            observed=observed,
        )

        inputs, self._step_row_video_timestep = self._apply_frame_sigma_jitter(
            args, inputs, video_latents, video_noise, base_sigma, is_image
        )
        self._bind_step_conditioning(inputs, batch, recipe_override)

        # H3 trains one item per step, so caption dropout is a single draw rather
        # than a per-sample mask. A dropped step trains the unconditional branch,
        # which is what gives the adapter a null prompt to contrast against at
        # inference; without it the model has never seen one.
        conditioning = "prompt"
        if args.h3_caption_dropout_rate > 0:
            missing_empty = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
            if missing_empty:
                raise KeyError("--h3_caption_dropout_rate requires --cache_guidance_empty; missing " + ", ".join(missing_empty))
            if float(torch.rand((), device="cpu")) < args.h3_caption_dropout_rate:
                conditioning = "empty"

        mask_stats = {}
        soar_auxiliary_loss = None
        soar_weight = float(getattr(args, "h3_soar_weight", 0.0) or 0.0)
        soar_points = int(getattr(args, "h3_soar_aux_points", 1))
        soar_normalizer = 1.0 + soar_weight * soar_points
        if soar_weight > 0:
            self._check_multi_backward(args, "SOAR auxiliary supervision")
            # SOAR deliberately uses the raw prompted adapted field.  It corrects
            # toward the original clean data and does not preserve a distilled
            # guidance field, hence the plain-objective compatibility gate.
            auxiliary_block_swap = bool(self.blocks_to_swap) and not getattr(self, "_block_swap_h2d_only", False)
            int8_context = getattr(transformer, "int8_attention_context", None)
            with (
                self._auxiliary_block_swap(transformer, auxiliary_block_swap),
                torch.no_grad(),
                int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
            ):
                rollout_prediction = self._predict(accelerator, transformer, batch, inputs, conditioning="prompt", role="rollout")
            next_base_sigma = (base_sigma.float() - 1.0 / int(args.h3_soar_rollout_steps)).clamp_min(0.0)
            auxiliary_losses = []
            for _ in range(soar_points):
                auxiliary_draw = torch.rand_like(next_base_sigma).clamp_min(torch.finfo(next_base_sigma.dtype).eps)
                auxiliary_base_sigma = next_base_sigma + (1.0 - next_base_sigma) * auxiliary_draw
                auxiliary_inputs = prepare_soar_auxiliary_inputs(
                    inputs,
                    video_latents,
                    audio_latents,
                    video_noise,
                    audio_noise,
                    rollout_prediction,
                    next_base_sigma,
                    auxiliary_base_sigma,
                    video_shift=1.0 if is_image else args.h3_shift_video,
                    audio_shift=1.0 if is_image else args.h3_shift_audio,
                )
                auxiliary_prediction = self._predict(accelerator, transformer, batch, auxiliary_inputs, conditioning="prompt")
                auxiliary_video_mask = self._mask_to_loss(
                    batch.get("video_loss_mask"), auxiliary_inputs.video_target, None, axis=-3
                )
                auxiliary_audio_mask = self._mask_to_loss(
                    batch.get("audio_loss_mask"), auxiliary_inputs.audio_target, None, axis=-1
                )
                auxiliary_result = joint_velocity_loss(
                    auxiliary_prediction,
                    auxiliary_inputs,
                    video_mask=auxiliary_video_mask,
                    audio_mask=auxiliary_audio_mask,
                    video_sample_weight=self._sample_weight(args, auxiliary_inputs.video_sigma) if has_video else None,
                    audio_sample_weight=(
                        self._sample_weight(args, auxiliary_inputs.audio_sigma, modality="audio") if has_audio else None
                    ),
                    balance=args.h3_loss_balance,
                    mask_stats=mask_stats,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=0.0 if spatial_tokens else args.h3_video_loss_weight,
                    audio_weight=args.h3_audio_loss_weight,
                )
                auxiliary_term = (soar_weight / soar_normalizer) * auxiliary_result.loss
                self._internal_backward(accelerator, auxiliary_term * auxiliary_backward_scale)
                auxiliary_losses.append(auxiliary_result.loss.detach())
                del auxiliary_prediction
            soar_auxiliary_loss = torch.stack(auxiliary_losses).sum()

        # A dropped step is already unconditional, so there is no guided field to
        # invert and both branches would evaluate the same empty prompt.
        # After the curriculum's snapshot the concept is supplied by the frozen
        # teacher, so the objectives that were acquiring it stand down. Their
        # presence in the same command is what makes one run possible; they never
        # run in the same step as the routing loss.
        routing_phase = _two_teacher_curriculum(args) and self._teacher_network is not None
        use_guidance = args.h3_guidance_distillation_scale is not None
        # Sparse guidance skips the empty forward entirely on an inactive step and
        # falls back to the ordinary velocity objective for that step.
        if use_guidance:
            use_guidance = (
                self._guidance_distillation_active(accelerator, args.h3_guidance_distillation_probability)
                if guidance_active_override is None
                else guidance_active_override
            )
        # Only configuration and shared decisions may gate collectives. Caption
        # dropout and sigma are local, so draw before applying either filter.
        null_anchor_probability = _anchor_probability(args)
        anchor_drawn = (
            bool(null_anchor_active_override)
            if null_anchor_active_override is not None
            else float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0) > 0
            and self._null_anchor_probability_active(accelerator, null_anchor_probability)
        )
        guidance_scale = (
            self._configured_guidance_scale(args, accelerator, inputs)
            if guidance_scale_override is None
            else guidance_scale_override
        )
        use_guidance = use_guidance and conditioning == "prompt" and not routing_phase
        field_preservation_active = _field_preservation_active(args, conditioning, global_step)
        field_base_prompt = field_base_empty = field_adapted_empty = None
        cfg_consistency_weight = float(getattr(args, "h3_cfg_consistency_weight", 0.0) or 0.0)
        cfg_consistency_prob = float(getattr(args, "h3_cfg_consistency_probability", 1.0))
        cfg_consistency_target = str(getattr(args, "h3_cfg_consistency_target", "base_prompt") or "base_prompt")
        cfg_consistency_normalize = str(getattr(args, "h3_cfg_consistency_normalize", "inv_s") or "inv_s")
        cfg_consistency_empty_fm_weight = float(getattr(args, "h3_cfg_consistency_empty_fm_weight", 0.0) or 0.0)
        if self._cfg_consistency_seed is None:
            self._cfg_consistency_seed = getattr(args, "seed", None)
        cfg_set_enabled = None
        if cfg_consistency_weight > 0:
            missing = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
            if missing:
                raise KeyError("--h3_cfg_consistency_weight requires --cache_guidance_empty; missing " + ", ".join(missing))
            if cfg_consistency_target == "base_prompt":
                cfg_set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_cfg_consistency_weight")
            # Draw on every rank before gating on local caption-dropout conditioning so DDP never deadlocks.
            cfg_consistency_drawn = (
                bool(cfg_consistency_active_override)
                if cfg_consistency_active_override is not None
                else self._cfg_consistency_active(accelerator, cfg_consistency_prob)
            )
            cfg_consistency_active = cfg_consistency_drawn and conditioning == "prompt" and not routing_phase
        else:
            cfg_consistency_active = False
        cfg_base_prompt = cfg_adapted_empty = None
        objective = _H3Objective.from_args(args)
        projection_scale = objective.projection_scale
        projection_active = projection_scale is not None and conditioning == "prompt"
        projection_references = None
        reamplify_active = bool(self._step_reamplify_active)
        reamplify_target_prediction = None
        if reamplify_active:
            missing = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
            if missing:
                raise KeyError("--h3_reamplify_scale requires --cache_guidance_empty; missing " + ", ".join(missing))
            if self._reamplify_snapshot_network is None and int(args.h3_reamplify_after) > 0:
                raise RuntimeError("reamplification is active without its frozen adapter snapshot")
        if projection_active:
            missing = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
            if missing:
                raise KeyError("--h3_projection_scale requires --cache_guidance_empty; missing " + ", ".join(missing))
        # The teacher's privilege lives entirely in its prompted presentation, so
        # there is no privileged null field to distil into a dropped step's
        # unconditional branch. Such a step keeps the ordinary data objective,
        # exactly as the guidance branch stands down on one.
        rollout_active = bool(getattr(args, "h3_rollout_supervision", False))
        if rollout_active:
            rollout_active = (
                self._rollout_supervision_active(accelerator, args.h3_rollout_probability)
                if rollout_active_override is None
                else rollout_active_override
            )
        rollout_active = rollout_active and conditioning == "prompt" and not routing_phase
        inactive_mode = getattr(args, "h3_rollout_inactive_supervision", "off")
        inactive_drawn = (
            self._rollout_inactive_supervision_active(accelerator, args.h3_rollout_inactive_probability)
            if rollout_inactive_drawn_override is None and inactive_mode != "off"
            else bool(rollout_inactive_drawn_override)
        )
        rollout_inactive = (
            inactive_mode != "off" and inactive_drawn and not rollout_active and conditioning == "prompt" and has_video
        )
        rollout_inactive_teacher_match = rollout_inactive and inactive_mode == "teacher_match"
        teacher_match_conditioned = rollout_inactive_teacher_match and float(base_sigma.float().mean()) <= float(
            args.h3_rollout_teacher_match_sigma_max
        )
        teacher_match_anchor = rollout_inactive_teacher_match and not teacher_match_conditioned
        inactive_teacher = inactive_teacher_empty = inactive_student_empty = None
        inactive_staged_term = None
        if rollout_inactive and inactive_mode == "teacher_gap":
            missing = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
            if missing:
                raise KeyError("teacher_gap requires empty conditioning caches; missing " + ", ".join(missing))
        reference_prediction = None
        sparse_teacher_prediction = None
        null_anchor_student = None
        null_anchor_reference = None
        null_anchor = None
        preservation_active = args.h3_base_preservation_loss_weight > 0 and (
            self._base_preservation_active(accelerator, args.h3_base_preservation_probability)
            if preservation_active_override is None
            else preservation_active_override
        )
        audio_preservation_weight = float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0)
        if self._audio_preservation_seed is None:
            self._audio_preservation_seed = getattr(args, "seed", None)
        audio_preservation_active = audio_preservation_weight > 0 and (
            self._audio_preservation_active(accelerator, float(getattr(args, "h3_audio_preservation_probability", 1.0)))
            if audio_preservation_active_override is None
            else audio_preservation_active_override
        )
        dop_active = (
            args.h3_dop_loss_weight > 0
            and (
                self._dop_probability_active(accelerator, args.h3_dop_probability)
                if dop_active_override is None
                else dop_active_override
            )
            and conditioning == "prompt"
        )
        dop_reference_prediction = None
        teacher_concept_prediction = None
        matching_teacher_prediction = None
        repair_frozen = None
        repair_configured = getattr(args, "h3_repair_reference", None) is not None
        repair_preservation_active = repair_configured and self._repair_preservation_active(
            accelerator, float(args.h3_repair_preservation_probability)
        )
        repair_preservation_reference = None
        repair_active = repair_configured and not repair_preservation_active
        repair_caption_active = (
            repair_active
            and args.h3_repair_reference == "caption"
            and self._repair_caption_active(accelerator, float(args.h3_repair_caption_probability))
        )
        repair_empty_frozen = None
        repair_reference_student = None
        repair_reference_term = None
        repair_null_anchor_term = None
        teacher_conditioned = False
        if getattr(args, "h3_teacher_matching", False):
            teacher_conditioned = _teacher_conditioned(args, float(base_sigma.reshape(-1)[0]))
        two_teacher_bare_loss = None
        # One device read per batch for every sigma gate together; the gates
        # share the value, so the three checks below cost no further syncs.
        step_video_sigma = (
            _step_video_sigma(inputs)
            if (
                float(getattr(args, "h3_two_teacher_sigma_min", 0.0) or 0.0) > 0
                or float(getattr(args, "h3_guidance_null_anchor_sigma_min", 0.0) or 0.0) > 0
                or float(getattr(args, "h3_dop_sigma_min", 0.0) or 0.0) > 0
            )
            else 0.0
        )
        two_teacher_active = (
            float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0) > 0
            and self._teacher_network is not None
            and conditioning == "prompt"
            and _two_teacher_sigma_active(args, step_video_sigma)
        )
        dop_backward = dop_active and _dop_sigma_active(args, step_video_sigma)
        if dop_backward or two_teacher_active:
            self._check_multi_backward(args, "DOP" if dop_backward else "Two-teacher supervision")
        sparse_teacher_weight = objective.sparse_teacher_weight
        sparse_config = getattr(transformer, "reference_sparse_config", None)
        if sparse_teacher_weight > 0:
            if network is None:
                raise ValueError("--h3_sparse_teacher_loss_weight requires a trainable network")
            if sparse_config is None:
                raise ValueError("--h3_sparse_teacher_loss_weight requires sparse reference attention")
            sparse_teacher_budgets = getattr(self, "_sparse_teacher_budgets", ())
            if sparse_teacher_budgets:
                sparse_config = replace(
                    getattr(self, "_sparse_teacher_base_config", sparse_config),
                    topk_blocks=sparse_teacher_budgets[
                        (getattr(args, "h3_sparse_teacher_budget_offset", 0) + global_step) % len(sparse_teacher_budgets)
                    ],
                )
                transformer.enable_reference_sparse_attention(sparse_config, transformer.reference_sparse_router)
        if dop_active or two_teacher_active:
            missing_dop = [
                key for key in (H3_DOP_TEXT_HIDDEN_KEY, H3_DOP_TEXT_TOKEN_TAGS_KEY, H3_DOP_CONFIG_KEY) if key not in batch
            ]
            if missing_dop:
                raise KeyError(
                    "H3 DOP requires text caches written with --h3_dop_trigger and --h3_dop_class_prompt or --h3_dop_caption_mode bare; missing "
                    + ", ".join(missing_dop)
                )
            cached_identity = batch[H3_DOP_CONFIG_KEY]
            if isinstance(cached_identity, (list, tuple)):
                cached_identity = cached_identity[0]
            cached_identity = cached_identity.reshape(-1).cpu()
            if not torch.equal(
                cached_identity, dop_config_identity(args.h3_dop_trigger, args.h3_dop_class_prompt, args.h3_dop_caption_mode)
            ):
                raise ValueError(
                    "H3 DOP cache identity does not match the requested trigger, class prompt and caption mode; re-cache conditioning"
                )
        # H2D-only LoRA rings self-heal at same-direction forward boundaries.
        # Classic swap (and the dense trainable ring) instead expects backward
        # to restore the training layout and must explicitly enter forward-only
        # mode around no-grad teacher passes.
        # The null anchor's frozen reference forward is a no-grad teacher pass
        # like the others and needs the same forward-only bracket; without it a
        # run with nothing but the anchor left classic swap in the training
        # layout after a forward that never ran its backward.
        video_sample_weight = self._sample_weight(args, inputs.video_sigma) if has_video else None
        audio_sample_weight = self._sample_weight(args, inputs.audio_sigma, modality="audio") if has_audio else None
        video_weight = 0.0 if observed == "video" or spatial_tokens else args.h3_video_loss_weight
        audio_weight = 0.0 if observed == "audio" else args.h3_audio_loss_weight
        effective_video_mask = self._mask_to_loss(
            self._extension_masked(batch.get("video_loss_mask"), inputs.video_target, self._active_extension_video_frames, axis=-3),
            inputs.video_target,
            None if self._step_mask is None else self._step_mask.video_latent,
            axis=-3,
        )
        effective_audio_mask = self._mask_to_loss(
            self._extension_masked(
                batch.get("audio_loss_mask"), inputs.audio_target, self._active_extension_audio_latents, axis=-1
            ),
            inputs.audio_target,
            None if self._step_mask is None else self._step_mask.audio_latent,
            axis=-1,
        )

        null_anchor_active = anchor_drawn and conditioning == "prompt" and _null_anchor_sigma_active(args, step_video_sigma)
        null_anchor_staged = False

        def null_anchor_loss():
            scheduled_weight = _null_anchor_weight_at(args, global_step)
            return (
                scheduled_weight
                / null_anchor_probability
                * joint_prediction_loss(
                    null_anchor_student,
                    null_anchor_reference,
                    video_mask=effective_video_mask,
                    audio_mask=effective_audio_mask,
                    video_sample_weight=video_sample_weight,
                    audio_sample_weight=audio_sample_weight,
                    balance=args.h3_loss_balance,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=video_weight,
                    audio_weight=audio_weight,
                ).loss
            )

        classic_swap = bool(self.blocks_to_swap) and not getattr(self, "_block_swap_h2d_only", False)
        auxiliary_block_swap = classic_swap and (
            use_guidance
            or repair_active
            or repair_preservation_active
            or preservation_active
            or dop_active
            or null_anchor_active
            or two_teacher_active
            or sparse_teacher_weight > 0
            or field_preservation_active
            or (cfg_consistency_active and cfg_consistency_target == "base_prompt")
            or projection_active
            or getattr(args, "h3_teacher_matching", False)
        )
        repair_reference_weight = float(getattr(args, "h3_repair_reference_weight", 0.0) or 0.0) if repair_active else 0.0
        repair_null_anchor_weight = float(getattr(args, "h3_repair_null_anchor_weight", 0.0) or 0.0) if repair_active else 0.0
        repair_student_reuses_primary = conditioning == "empty" and (
            (repair_caption_active and repair_reference_weight > 0) or repair_null_anchor_weight > 0
        )

        # Resolve staged routes before even the first teacher forward. Retaining
        # dense gradients between backwards would defeat fused training's memory bound.
        cfg_consistency_detach_empty = bool(getattr(args, "h3_cfg_consistency_detach_empty", False))
        staged_cfg = (
            cfg_consistency_active
            and not cfg_consistency_detach_empty
            and (classic_swap or bool(getattr(args, "h3_cfg_consistency_staged", False)))
        )
        # Both objectives below consume the very same batch, inputs, prompt/empty
        # presentations and fork_rng entry. CFG alone strips overlays and runtime
        # bases. Keep separate draws if another teacher can intervene or dropout
        # can change the conditioning or adapter path.
        share_fields = (
            field_preservation_active
            and cfg_consistency_active
            and cfg_consistency_target == "base_prompt"
            and self._overlay_network is None
            and not self._runtime_base_networks
            and not self._step_qwen_control_dropout
            and not args.h3_caption_dropout_rate
            and not args.h3_qwen_control_dropout_rate
            and not getattr(args, "network_dropout", None)
            and not any("dropout" in arg for arg in (getattr(args, "network_args", None) or ()))
            and not any(
                getattr(module, "dropout", None) or getattr(module, "rank_dropout", None) or getattr(module, "module_dropout", None)
                for module in getattr(accelerator.unwrap_model(network), "unet_loras", ())
            )
            and not any(
                (
                    null_anchor_active,
                    dop_active,
                    two_teacher_active,
                    projection_active,
                    preservation_active,
                    repair_active,
                    use_guidance,
                    sparse_teacher_weight > 0,
                    getattr(args, "h3_teacher_matching", False),
                )
            )
        )
        classic_staged_rollout = rollout_active and classic_swap
        inactive_fused = rollout_inactive and bool(getattr(args, "h3_rollout_fused_teacher", False))
        staged_gap = rollout_inactive and not inactive_fused and inactive_mode == "teacher_gap" and classic_swap
        if staged_cfg:
            self._check_multi_backward(args, "Staged CFG consistency")
        if auxiliary_block_swap and (field_preservation_active or null_anchor_active):
            self._check_multi_backward(args, "Staged field preservation or null anchor")
        if auxiliary_block_swap and repair_caption_active and repair_reference_weight > 0 and not repair_student_reuses_primary:
            self._check_multi_backward(args, "Staged caption repair")
        if classic_staged_rollout or staged_gap:
            self._check_multi_backward(args, "Staged rollout")
        if auxiliary_block_swap:
            # Teacher branches have no backward pass. Classic block swap in
            # training mode leaves the forward prefix on CPU for its backward
            # hooks to restore, so every auxiliary forward must use the cyclic
            # forward-only schedule and return to the training layout before
            # the graph-carrying student forward.
            transformer.switch_block_swap_for_inference()
        try:
            if repair_preservation_active:
                preservation_toggle = self._runtime_network_toggle(accelerator, network, "--h3_repair_preservation_probability")
                preservation_int8 = getattr(transformer, "int8_attention_context", None)
                with (
                    torch.random.fork_rng(devices=[accelerator.device] if accelerator.device.type == "cuda" else []),
                    torch.no_grad(),
                    preservation_int8(auxiliary=True) if callable(preservation_int8) else nullcontext(),
                ):
                    preservation_toggle(False)
                    try:
                        repair_preservation_reference = self._predict(
                            accelerator, transformer, batch, inputs, conditioning=conditioning
                        )
                    finally:
                        preservation_toggle(True)
            attn_vid_iso = self._attn_vid_iso
            if attn_vid_iso is not None:
                attn_vid_iso.begin_step()
            if repair_active:
                missing = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
                if missing:
                    raise KeyError("--h3_repair_reference requires --cache_guidance_empty; missing " + ", ".join(missing))
                set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_repair_reference")
                int8_context = getattr(transformer, "int8_attention_context", None)
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []

                def frozen_repair_branch(branch_batch, conditioning_branch):
                    with (
                        torch.random.fork_rng(devices=fork_devices),
                        torch.no_grad(),
                        int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                    ):
                        set_enabled(False)
                        try:
                            return self._predict(accelerator, transformer, branch_batch, inputs, conditioning=conditioning_branch)
                        finally:
                            set_enabled(True)

                # Anchor selection may lazily seed its dedicated Python stream
                # from the global CPU generator. Complete that bookkeeping before
                # any model branch captures the shared entry RNG.
                anchors = (
                    self._repair_caption_anchors(batch, int(args.h3_repair_caption_anchors))
                    if args.h3_repair_reference == "caption" and repair_caption_active
                    else None
                )
                if conditioning == "empty" and attn_vid_iso is not None and has_video:
                    with attn_vid_iso.capture(
                        accelerator.unwrap_model(transformer),
                        accelerator.unwrap_model(network),
                        role="empty",
                        include_out=True,
                    ):
                        conditioned_teacher = frozen_repair_branch(batch, conditioning)
                else:
                    conditioned_teacher = frozen_repair_branch(batch, conditioning)
                repair_anchor_can_apply = args.h3_repair_null_anchor_weight > 0 and (
                    conditioning == "empty"
                    or (args.h3_repair_reference == "caption" and repair_caption_active and args.h3_repair_reference_weight > 0)
                )
                needs_empty = (
                    args.h3_repair_reference == "empty" or args.h3_repair_caption_probability < 1.0 or repair_anchor_can_apply
                )
                if needs_empty:
                    if conditioning == "empty":
                        empty_reference = conditioned_teacher
                    elif attn_vid_iso is not None and has_video:
                        with attn_vid_iso.capture(
                            accelerator.unwrap_model(transformer),
                            accelerator.unwrap_model(network),
                            role="empty",
                            include_out=True,
                        ):
                            empty_reference = frozen_repair_branch(batch, "empty")
                    else:
                        empty_reference = frozen_repair_branch(batch, "empty")
                    repair_empty_frozen = (conditioned_teacher, empty_reference)
                if args.h3_repair_reference == "empty":
                    repair_frozen = repair_empty_frozen
                elif repair_caption_active:
                    caption_predictions = [
                        frozen_repair_branch(
                            substituted_caption_batch(
                                batch,
                                H3_EMPTY_TEXT_HIDDEN_KEY,
                                anchor_hidden,
                                empty_tags_key=H3_EMPTY_TEXT_TOKEN_TAGS_KEY if anchor_tags is not None else None,
                                replacement_tags=anchor_tags,
                            ),
                            "empty",
                        )
                        for anchor_hidden, anchor_tags in anchors
                    ]
                    repair_frozen = (conditioned_teacher, caption_marginal_reference(caption_predictions))
            if field_preservation_active:
                missing = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
                if missing:
                    raise KeyError("--h3_field_preservation_weight requires --cache_guidance_empty; missing " + ", ".join(missing))
                set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_field_preservation_weight")
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                int8_context = getattr(transformer, "int8_attention_context", None)

                def frozen_field_branch(branch, toggle=set_enabled, attention=int8_context, devices=fork_devices):
                    with (
                        torch.random.fork_rng(devices=devices),
                        torch.no_grad(),
                        attention(auxiliary=True) if callable(attention) else nullcontext(),
                    ):
                        toggle(False)
                        try:
                            return self._predict(accelerator, transformer, batch, inputs, conditioning=branch)
                        finally:
                            toggle(True)

            if cfg_consistency_active and cfg_consistency_target == "velocity":
                cfg_base_prompt = H3ModelPrediction(video=inputs.video_target, audio=inputs.audio_target)
            elif cfg_consistency_active and not share_fields:
                cfg_fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                cfg_int8_context = getattr(transformer, "int8_attention_context", None)
                with (
                    torch.random.fork_rng(devices=cfg_fork_devices),
                    torch.no_grad(),
                    cfg_int8_context(auxiliary=True) if callable(cfg_int8_context) else nullcontext(),
                    self._overlay_disabled(True),
                    self._runtime_base_enabled(False),
                ):
                    cfg_set_enabled(False)
                    try:
                        cfg_base_prompt = self._predict(accelerator, transformer, batch, inputs, conditioning="prompt")
                    finally:
                        cfg_set_enabled(True)

            if getattr(args, "h3_teacher_matching", False):
                teacher_batch, teacher_mode = self._teacher_matching_batch(args, batch, inputs, teacher_conditioned)
                set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_teacher_matching")
                original_mode = self.backend.mode
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                int8_context = getattr(transformer, "int8_attention_context", None)
                with torch.random.fork_rng(devices=fork_devices):
                    set_enabled(False)
                    self.backend.mode = teacher_mode
                    try:
                        with torch.no_grad(), int8_context(auxiliary=True) if callable(int8_context) else nullcontext():
                            matching_teacher_prediction = self._predict(
                                accelerator, transformer, teacher_batch, inputs, conditioning="prompt"
                            )
                    finally:
                        self.backend.mode = original_mode
                        set_enabled(True)
            fused_teachers = bool(
                args.h3_fuse_frozen_teachers
                and use_guidance
                and preservation_active
                and args.h3_guidance_null_source == "frozen"
                and getattr(self.backend, "supports_paired_conditioning", False)
            )
            fused_teachers_completed = False
            if fused_teachers:
                missing_empty = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
                if missing_empty:
                    raise KeyError(
                        "guidance-consistent H3 training requires --cache_guidance_empty; missing " + ", ".join(missing_empty)
                    )
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_fuse_frozen_teachers")
                int8_context = getattr(transformer, "int8_attention_context", None)
                with (
                    torch.random.fork_rng(devices=fork_devices),
                    torch.no_grad(),
                    int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                ):
                    set_enabled(False)
                    try:
                        try:
                            paired_prediction = self._predict(
                                accelerator,
                                transformer,
                                batch,
                                inputs,
                                conditioning=("empty", conditioning),
                            )
                        except H3PairedConditioningUnsupportedError as error:
                            if not getattr(self, "_paired_teacher_fallback_warned", False):
                                logger.warning("%s", error)
                                self._paired_teacher_fallback_warned = True
                        else:
                            empty_prediction, reference_prediction = self._split_paired_prediction(paired_prediction)
                            fused_teachers_completed = True
                    finally:
                        set_enabled(True)

            if use_guidance and not fused_teachers_completed:
                missing_empty = [key for key in (H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY) if key not in batch]
                if missing_empty:
                    raise KeyError(
                        "guidance-consistent H3 training requires --cache_guidance_empty; missing " + ", ".join(missing_empty)
                    )
                # The empty branch calibrates the distilled field but is not itself
                # optimized. Evaluate it first without retaining its autograd graph.
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                int8_context = getattr(transformer, "int8_attention_context", None)
                # A frozen null branch is a fixed anchor: the adapter is disabled
                # for this forward only, so the field the guidance correction
                # inverts cannot drift along with the adapter that is being
                # trained against it.
                with (
                    torch.random.fork_rng(devices=fork_devices),
                    torch.no_grad(),
                    int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                    self._guidance_null_context(args, accelerator, network),
                ):
                    empty_prediction = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
            null_anchor_weight = float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0)
            if null_anchor_active:
                # Hold the EMPTY-prompt prediction where the checkpoint had it, and
                # leave the prompted one entirely free.
                #
                # Why the empty branch and not the prompted one: preserving the
                # PROMPTED branch fights the data term directly -- it says "do not change
                # your answer to the prompt", which is the thing training is for --
                # whereas the empty branch is a degree of freedom that learning a concept
                # does not need, so constraining it is nearly free of that conflict.
                #
                # What the evidence does and does not say. It was adopted on the strength
                # of a field-distance metric built from (prompted - empty), which this
                # term directly holds still; that reading was circular and is withdrawn.
                # What survives is measured where the empty branch cancels out of the
                # arithmetic -- prompted-branch drift against the checkpoint -- where the
                # anchored arm sits about 0.03 closer across five matched points, and a
                # six-pair blind render comparison at matched learning that went 6-0.
                # One seed, small corpora.
                #
                # Costs one grad forward and one no-grad forward, about 1.8x a step.
                # Skipped on a caption-dropout step, where the data objective is already
                # training the empty branch toward the clip and two instructions would
                # be aimed at one prediction.
                null_anchor_toggle = self._runtime_network_toggle(accelerator, network, "--h3_guidance_null_anchor_weight")
                anchor_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                anchor_int8 = getattr(transformer, "int8_attention_context", None)
                stage_null_anchor = auxiliary_block_swap
                if getattr(args, "h3_null_anchor_shared_draws", False) or stage_null_anchor:
                    # The same discipline the rollout pairs use: capture the entry RNG
                    # so the frozen reference draws the SAME conditioning noise as the
                    # student rather than the continuation of its stream. ``fork_rng``
                    # alone would only restore the state the student left behind.
                    anchor_cpu_rng = torch.get_rng_state()
                    anchor_cuda_rng = [torch.cuda.get_rng_state(device) for device in anchor_devices]
                if stage_null_anchor:
                    # Consume the same draw as the ordinary live student while
                    # leaving no graph whose streamed weights a later reference
                    # forward could repoint. The live pass is replayed below.
                    with torch.no_grad():
                        self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
                else:
                    with self._trainable_block_swap(transformer, auxiliary_block_swap):
                        null_anchor_student = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
                if getattr(args, "h3_null_anchor_reuse_empty", False) and use_guidance and args.h3_guidance_null_source == "frozen":
                    # The guidance step already computed exactly this tensor: the
                    # frozen base's empty-prompt prediction at this state, under
                    # the same no-grad/int8-aux context. The two forwards differed
                    # only in which draw of the 0.001-sigma conditioning noise they
                    # consumed -- the reference now shares the guidance branch's
                    # draw, which is an equally valid sample of the same
                    # conditioning distribution (the student's own draw is
                    # independent of both either way).
                    null_anchor_reference = empty_prediction
                else:
                    with (
                        torch.random.fork_rng(devices=anchor_devices),
                        torch.no_grad(),
                        anchor_int8(auxiliary=True) if callable(anchor_int8) else nullcontext(),
                    ):
                        if getattr(args, "h3_null_anchor_shared_draws", False):
                            torch.set_rng_state(anchor_cpu_rng)
                            for device, rng_state in zip(anchor_devices, anchor_cuda_rng):
                                torch.cuda.set_rng_state(rng_state, device)
                        null_anchor_toggle(False)
                        try:
                            null_anchor_reference = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
                        finally:
                            null_anchor_toggle(True)
                if stage_null_anchor:
                    # The field objective stages another live derivative later.
                    # Replay the student from its original entry RNG only after
                    # the frozen reference has finished, then backpropagate while
                    # the classic ring still points at this live graph.
                    with torch.random.fork_rng(devices=anchor_devices):
                        torch.set_rng_state(anchor_cpu_rng)
                        for device, rng_state in zip(anchor_devices, anchor_cuda_rng):
                            torch.cuda.set_rng_state(rng_state, device)
                        with self._trainable_block_swap(transformer, auxiliary_block_swap):
                            null_anchor_student = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
                            null_anchor = null_anchor_loss()
                            self._internal_backward(accelerator, null_anchor * auxiliary_backward_scale)
                    null_anchor = null_anchor.detach()
                    null_anchor_student = null_anchor_reference = None
                    null_anchor_staged = True
            if preservation_active and not fused_teachers_completed:
                set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_base_preservation_loss_weight")
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                # Restoring the RNG state makes the following trainable pass reuse
                # the stochastic conditioning rows sampled by the frozen branch.
                with torch.random.fork_rng(devices=fork_devices):
                    set_enabled(False)
                    try:
                        int8_context = getattr(transformer, "int8_attention_context", None)
                        with torch.no_grad(), int8_context(auxiliary=True) if callable(int8_context) else nullcontext():
                            reference_prediction = self._predict(
                                accelerator,
                                transformer,
                                batch,
                                inputs,
                                # Match the student's conditioning, or a dropped step
                                # would pull the unconditional branch toward the
                                # frozen base's conditional prediction.
                                conditioning=conditioning,
                            )
                    finally:
                        set_enabled(True)
            if sparse_teacher_weight > 0:
                dense_teacher_config = replace(sparse_config, topk_blocks=1_000_000)
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                with torch.random.fork_rng(devices=fork_devices):
                    with self._network_enabled(accelerator, network, False, "--h3_sparse_teacher_loss_weight"), torch.no_grad():
                        try:
                            transformer.enable_reference_sparse_attention(dense_teacher_config, transformer.reference_sparse_router)
                            sparse_teacher_prediction = self._predict(
                                accelerator,
                                transformer,
                                batch,
                                inputs,
                                conditioning=conditioning,
                            )
                        finally:
                            transformer.enable_reference_sparse_attention(sparse_config, transformer.reference_sparse_router)
            if two_teacher_active:
                set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_two_teacher_loss_weight")
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                int8_context = getattr(transformer, "int8_attention_context", None)

                def teacher_forward(cond, concept: bool):
                    # Every teacher arm starts from the same RNG state as the
                    # student passes below, so the stochastic conditioning rows
                    # are shared and the two targets differ only by the prompt
                    # and by which frozen adapter is live.
                    with torch.random.fork_rng(devices=fork_devices):
                        set_enabled(False)
                        self._teacher_network.set_enabled(concept)
                        try:
                            with (
                                torch.no_grad(),
                                int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                            ):
                                return self._predict(accelerator, transformer, batch, inputs, conditioning=cond)
                        finally:
                            self._teacher_network.set_enabled(False)
                            set_enabled(True)

                # The concept teacher under the trigger, and the untouched base
                # under the trigger-free presentation: the two targets the
                # student is asked to hold at the same state.
                teacher_concept_prediction = teacher_forward(conditioning, True)
                teacher_bare_prediction = teacher_forward("dop", False)
            dop_active = dop_backward
            if dop_active:
                set_enabled = self._runtime_network_toggle(accelerator, network, "--h3_dop_loss_weight")
                fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
                int8_context = getattr(transformer, "int8_attention_context", None)
                # The frozen arm starts from the same RNG state as the trainable
                # DOP pass below, so both sample the same stochastic conditioning rows.
                with torch.random.fork_rng(devices=fork_devices):
                    set_enabled(False)
                    try:
                        with torch.no_grad(), int8_context(auxiliary=True) if callable(int8_context) else nullcontext():
                            dop_reference_prediction = self._predict(accelerator, transformer, batch, inputs, conditioning="dop")
                    finally:
                        set_enabled(True)
        finally:
            if auxiliary_block_swap:
                transformer.switch_block_swap_for_training()

        dop_term = None
        if dop_reference_prediction is not None:
            # Backpropagate this auxiliary graph before constructing the primary
            # graph. This keeps classic block swapping valid and bounds activation
            # memory even when the rewritten prompt has a different packed length.
            dop_prediction = self._predict(accelerator, transformer, batch, inputs, conditioning="dop")
            dop_video_mask = self._mask_to_loss(
                self._extension_masked(
                    batch.get("video_loss_mask"), inputs.video_target, self._active_extension_video_frames, axis=-3
                ),
                inputs.video_target,
                None if self._step_mask is None else self._step_mask.video_latent,
                axis=-3,
            )
            dop_audio_mask = self._mask_to_loss(
                self._extension_masked(
                    batch.get("audio_loss_mask"), inputs.audio_target, self._active_extension_audio_latents, axis=-1
                ),
                inputs.audio_target,
                None if self._step_mask is None else self._step_mask.audio_latent,
                axis=-1,
            )
            dop_preservation = joint_prediction_loss(
                dop_prediction,
                dop_reference_prediction,
                video_mask=dop_video_mask,
                audio_mask=dop_audio_mask,
                video_sample_weight=self._sample_weight(args, inputs.video_sigma) if has_video else None,
                audio_sample_weight=self._sample_weight(args, inputs.audio_sigma, modality="audio") if has_audio else None,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=0.0 if observed == "video" or spatial_tokens else args.h3_video_loss_weight,
                audio_weight=0.0 if observed == "audio" else args.h3_audio_loss_weight,
            )
            dop_term = (args.h3_dop_loss_weight / args.h3_dop_probability) * dop_preservation.loss
            self._internal_backward(accelerator, dop_term * auxiliary_backward_scale)
            del dop_prediction

        if two_teacher_active:
            # The bare arm is an auxiliary graph backpropagated before the primary
            # forward, for the same reason the DOP pass is: it keeps classic block
            # swapping valid and bounds activation memory when the rewritten prompt
            # has a different packed length.
            # Forked like the teacher arms: this pass must leave the RNG where it
            # found it, so the primary forward below starts from the same state the
            # concept teacher was evaluated at and the two arms of each pair share
            # their stochastic conditioning rows.
            with torch.random.fork_rng(devices=[accelerator.device] if accelerator.device.type == "cuda" else []):
                two_teacher_bare_prediction = self._predict(accelerator, transformer, batch, inputs, conditioning="dop")
            two_teacher_video_mask = self._mask_to_loss(
                self._extension_masked(
                    batch.get("video_loss_mask"), inputs.video_target, self._active_extension_video_frames, axis=-3
                ),
                inputs.video_target,
                None if self._step_mask is None else self._step_mask.video_latent,
                axis=-3,
            )
            two_teacher_audio_mask = self._mask_to_loss(
                self._extension_masked(
                    batch.get("audio_loss_mask"), inputs.audio_target, self._active_extension_audio_latents, axis=-1
                ),
                inputs.audio_target,
                None if self._step_mask is None else self._step_mask.audio_latent,
                axis=-1,
            )
            two_teacher_bare_loss = joint_prediction_loss(
                two_teacher_bare_prediction,
                teacher_bare_prediction,
                video_mask=two_teacher_video_mask,
                audio_mask=two_teacher_audio_mask,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=0.0 if observed == "video" or spatial_tokens else args.h3_video_loss_weight,
                audio_weight=0.0 if observed == "audio" else args.h3_audio_loss_weight,
            ).loss
            bare_term = float(args.h3_two_teacher_loss_weight) * float(args.h3_two_teacher_bare_weight) * two_teacher_bare_loss
            self._internal_backward(accelerator, bare_term * auxiliary_backward_scale)
            del two_teacher_bare_prediction, teacher_bare_prediction

        def detached_prediction(prediction):
            return H3ModelPrediction(
                None if prediction.video is None else prediction.video.detach(),
                None if prediction.audio is None else prediction.audio.detach(),
            )

        def auxiliary_fields(*, field: bool, cfg: bool, staged: bool):
            # One graph per compatible pair. Each fork starts at the same RNG
            # state, including reference noise. Only frozen calls use auxiliary
            # attention. Never retain a streamed graph across another forward.
            devices = [accelerator.device] if accelerator.device.type == "cuda" else []
            base_prompt = cfg_base_prompt
            base_empty = None
            empty = None
            empty_no_grad = (not field) and cfg and cfg_consistency_detach_empty
            aux_fields_swap = classic_swap and (field or empty_no_grad or staged)
            if aux_fields_swap:
                transformer.switch_block_swap_for_inference()
            try:
                if field:
                    base_prompt = frozen_field_branch("prompt")
                    base_empty = frozen_field_branch("empty")
                if empty_no_grad:
                    empty_iso_ctx = (
                        attn_vid_iso.capture(
                            accelerator.unwrap_model(transformer),
                            accelerator.unwrap_model(network),
                            role="empty",
                            include_out=True,
                        )
                        if (attn_vid_iso is not None and has_video and not attn_vid_iso.has_role("empty"))
                        else nullcontext()
                    )
                    with torch.random.fork_rng(devices=devices), torch.no_grad(), empty_iso_ctx:
                        empty = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
                elif staged:
                    with torch.random.fork_rng(devices=devices), torch.no_grad():
                        probe = self._predict(accelerator, transformer, batch, inputs, conditioning="prompt")
            finally:
                if aux_fields_swap:
                    transformer.switch_block_swap_for_training()
            if empty is None:
                empty_iso_ctx = (
                    attn_vid_iso.capture(
                        accelerator.unwrap_model(transformer),
                        accelerator.unwrap_model(network),
                        role="empty",
                        include_out=True,
                    )
                    if (attn_vid_iso is not None and has_video and not attn_vid_iso.has_role("empty"))
                    else nullcontext()
                )
                with torch.random.fork_rng(devices=devices), empty_iso_ctx:
                    empty = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
            if staged and not empty_no_grad:
                probe = detached_prediction(probe)
                options = dict(
                    video_mask=effective_video_mask,
                    audio_mask=effective_audio_mask,
                    video_sample_weight=video_sample_weight,
                    audio_sample_weight=audio_sample_weight,
                    balance=args.h3_loss_balance,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=video_weight,
                    audio_weight=audio_weight,
                )
                partial = 0.0
                if field:
                    preserved = guidance_field_preservation_loss(probe, empty, base_prompt, base_empty, **options)
                    partial = float(args.h3_field_preservation_weight) * preserved.loss
                if cfg and not cfg_consistency_detach_empty:
                    consistency = cfg_consistency_loss(
                        probe,
                        empty,
                        base_prompt,
                        base_sigma,
                        video_scales=self._cfg_consistency_video_scales,
                        audio_scales=self._cfg_consistency_audio_scales,
                        normalize=cfg_consistency_normalize,
                        empty_fm_weight=cfg_consistency_empty_fm_weight,
                        **options,
                    )
                    partial = partial + (cfg_consistency_weight / cfg_consistency_prob) * consistency.loss
                self._internal_backward(accelerator, partial * auxiliary_backward_scale)
                empty = detached_prediction(empty)
            return base_prompt, base_empty, empty

        if field_preservation_active:
            field_base_prompt, field_base_empty, field_adapted_empty = auxiliary_fields(
                field=True, cfg=share_fields, staged=auxiliary_block_swap or (share_fields and staged_cfg)
            )
        if share_fields:
            cfg_base_prompt, cfg_adapted_empty = field_base_prompt, field_adapted_empty
        elif cfg_consistency_active:
            _, _, cfg_adapted_empty = auxiliary_fields(field=False, cfg=True, staged=staged_cfg)

        def repair_null_anchor_loss(student):
            return (
                repair_null_anchor_weight
                * joint_prediction_loss(
                    student,
                    repair_empty_frozen[1],
                    video_mask=effective_video_mask,
                    audio_mask=effective_audio_mask,
                    video_sample_weight=video_sample_weight,
                    audio_sample_weight=audio_sample_weight,
                    balance=args.h3_loss_balance,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=video_weight,
                    audio_weight=audio_weight,
                ).loss
            )

        if repair_caption_active and repair_reference_weight > 0:
            repair_devices = [accelerator.device] if accelerator.device.type == "cuda" else []

            def repair_reference_loss(student):
                return (
                    repair_reference_weight
                    / float(args.h3_repair_caption_probability)
                    * joint_prediction_loss(
                        student,
                        repair_frozen[1],
                        video_mask=effective_video_mask,
                        audio_mask=effective_audio_mask,
                        video_sample_weight=video_sample_weight,
                        audio_sample_weight=audio_sample_weight,
                        balance=args.h3_loss_balance,
                        mask_normalization=args.h3_loss_mask_normalization,
                        video_weight=video_weight,
                        audio_weight=audio_weight,
                    ).loss
                )

            if repair_student_reuses_primary:
                pass
            elif auxiliary_block_swap:
                with torch.random.fork_rng(devices=repair_devices):
                    # The frozen repair section above already restored the
                    # training swap schedule. Keep the live empty forward and
                    # its immediate backward in that schedule; restoring the
                    # auxiliary inference schedule here would strand the primary
                    # forward in forward-only mode.
                    repair_reference_student = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
                    repair_reference_term = repair_reference_loss(repair_reference_student)
                    repair_null_anchor_term = (
                        repair_null_anchor_loss(repair_reference_student) if repair_null_anchor_weight > 0 else None
                    )
                    staged_term = repair_reference_term
                    if repair_null_anchor_term is not None:
                        staged_term = staged_term + repair_null_anchor_term
                    self._internal_backward(accelerator, staged_term * auxiliary_backward_scale)
                repair_reference_term = repair_reference_term.detach()
                if repair_null_anchor_term is not None:
                    repair_null_anchor_term = repair_null_anchor_term.detach()
                repair_reference_student = None
            else:
                with torch.random.fork_rng(devices=repair_devices):
                    repair_reference_student = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")

        if projection_active:
            projection_toggle = self._runtime_network_toggle(accelerator, network, "--h3_projection_scale")
            projection_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
            projection_int8 = getattr(transformer, "int8_attention_context", None)

            def frozen_projection_branch(branch):
                with (
                    torch.random.fork_rng(devices=projection_devices),
                    torch.no_grad(),
                    projection_int8(auxiliary=True) if callable(projection_int8) else nullcontext(),
                    self._overlay_disabled(True),
                    self._runtime_base_enabled(False),
                ):
                    projection_toggle(False)
                    try:
                        return self._predict(accelerator, transformer, batch, inputs, conditioning=branch)
                    finally:
                        projection_toggle(True)

            if auxiliary_block_swap:
                transformer.switch_block_swap_for_inference()
            try:
                projection_references = (frozen_projection_branch("prompt"), frozen_projection_branch("empty"))
            finally:
                if auxiliary_block_swap:
                    transformer.switch_block_swap_for_training()

        if reamplify_active:
            # Evaluate the three frozen branches at the final primary-entry RNG.
            # Live auxiliary forwards (null anchor, DOP, field preservation)
            # are allowed to advance the caller stream; placing this triplet here
            # keeps every frozen branch and the primary prediction on that same
            # resulting conditioning-noise sample.
            student_toggle = self._runtime_network_toggle(accelerator, network, "--h3_reamplify_scale")
            snapshot = self._reamplify_snapshot_network
            fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
            int8_context = getattr(transformer, "int8_attention_context", None)
            reamplify_block_swap = bool(self.blocks_to_swap) and not getattr(self, "_block_swap_h2d_only", False)

            def frozen_reamplify_branch(branch: str, collapsed: bool):
                with (
                    torch.random.fork_rng(devices=fork_devices),
                    torch.no_grad(),
                    int8_context(auxiliary=True) if callable(int8_context) else nullcontext(),
                    self._overlay_enabled(collapsed),
                    self._runtime_base_enabled(collapsed),
                ):
                    student_toggle(False)
                    if snapshot is not None:
                        snapshot.set_enabled(collapsed)
                    try:
                        return self._predict(accelerator, transformer, batch, inputs, conditioning=branch)
                    finally:
                        if snapshot is not None:
                            snapshot.set_enabled(False)
                        student_toggle(True)

            if reamplify_block_swap:
                transformer.switch_block_swap_for_inference()
            try:
                stock_empty = frozen_reamplify_branch("empty", False)
                snapshot_prompt = frozen_reamplify_branch("prompt", True)
                snapshot_empty = frozen_reamplify_branch("empty", True)
            finally:
                if reamplify_block_swap:
                    transformer.switch_block_swap_for_training()
            reamplify_target_prediction = reamplify_target(
                stock_empty, snapshot_prompt, snapshot_empty, self._reamplify_resolved_schedule, base_sigma
            )

        inactive_weight = float(getattr(args, "h3_rollout_inactive_weight", _ROLLOUT_INACTIVE_WEIGHT_DEFAULT))
        inactive_devices = [accelerator.device] if accelerator.device.type == "cuda" else []

        def inactive_gap_loss(prompt_prediction, empty_prediction):
            student_field = H3ModelPrediction(
                None if prompt_prediction.video is None else prompt_prediction.video.float() - empty_prediction.video.float(),
                None,
            )
            teacher_field = H3ModelPrediction(
                None if inactive_teacher.video is None else inactive_teacher.video.float() - inactive_teacher_empty.video.float(),
                None,
            )
            return (
                inactive_weight
                * joint_prediction_loss(
                    student_field,
                    teacher_field,
                    video_mask=effective_video_mask,
                    video_sample_weight=video_sample_weight,
                    balance=args.h3_loss_balance,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=video_weight,
                    audio_weight=0.0,
                ).loss
            )

        fused_primary_prediction = None
        if inactive_fused:
            fused_depth_zero = self._fused_depth_zero_arms(
                accelerator,
                transformer,
                network,
                batch,
                inputs,
                gap=inactive_mode == "teacher_gap",
                anchor=teacher_match_anchor,
            )
            if inactive_mode == "teacher_gap":
                fused_primary_prediction, inactive_student_empty, inactive_teacher, inactive_teacher_empty = fused_depth_zero
            else:
                fused_primary_prediction, inactive_teacher = fused_depth_zero
        elif rollout_inactive:
            if staged_gap:
                # Classic block swap cannot retain two live graphs while frozen
                # forwards move the streamed blocks. Replay the primary entry for
                # each branch, apply the empty derivative immediately, and leave
                # the prompt derivative attached to the ordinary caller backward.
                with torch.random.fork_rng(devices=inactive_devices), torch.no_grad():
                    inactive_prompt_probe = self._predict(accelerator, transformer, batch, inputs, conditioning="prompt")
                inactive_teacher, inactive_teacher_empty = self._inactive_rollout_teachers(
                    accelerator, transformer, network, batch, inputs, gap=True
                )
                with torch.random.fork_rng(devices=inactive_devices):
                    inactive_empty_graph = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")
                    inactive_staged_term = inactive_gap_loss(inactive_prompt_probe, inactive_empty_graph)
                    self._internal_backward(accelerator, inactive_staged_term * auxiliary_backward_scale)
                inactive_student_empty = H3ModelPrediction(
                    None if inactive_empty_graph.video is None else inactive_empty_graph.video.detach(),
                    None if inactive_empty_graph.audio is None else inactive_empty_graph.audio.detach(),
                )
                del inactive_prompt_probe, inactive_empty_graph
            else:
                inactive_teacher, inactive_teacher_empty = self._inactive_rollout_teachers(
                    accelerator,
                    transformer,
                    network,
                    batch,
                    inputs,
                    gap=inactive_mode == "teacher_gap",
                    anchor=teacher_match_anchor,
                )
                if inactive_mode == "teacher_gap":
                    with torch.random.fork_rng(devices=inactive_devices):
                        inactive_student_empty = self._predict(accelerator, transformer, batch, inputs, conditioning="empty")

        staged_rollout = None
        primary_replay_rng = None
        if classic_staged_rollout:
            # Consume the primary stochastic-conditioning slot before rollout work.
            # Rollout work may then advance the caller's
            # stream; the final live primary replays this slot under a fork and so
            # leaves that post-rollout stream untouched.
            primary_cpu_rng = torch.get_rng_state()
            primary_cuda_rng = [torch.cuda.get_rng_state(device) for device in inactive_devices]
            with self._auxiliary_block_swap(transformer, True), torch.no_grad():
                self._predict(accelerator, transformer, batch, inputs, conditioning=conditioning)
            primary_replay_rng = (primary_cpu_rng, primary_cuda_rng)
            staged_rollout = self._classic_staged_rollout_supervision(
                args,
                accelerator,
                transformer,
                network,
                batch,
                video_latents=video_latents,
                audio_latents=audio_latents,
                video_shift=1.0 if is_image else args.h3_shift_video,
                audio_shift=1.0 if is_image else args.h3_shift_audio,
                conditioning=conditioning,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                audio_sample_weight=audio_sample_weight,
                video_weight=video_weight,
                audio_weight=audio_weight,
                auxiliary_backward_scale=auxiliary_backward_scale,
            )

        audio_student_arm = audio_frozen_arm = None
        audio_student_prediction = audio_frozen_prediction = None
        if audio_preservation_active:
            # Built here rather than beside the frozen teachers above: the pair
            # rides the primary fused forward on the training layout, so it needs
            # no auxiliary block-swap bracket of its own. Inactive steps build and
            # allocate nothing.
            audio_student_arm, audio_frozen_arm = self._audio_preservation_arms(
                args, accelerator, transformer, network, batch, video_latents
            )

        use_crepa = self._crepa is not None and has_video and not is_image and observed != "video"
        if self._crepa is not None:
            self._crepa.begin_step(use_crepa, global_step)
        primary_iso_ctx = nullcontext()
        if attn_vid_iso is not None and has_video and not objective.eval_only and fused_primary_prediction is None:
            primary_iso_role = "empty" if conditioning == "empty" else "prompt"
            if not (primary_iso_role == "empty" and attn_vid_iso.has_role("empty")):
                primary_iso_ctx = attn_vid_iso.capture(
                    accelerator.unwrap_model(transformer),
                    accelerator.unwrap_model(network),
                    role=primary_iso_role,
                    include_out=(primary_iso_role == "empty" or attn_vid_iso.config.out_mode == "all"),
                )
        try:
            with torch.no_grad() if objective.eval_only else nullcontext(), primary_iso_ctx:
                if fused_primary_prediction is not None:
                    raw_prediction = fused_primary_prediction
                elif primary_replay_rng is None and audio_student_arm is not None:
                    primary_arm = H3FusedArm(call=self._predict_call(accelerator, batch, inputs, conditioning=conditioning))
                    raw_prediction, audio_student_prediction, audio_frozen_prediction = self._predict_fused(
                        accelerator,
                        transformer,
                        [primary_arm, audio_student_arm, audio_frozen_arm],
                    )
                elif primary_replay_rng is None:
                    raw_prediction = self._predict(
                        accelerator,
                        transformer,
                        batch,
                        inputs,
                        conditioning=conditioning,
                    )
                else:
                    with torch.random.fork_rng(devices=inactive_devices):
                        torch.set_rng_state(primary_replay_rng[0])
                        for device, rng in zip(inactive_devices, primary_replay_rng[1], strict=True):
                            torch.cuda.set_rng_state(rng, device)
                        raw_prediction = self._predict(
                            accelerator,
                            transformer,
                            batch,
                            inputs,
                            conditioning=conditioning,
                        )
        except Exception:
            if self._crepa is not None:
                self._crepa.clear_step()
            if attn_vid_iso is not None:
                attn_vid_iso.clear_step()
            raise
        prediction = raw_prediction
        if audio_student_arm is not None and audio_student_prediction is None:
            # A step whose primary prediction was already produced by the rollout
            # machinery cannot retroactively join that fused pass; the audio pair
            # is an independent sequence, so a separate fused call is exact.
            audio_student_prediction, audio_frozen_prediction = self._predict_fused(
                accelerator, transformer, [audio_student_arm, audio_frozen_arm]
            )
        inactive_rollout_term = None
        if rollout_inactive:
            if inactive_mode == "teacher_velocity":
                inactive_rollout_term = (
                    inactive_weight
                    * joint_prediction_loss(
                        H3ModelPrediction(raw_prediction.video, None),
                        H3ModelPrediction(inactive_teacher.video, None),
                        video_mask=effective_video_mask,
                        video_sample_weight=video_sample_weight,
                        balance=args.h3_loss_balance,
                        mask_normalization=args.h3_loss_mask_normalization,
                        video_weight=video_weight,
                        audio_weight=0.0,
                    ).loss
                )
            elif inactive_mode == "teacher_gap":
                inactive_rollout_term = inactive_gap_loss(raw_prediction, inactive_student_empty)
        if repair_student_reuses_primary:
            # Caption dropout already made the primary graph the trainable empty
            # branch. Reuse it for the caption-reference auxiliary so the dropped
            # step neither evaluates nor backpropagates a duplicate empty graph.
            repair_reference_student = raw_prediction
        loss_inputs = inputs
        if use_guidance:
            prediction, loss_inputs = self._guidance_loss_inputs(
                args, prediction, empty_prediction, inputs, configured_scale=guidance_scale
            )

        field_preservation_term = None
        if field_preservation_active:
            preserved = guidance_field_preservation_loss(
                raw_prediction,
                field_adapted_empty,
                field_base_prompt,
                field_base_empty,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
            field_preservation_term = float(args.h3_field_preservation_weight) * preserved.loss

        cfg_consistency_term = None
        cfg_consistency_res = None
        if cfg_consistency_active:
            cfg_consistency_res = cfg_consistency_loss(
                raw_prediction,
                detached_prediction(cfg_adapted_empty) if cfg_consistency_detach_empty else cfg_adapted_empty,
                cfg_base_prompt,
                base_sigma,
                video_scales=self._cfg_consistency_video_scales,
                audio_scales=self._cfg_consistency_audio_scales,
                normalize=cfg_consistency_normalize,
                empty_fm_weight=cfg_consistency_empty_fm_weight,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
            cfg_consistency_term = (cfg_consistency_weight / cfg_consistency_prob) * cfg_consistency_res.loss

        projection_target = None
        if projection_references is not None:
            projection_target = projection_guidance_target(
                H3ModelPrediction(inputs.video_target, inputs.audio_target),
                projection_references[0],
                projection_references[1],
                float(projection_scale),
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
            )

        def _velocity_loss(step_prediction, step_inputs):
            return joint_velocity_loss(
                step_prediction,
                step_inputs,
                # The observed context is given, not predicted, so it carries no
                # training signal and would otherwise dominate a short continuation.
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                # Weighting keys on the shifted sigma the model actually saw for the
                # modality being generated, not the shared unshifted coordinate. An
                # observed modality sits at a pinned constant and would carry no
                # schedule information.
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_stats=mask_stats,
                mask_normalization=args.h3_loss_mask_normalization,
                # The observed modality is conditioning, not a target.
                video_weight=video_weight,
                audio_weight=audio_weight,
            )

        repair_report_result = None
        repair_rescaled = False
        if repair_preservation_reference is not None:
            result = joint_prediction_loss(
                raw_prediction,
                repair_preservation_reference,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
        elif reamplify_target_prediction is not None:
            result = joint_prediction_loss(
                raw_prediction,
                reamplify_target_prediction,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
        elif projection_target is not None:
            result = joint_prediction_loss(
                raw_prediction,
                projection_target,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
        elif repair_active:

            def _repair_result(references):
                if references is None:
                    raise RuntimeError("the repair objective is missing its frozen reference")
                targets = {}
                repair_weights = {}
                for modality, present, normal_weight in (
                    ("video", has_video, video_sample_weight),
                    ("audio", has_audio, audio_sample_weight),
                ):
                    teacher = getattr(references[0], modality)
                    reference = getattr(references[1], modality)
                    sigma = getattr(inputs, modality + "_sigma")
                    if present:
                        multiplier = getattr(args, "h3_repair_target_multiplier", None)
                        targets[modality] = guidance_recovered_target(
                            teacher,
                            reference,
                            scale_at(self._repair_schedule, sigma),
                            None if multiplier is None else interpolate_schedule(multiplier, sigma),
                        )
                        schedule = getattr(args, "h3_repair_sigma_weight", None)
                        repair_weights[modality] = normal_weight if schedule is None else interpolate_schedule(schedule, sigma)
                        if repair_weights[modality] is not None:
                            # Preserve FP32 subtraction for weighted repair residuals.
                            targets[modality] = targets[modality].float()
                    else:
                        targets[modality] = None
                        repair_weights[modality] = None
                return joint_prediction_loss(
                    raw_prediction,
                    H3ModelPrediction(**targets),
                    video_mask=effective_video_mask,
                    audio_mask=effective_audio_mask,
                    video_sample_weight=repair_weights["video"],
                    audio_sample_weight=repair_weights["audio"],
                    balance=args.h3_loss_balance,
                    mask_stats=mask_stats,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=video_weight,
                    audio_weight=audio_weight,
                )

            if args.h3_repair_reference == "caption" and args.h3_repair_caption_probability < 1:
                empty_result = _repair_result(repair_empty_frozen)
                if repair_caption_active:
                    caption_result = _repair_result(repair_frozen)
                    result = unbiased_caption_repair_loss(empty_result, caption_result, float(args.h3_repair_caption_probability))
                    repair_report_result = caption_result
                    repair_rescaled = True
                else:
                    result = empty_result
                    repair_report_result = empty_result
            else:
                result = _repair_result(repair_frozen)
                repair_report_result = result
        else:
            result = _velocity_loss(prediction, loss_inputs)
        # A modality with weight 0 (the observed side of a v2a/a2v step) reports a
        # flat 0.0 rather than disappearing: the key stays in every step's metric
        # set so existing dashboards and the per-item averaging below keep a
        # constant schema.
        metrics = _H3StepMetrics(result)
        metrics["loss/video"] = result.video_loss.detach()
        metrics["loss/audio"] = result.audio_loss.detach()
        metrics["h3/sigma_video"] = inputs.video_sigma.mean().detach()
        metrics["h3/sigma_audio"] = inputs.audio_sigma.mean().detach()
        if repair_active:
            metrics["loss/repair_video"] = repair_report_result.video_loss.detach()
            metrics["loss/repair_audio"] = repair_report_result.audio_loss.detach()
        if args.h3_repair_reference == "caption":
            metrics["h3/repair_caption_active"] = float(repair_caption_active)
        if args.h3_repair_preservation_probability > 0:
            metrics["h3/repair_preservation_active"] = float(repair_preservation_active)
            metrics["loss/repair_preservation"] = result.loss.detach() if repair_preservation_active else 0.0
        if projection_target is not None:
            metrics["loss/projection"] = result.loss.detach()
        if self._reamplify_schedule is not None and global_step >= int(args.h3_reamplify_after):
            metrics["h3/reamplify_active"] = float(reamplify_target_prediction is not None)
            metrics["loss/reamplify"] = result.loss.detach() if reamplify_target_prediction is not None else 0.0
        if projection_scale is not None and args.h3_caption_dropout_rate > 0:
            metrics["h3/projection_active"] = float(projection_target is not None)
        # Only slot batches report these keys, so every other run's metric set
        # is unchanged.
        metrics.update(
            _target_slot_metrics(
                prediction.video,
                loss_inputs.video_target,
                effective_video_mask,
                target_slots,
                args.h3_loss_mask_normalization,
            )
        )
        if getattr(args, "h3_train_sigma_bins", False) and has_video:
            # Only the bin this step fell in is reported; the batch average keeps
            # a key wherever at least one item carried it.
            sigma_bin = bisect.bisect_right([0.5, 0.8, 0.9], float(inputs.video_sigma.mean()))
            metrics[f"loss/video/bin{sigma_bin}"] = result.video_loss.detach()
        if args.h3_dop_loss_weight > 0:
            metrics["h3/dop_active"] = float(dop_active)
            metrics["loss/dop"] = 0.0 if dop_term is None else dop_term.detach()
        if args.h3_caption_dropout_rate > 0:
            # Only reported when the feature is on, so an existing run's metric
            # set is unchanged.
            metrics["h3/caption_dropped"] = float(conditioning == "empty")
        if getattr(args, "h3_log_step_telemetry", False):
            metrics.update(self._step_telemetry_metrics(batch, inputs, conditioning=conditioning))
        if args.h3_qwen_control_dropout_rate > 0:
            # Only reported when the feature is on, so an existing run's metric
            # set is unchanged.
            metrics["h3/qwen_control_dropout_active"] = float(self._step_qwen_control_dropout)
        if self._step_recipe is not None:
            # Only reported once a probability below 1 turns mixing on, so a
            # single-recipe run's metric set is unchanged. Recipe mixing trains a
            # different objective on the selected steps rather than a sparse
            # estimate of one objective, so no loss is rescaled by its probability.
            mask_configured, extension_configured = self._configured_recipes()
            if mask_configured:
                metrics["h3/recipe_mask_active"] = float(self._step_recipe == "mask")
            if extension_configured:
                metrics["h3/recipe_extension_active"] = float(self._step_recipe == "extension")
        loss = result.loss / soar_normalizer if soar_weight > 0 else result.loss
        cfg_fm_weight = float(getattr(args, "h3_cfg_consistency_fm_weight", 1.0)) if cfg_consistency_term is not None else 1.0
        if cfg_fm_weight != 1.0:
            loss = loss * cfg_fm_weight
        # Dense-equivalent objective, free of inverse-probability scaling and of
        # auxiliary terms. Reported as the averaged loss whenever the optimized
        # loss differs from it.
        dense_loss = result.loss
        if soar_weight > 0:
            loss = loss + (soar_weight / soar_normalizer) * soar_auxiliary_loss
            metrics["loss/soar_auxiliary"] = soar_auxiliary_loss / soar_points
            metrics["h3/soar_normalizer"] = soar_normalizer
        if matching_teacher_prediction is not None:
            magnitude = args.h3_teacher_loss_mag_weight if teacher_conditioned else 1.0
            loss, video_teacher_loss, audio_teacher_loss = _teacher_joint_loss(
                raw_prediction,
                matching_teacher_prediction,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
                mag_weight=magnitude,
                dc_weight=args.h3_teacher_loss_dc_weight if teacher_conditioned else 1.0,
            )
            if not teacher_conditioned:
                loss = loss * args.h3_teacher_preservation_weight * _teacher_anchor_compensation(args)
            metrics["loss/video"] = video_teacher_loss.detach()
            metrics["loss/audio"] = audio_teacher_loss.detach()
            metrics["loss/teaching" if teacher_conditioned else "loss/anchor"] = loss.detach()
            metrics["h3/teacher_conditioned"] = float(teacher_conditioned)
            dense_loss = loss
        two_teacher_trigger_loss = None
        if two_teacher_active:
            # The triggered arm reuses the primary forward: the student's own
            # prediction at this state, matched to the concept teacher's. The data
            # objective survives only at --h3_two_teacher_data_weight, which is 0
            # for pure distillation.
            two_teacher_trigger_loss = joint_prediction_loss(
                raw_prediction,
                teacher_concept_prediction,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            ).loss
            loss = float(args.h3_two_teacher_data_weight) * loss + float(args.h3_two_teacher_loss_weight) * two_teacher_trigger_loss
        if float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0) > 0:
            metrics["h3/two_teacher_active"] = float(two_teacher_active)
            metrics["loss/two_teacher_trigger"] = 0.0 if two_teacher_trigger_loss is None else two_teacher_trigger_loss.detach()
            metrics["loss/two_teacher_bare"] = 0.0 if two_teacher_bare_loss is None else two_teacher_bare_loss.detach()
        rollout_replaced = False
        rollout_main_objective = None
        rollout_field_floor = None
        rollout_null_anchor = None
        if rollout_active and staged_rollout is None:
            # On-policy supervision REPLACES the video half of the data objective
            # and leaves the audio half alone. The two halves are reduced in one
            # joint call per sub-step rather than separately, so the mask, the
            # per-modality weights and the token/modality balance are the ones
            # every other H3 loss uses. Averaging that joint loss over the window
            # is exactly "the audio data loss plus the averaged rollout video
            # loss": the audio term is identical across sub-steps and both
            # balances are linear in the video numerator at a fixed denominator.
            rollout_pairs, rollout_stop_sigma, rollout_video_sigmas, rollout_bases, rollout_student_empties = (
                self._rollout_supervision(
                    args,
                    accelerator,
                    transformer,
                    network,
                    batch,
                    video_latents=video_latents,
                    audio_latents=audio_latents,
                    video_shift=1.0 if is_image else args.h3_shift_video,
                    audio_shift=1.0 if is_image else args.h3_shift_audio,
                    conditioning=conditioning,
                    auxiliary_block_swap=bool(self.blocks_to_swap) and not getattr(self, "_block_swap_h2d_only", False),
                )
            )
            # The audio half is the data-forward objective this step would have run
            # anyway -- including its guidance modification when the hybrid is on.
            # ``prediction``/``loss_inputs`` are exactly what ``_guidance_loss_inputs``
            # produced, so the normalized form (which rewrites the prediction) and
            # the contrastive form (which rewrites the target) both land here
            # unchanged, and with guidance off they are ``raw_prediction``/``inputs``
            # and the term is bit-for-bit the plain one. No extra forward is paid:
            # the empty branch the guidance needs was already evaluated at the data
            # state above.
            rollout_audio_prediction = prediction.audio
            rollout_audio_target = loss_inputs.audio_target
            magnitude_weight = float(getattr(args, "h3_rollout_teacher_magnitude_weight", 1.0))
            state_terms = []
            for index, ((student, teacher), sigma) in enumerate(zip(rollout_pairs, rollout_video_sigmas, strict=True)):
                base_pair = None if rollout_bases is None else rollout_bases[index]
                student_empty = None if rollout_student_empties is None else rollout_student_empties[index]
                state_terms.append(
                    self._rollout_state_loss_terms(
                        args,
                        student,
                        teacher,
                        base_pair,
                        student_empty,
                        sigma,
                        rollout_audio_prediction,
                        rollout_audio_target,
                        effective_video_mask,
                        effective_audio_mask,
                        self._sample_weight(args, sigma) if has_video else None,
                        audio_sample_weight,
                        video_weight,
                        audio_weight,
                    )
                )
            rollout_terms = [terms["teacher_result"] for terms in state_terms]
            window = float(len(rollout_terms))
            loss = sum(term.loss for term in rollout_terms) / window
            magnitude_terms = [terms["magnitude_term"] for terms in state_terms if terms["magnitude_term"] is not None]
            if magnitude_terms:
                rollout_teacher_magnitude = sum(magnitude_terms) / window
                loss = loss + rollout_teacher_magnitude
                metrics["loss/rollout_teacher_magnitude"] = rollout_teacher_magnitude.detach()
                length_sum = sum(terms["length_sum"] for terms in state_terms)
                length_count = sum(terms["length_count"] for terms in state_terms).clamp_min(1.0)
                metrics["h3/rollout_teacher_length_ratio"] = length_sum / length_count
            rescaled_rollout_loss = loss
            rollout_main_objective = loss
            rollout_replaced = True
            metrics["loss/rollout_video"] = sum(term.video_loss.detach() for term in rollout_terms) / window
            metrics["h3/rollout_stop_sigma"] = rollout_stop_sigma

            anchor_terms = [terms["null_anchor_term"] for terms in state_terms if terms["null_anchor_term"] is not None]
            if anchor_terms:
                rollout_null_anchor = sum(anchor_terms) / window
                loss = loss + rollout_null_anchor
                metrics["loss/rollout_null_anchor"] = rollout_null_anchor.detach()

            diagnostics = [terms["diagnostics"] for terms in state_terms if terms["diagnostics"] is not None]
            if diagnostics:
                teacher_cos = [value["cos"] for value in diagnostics]
                teacher_ratio = [value["ratio"] for value in diagnostics if value["ratio"] is not None]
                metrics["h3/rollout_teacher_cos_base"] = sum(teacher_cos) / len(teacher_cos)
                if teacher_ratio:
                    metrics["h3/rollout_teacher_vs_base"] = sum(teacher_ratio) / len(teacher_ratio)

            floor_terms = [terms for terms in state_terms if terms["floor_ratio"] is not None]
            if floor_terms and float(getattr(args, "h3_rollout_field_floor", 0.0) or 0.0) > 0:
                ratios = torch.stack([terms["floor_ratio"] for terms in floor_terms])
                valid = torch.stack([terms["floor_valid"] for terms in floor_terms]).to(ratios.dtype)
                sigma_max = float(getattr(args, "h3_rollout_field_floor_sigma_max", 1.0))
                sigma_min = float(getattr(args, "h3_rollout_field_floor_sigma_min", 0.0) or 0.0)
                if sigma_max < 1.0 or sigma_min > 0.0:
                    in_band = torch.stack(
                        [
                            ((terms["sigma"].reshape(-1)[:1] <= sigma_max) & (terms["sigma"].reshape(-1)[:1] >= sigma_min))
                            .to(ratios.dtype)
                            .to(ratios.device)
                            for terms in floor_terms
                        ]
                    ).expand_as(valid)
                    valid = valid * in_band
                scored = valid.sum().clamp_min(1.0)
                band = torch.relu(1.0 - ratios).pow(2)
                field_cap = float(getattr(args, "h3_rollout_field_cap", 0.0) or 0.0)
                if field_cap > 0:
                    band = band + torch.relu(ratios - field_cap).pow(2)
                rollout_field_floor = float(args.h3_rollout_field_floor) * (band * valid).sum() / scored
                loss = loss + rollout_field_floor
                metrics["loss/rollout_field_floor"] = rollout_field_floor.detach()
                metrics["h3/rollout_field_ratio"] = (ratios.detach() * valid).sum() / scored
        if staged_rollout is not None:
            # The video derivatives were applied state by state above. Keep only
            # the ordinary audio derivative on the final primary graph, while a
            # zero video residual preserves the original joint denominators.
            audio_only = sum(
                joint_prediction_loss(
                    H3ModelPrediction(video=raw_prediction.video, audio=prediction.audio),
                    H3ModelPrediction(video=raw_prediction.video.detach(), audio=loss_inputs.audio_target),
                    video_mask=effective_video_mask,
                    audio_mask=effective_audio_mask,
                    video_sample_weight=self._sample_weight(args, sigma) if has_video else None,
                    audio_sample_weight=audio_sample_weight,
                    balance=args.h3_loss_balance,
                    mask_normalization=args.h3_loss_mask_normalization,
                    video_weight=video_weight,
                    audio_weight=audio_weight,
                ).loss
                for sigma in staged_rollout["video_sigmas"]
            ) / float(len(staged_rollout["video_sigmas"]))
            staged_video = staged_rollout["video"]
            rollout_field_floor = staged_rollout["floor"]
            rollout_null_anchor = staged_rollout["anchor"]
            rollout_teacher_magnitude = staged_rollout["magnitude"]
            rescaled_rollout_loss = audio_only + staged_video
            if rollout_teacher_magnitude is not None:
                rescaled_rollout_loss = rescaled_rollout_loss + rollout_teacher_magnitude
            rollout_main_objective = rescaled_rollout_loss
            loss = rescaled_rollout_loss
            for auxiliary in (rollout_field_floor, rollout_null_anchor):
                if auxiliary is not None:
                    loss = loss + auxiliary
            rollout_replaced = True
            metrics["loss/rollout_video"] = staged_rollout["video_metric"]
            metrics["h3/rollout_stop_sigma"] = staged_rollout["stop_sigma"]
            if rollout_teacher_magnitude is not None:
                metrics["loss/rollout_teacher_magnitude"] = rollout_teacher_magnitude
                metrics["h3/rollout_teacher_length_ratio"] = staged_rollout["length_ratio"]
            if rollout_null_anchor is not None:
                metrics["loss/rollout_null_anchor"] = rollout_null_anchor
            if rollout_field_floor is not None:
                metrics["loss/rollout_field_floor"] = rollout_field_floor
                metrics["h3/rollout_field_ratio"] = staged_rollout["floor_ratio"]
            if staged_rollout["teacher_cos_base"] is not None:
                metrics["h3/rollout_teacher_cos_base"] = staged_rollout["teacher_cos_base"]
            if staged_rollout["teacher_vs_base"] is not None:
                metrics["h3/rollout_teacher_vs_base"] = staged_rollout["teacher_vs_base"]
        if getattr(args, "h3_rollout_supervision", False):
            # Only reported when the feature is on, so an existing run's metric
            # set is unchanged.
            metrics["h3/rollout_active"] = float(rollout_active)
            metrics.setdefault("loss/rollout_video", 0.0)
            if float(getattr(args, "h3_rollout_field_floor", 0.0) or 0.0) > 0:
                metrics.setdefault("loss/rollout_field_floor", 0.0)
                metrics.setdefault("h3/rollout_field_ratio", 0.0)
            if float(getattr(args, "h3_rollout_teacher_magnitude_weight", 1.0)) < 1.0:
                metrics.setdefault("loss/rollout_teacher_magnitude", 0.0)
                metrics.setdefault("h3/rollout_teacher_length_ratio", 0.0)
            if float(getattr(args, "h3_rollout_null_anchor_weight", 0.0) or 0.0) > 0:
                metrics.setdefault("loss/rollout_null_anchor", 0.0)
        guidance_rescaled = False
        # A rollout-active step has already swapped its objective wholesale, and
        # nothing about a swapped objective is divided by a probability (the same
        # contract recipe mixing follows). Rescaling here would also rebuild the
        # loss from ``plain_result`` and silently discard the rollout terms.
        if use_guidance and args.h3_guidance_distillation_probability < 1.0 and not rollout_active:
            # The guidance objective replaces the ordinary one rather than adding
            # to it, so the unbiased sparse form keeps the ordinary loss every
            # step and scales only the guidance correction. Both terms reuse the
            # single trainable forward; no extra transformer pass is involved.
            plain_result = _velocity_loss(raw_prediction, inputs)
            loss = plain_result.loss + (result.loss - plain_result.loss) / args.h3_guidance_distillation_probability
            if cfg_fm_weight != 1.0:
                loss = loss * cfg_fm_weight
            rescaled_velocity_loss = loss
            guidance_rescaled = True
        if args.h3_guidance_distillation_probability < 1.0:
            metrics["h3/guidance_distillation_active"] = float(use_guidance)
        if rollout_inactive_teacher_match:
            teacher_match = joint_teacher_match_loss(
                H3ModelPrediction(raw_prediction.video, prediction.audio),
                H3ModelPrediction(inactive_teacher.video, loss_inputs.audio_target),
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
                mag_weight=args.h3_rollout_teacher_match_mag_weight if teacher_match_conditioned else 1.0,
                dc_weight=args.h3_rollout_teacher_match_dc_weight if teacher_match_conditioned else 1.0,
            )
            multiplier = inactive_weight
            if not teacher_match_conditioned:
                multiplier *= args.h3_rollout_teacher_match_preservation_weight * preservation_density_compensation(
                    float(args.h3_rollout_teacher_match_sigma_max),
                    args.h3_timestep_focus_min,
                    args.h3_timestep_focus_max,
                    args.h3_timestep_focus_probability,
                )
            loss = multiplier * teacher_match.loss
            rescaled_rollout_loss = loss
            rollout_replaced = True
            rollout_main_objective = loss
            metrics["loss/rollout_inactive_video"] = teacher_match.video_loss.detach()
            metrics["h3/teacher_match_conditioned"] = float(teacher_match_conditioned)
            metrics["teacher/base_sigma"] = base_sigma.float().mean().detach()
            for name, value in teacher_match_diagnostics(
                raw_prediction.video, inactive_teacher.video, mask=effective_video_mask
            ).items():
                metrics[f"teacher/video_{name}"] = value
        # The objective before any auxiliary term is added: what --h3_term_grad_every
        # reports against the anchors and the floor. On a rollout step the floor and
        # the rollout anchor were already folded into ``loss``, so the objective is
        # the one captured when the rollout loss was formed.
        main_objective = rollout_main_objective if rollout_replaced else loss
        if objective.teacher_only:
            loss = loss * 0
        if inactive_rollout_term is not None:
            loss = loss + inactive_rollout_term
            metrics["loss/rollout_inactive_video"] = inactive_rollout_term.detach()
        if inactive_mode != "off":
            metrics["h3/rollout_inactive_active"] = float(rollout_inactive)
            metrics.setdefault("loss/rollout_inactive_video", 0.0)
            if inactive_mode == "teacher_match":
                metrics.setdefault("h3/teacher_match_conditioned", 0.0)
        base_preservation_term = None
        if reference_prediction is not None:
            preservation = joint_prediction_loss(
                raw_prediction,
                reference_prediction,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_stats=mask_stats,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
            base_preservation_term = (
                args.h3_base_preservation_loss_weight / args.h3_base_preservation_probability
            ) * preservation.loss
            loss = loss + base_preservation_term
            metrics["loss/base_preservation"] = base_preservation_term.detach()
        if args.h3_base_preservation_loss_weight > 0:
            metrics["h3/base_preservation_active"] = float(preservation_active)
            metrics.setdefault("loss/base_preservation", 0.0)
        audio_preservation_term = None
        if audio_student_prediction is not None and audio_frozen_prediction is not None:
            audio_preservation_mse = torch.nn.functional.mse_loss(
                audio_student_prediction.audio.float(),
                audio_frozen_prediction.audio.detach().float(),
            )
            scaled_audio_preservation = audio_preservation_mse * (1.0 / float(args.h3_audio_preservation_probability))
            audio_preservation_term = scaled_audio_preservation * audio_preservation_weight
            loss = loss + audio_preservation_term
            metrics["loss/audio_preservation"] = scaled_audio_preservation.detach()
            metrics["h3/audio_preservation_active"] = loss.detach().new_tensor(1.0)
        if audio_preservation_weight > 0:
            # Reported every configured step, so a run whose sparse draw never
            # fired is a visible flat zero rather than a missing tag.
            metrics.setdefault("loss/audio_preservation", loss.detach().new_tensor(0.0))
            metrics.setdefault("h3/audio_preservation_active", loss.detach().new_tensor(0.0))
        if field_preservation_term is not None:
            loss = loss + field_preservation_term
            metrics["loss/field_preservation"] = field_preservation_term.detach()
        if float(getattr(args, "h3_field_preservation_weight", 0.0) or 0.0) > 0:
            metrics.setdefault("loss/field_preservation", 0.0)
        if cfg_consistency_term is not None:
            loss = loss + cfg_consistency_term
            metrics["loss/cfg_consistency"] = cfg_consistency_res.loss.detach()
            metrics["loss/cfg_consistency_weighted"] = cfg_consistency_term.detach()
            if cfg_consistency_res.video_loss is not None:
                metrics["loss/cfg_consistency_video"] = cfg_consistency_res.video_loss.detach()
            if cfg_consistency_res.audio_loss is not None:
                metrics["loss/cfg_consistency_audio"] = cfg_consistency_res.audio_loss.detach()
            metrics["h3/cfg_consistency_active"] = 1.0
        if cfg_consistency_weight > 0:
            metrics.setdefault("loss/cfg_consistency", 0.0)
            metrics.setdefault("loss/cfg_consistency_weighted", 0.0)
            metrics.setdefault("h3/cfg_consistency_active", 0.0)
        if repair_reference_student is not None and repair_caption_active and repair_reference_weight > 0:
            repair_reference_term = repair_reference_loss(repair_reference_student)
        if repair_reference_student is not None and repair_null_anchor_weight > 0:
            repair_null_anchor_term = repair_null_anchor_loss(repair_reference_student)
        if repair_reference_term is not None:
            # A classic block-swap step already applied this derivative while the
            # live empty graph was resident. Keep the scalar in the reported total.
            loss = loss + repair_reference_term
            metrics["loss/repair_reference"] = repair_reference_term.detach()
        elif args.h3_repair_reference == "caption" and repair_reference_weight > 0:
            metrics["loss/repair_reference"] = 0.0
        if repair_null_anchor_term is not None:
            loss = loss + repair_null_anchor_term
            metrics["loss/repair_null_anchor"] = repair_null_anchor_term.detach()
        elif repair_null_anchor_weight > 0:
            metrics["loss/repair_null_anchor"] = 0.0
        if attn_vid_iso is not None:
            iso_result = attn_vid_iso.compute_loss(loss.device)
            if iso_result is not None:
                attn_vid_iso_term = float(attn_vid_iso.config.weight) * iso_result.loss
                loss = loss + attn_vid_iso_term
                metrics["loss/attn_vid_iso"] = iso_result.loss.detach()
                metrics["loss/attn_vid_iso_weighted"] = attn_vid_iso_term.detach()
                metrics["h3/attn_vid_iso_qkv_rel_rms"] = iso_result.qkv_rel_rms
                metrics["h3/attn_vid_iso_out_rel_rms"] = iso_result.out_rel_rms
                metrics["h3/attn_vid_iso_empty_text_rel_rms"] = iso_result.empty_text_rel_rms
                if (
                    getattr(args, "h3_log_step_telemetry", False)
                    and accelerator.is_main_process
                    and global_step != self._last_iso_log_step
                    and (global_step <= 5 or global_step % 10 == 0)
                ):
                    self._last_iso_log_step = global_step
                    logger.info(
                        "H3 attn_vid_iso: step=%d mode=%s loss=%.6f weighted=%.6f qkv_rms=%.5f etxt_rms=%.5f out_rms=%.5f n=(%d,%d,%d) cfg=%.5f",
                        global_step,
                        attn_vid_iso.config.loss_mode,
                        float(iso_result.loss.detach().item()),
                        float(attn_vid_iso_term.detach().item()),
                        float(iso_result.qkv_rel_rms.item()),
                        float(iso_result.empty_text_rel_rms.item()),
                        float(iso_result.out_rel_rms.item()),
                        iso_result.num_qkv,
                        iso_result.num_empty_text,
                        iso_result.num_out,
                        float(cfg_consistency_term.detach().item()) if cfg_consistency_term is not None else 0.0,
                    )
            else:
                metrics["loss/attn_vid_iso"] = 0.0
                metrics["loss/attn_vid_iso_weighted"] = 0.0
                metrics["h3/attn_vid_iso_qkv_rel_rms"] = 0.0
                metrics["h3/attn_vid_iso_out_rel_rms"] = 0.0
                metrics["h3/attn_vid_iso_empty_text_rel_rms"] = 0.0
        sparse_teacher_term = None
        if sparse_teacher_prediction is not None:
            sparse_teacher = joint_prediction_loss(
                raw_prediction,
                sparse_teacher_prediction,
                video_mask=effective_video_mask,
                audio_mask=effective_audio_mask,
                video_sample_weight=video_sample_weight,
                audio_sample_weight=audio_sample_weight,
                balance=args.h3_loss_balance,
                mask_normalization=args.h3_loss_mask_normalization,
                video_weight=video_weight,
                audio_weight=audio_weight,
            )
            sparse_teacher_term = sparse_teacher_weight * sparse_teacher.loss
            loss = loss + sparse_teacher_term
            metrics["loss/sparse_teacher"] = sparse_teacher.loss.detach()
            metrics["h3/sparse_teacher_budget"] = float(sparse_config.topk_blocks)
            teacher_dot = teacher_error = teacher_norm = student_norm = 0.0
            for student_value, teacher_value in (
                (raw_prediction.video, sparse_teacher_prediction.video),
                (raw_prediction.audio, sparse_teacher_prediction.audio),
            ):
                if student_value is None:
                    continue
                student_value = student_value.float()
                teacher_value = teacher_value.float()
                teacher_error += (student_value - teacher_value).square().sum()
                teacher_norm += teacher_value.square().sum()
                student_norm += student_value.square().sum()
                teacher_dot += (student_value * teacher_value).sum()
            metrics["h3/sparse_teacher_rel_l2"] = (teacher_error / teacher_norm.clamp_min(1e-12)).sqrt().detach()
            metrics["h3/sparse_teacher_cosine"] = (
                teacher_dot / (student_norm.clamp_min(1e-12) * teacher_norm.clamp_min(1e-12)).sqrt()
            ).detach()
            reference_count = _h3_reference_count(batch)
            metrics["h3/sparse_teacher_references"] = float(reference_count)
            logger.info(
                "H3 sparse teacher: budget=%d references=%d rel-L2=%.6f cosine=%.6f",
                sparse_config.topk_blocks,
                reference_count,
                metrics["h3/sparse_teacher_rel_l2"],
                metrics["h3/sparse_teacher_cosine"],
            )
        if null_anchor_staged:
            # The derivative was applied above, but retain the scalar in the
            # reported total before the average-loss normalization removes it.
            loss = loss + null_anchor
            metrics["loss/guidance_null_anchor"] = null_anchor.detach()
            if getattr(args, "h3_guidance_null_anchor_weight_end", None) is not None:
                metrics["h3/null_anchor_weight"] = _null_anchor_weight_at(args, global_step)
        elif null_anchor_student is not None and null_anchor_reference is not None:
            # A sparse anchor is an estimator of the dense one: the active term is
            # divided by its probability so the expected gradient is unchanged.
            scheduled_anchor_weight = _null_anchor_weight_at(args, global_step)
            null_anchor = null_anchor_loss()
            loss = loss + null_anchor
            metrics["loss/guidance_null_anchor"] = null_anchor.detach()
            if getattr(args, "h3_guidance_null_anchor_weight_end", None) is not None:
                metrics["h3/null_anchor_weight"] = scheduled_anchor_weight
        elif float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0) > 0:
            # Present every step once the flag is on, so a run whose anchor never fired
            # is visible as a flat zero rather than as a missing tag nobody looks for.
            metrics["loss/guidance_null_anchor"] = 0.0
        if float(getattr(args, "h3_guidance_null_anchor_weight", 0.0) or 0.0) > 0 and (
            null_anchor_probability < 1.0 or float(getattr(args, "h3_guidance_null_anchor_sigma_min", 0.0) or 0.0) > 0
        ):
            metrics["h3/null_anchor_active"] = float(null_anchor_active)
        if use_crepa and self._crepa.active:
            crepa_loss, crepa_metrics = self._crepa.loss(
                batch.get("h3_dino_features"), update_similarity_threshold=crepa_update_similarity_threshold
            )
            loss = loss + crepa_loss
            metrics.update(crepa_metrics)
        elif use_crepa:
            metrics.update(self._crepa.status_metrics())
        if (
            base_preservation_term is not None
            or cfg_consistency_term is not None
            or audio_preservation_term is not None
            or field_preservation_term is not None
            or guidance_rescaled
            or dop_term is not None
            or rollout_replaced
            or null_anchor is not None
            or two_teacher_trigger_loss is not None
            or soar_weight > 0
            or sparse_teacher_term is not None
            or repair_reference_term is not None
            or repair_null_anchor_term is not None
            or repair_rescaled
            or inactive_rollout_term is not None
        ):
            average_loss = loss
            if cfg_consistency_term is not None:
                average_loss = average_loss - cfg_consistency_term
            if base_preservation_term is not None:
                average_loss = average_loss - base_preservation_term
            if audio_preservation_term is not None:
                # An auxiliary penalty like the base-preservation term: the
                # reported average stays the data loss a run without the flag
                # would have logged, so two runs stay comparable.
                average_loss = average_loss - audio_preservation_term
            if field_preservation_term is not None:
                average_loss = average_loss - field_preservation_term
            if repair_reference_term is not None:
                average_loss = average_loss - repair_reference_term
            if repair_null_anchor_term is not None:
                average_loss = average_loss - repair_null_anchor_term
            if inactive_rollout_term is not None:
                average_loss = average_loss - inactive_rollout_term
            if repair_rescaled:
                # The optimized active-step term is an inverse-probability
                # estimator. Report the evaluated dense caption objective while
                # leaving the estimator attached to backward.
                average_loss = average_loss - result.loss + repair_report_result.loss
            if null_anchor is not None:
                # An auxiliary term like preservation, and removed for the same
                # reason: the reported average is the ordinary data loss a run
                # without the flag would have logged, so two runs stay comparable.
                average_loss = average_loss - null_anchor
            if sparse_teacher_term is not None and not objective.teacher_only:
                average_loss = average_loss - sparse_teacher_term
            if guidance_rescaled:
                # Report the dense guidance objective so the running average stays
                # comparable across a sparse and a dense run.
                average_loss = average_loss - rescaled_velocity_loss + dense_loss
            if rollout_field_floor is not None:
                # An auxiliary term like the anchor: the reported average stays the
                # ordinary data loss a run without the flag would have logged.
                average_loss = average_loss - rollout_field_floor
            if rollout_null_anchor is not None:
                average_loss = average_loss - rollout_null_anchor
            if two_teacher_trigger_loss is not None:
                # Distillation SWAPS the objective on the steps it is active on, so
                # the reported average goes back to the ordinary data loss the same
                # run would have logged without the flag; otherwise active and
                # inactive steps would be averaged in different units.
                average_loss = (
                    average_loss
                    - float(args.h3_two_teacher_data_weight) * dense_loss
                    - float(args.h3_two_teacher_loss_weight) * two_teacher_trigger_loss
                    + dense_loss
                )
            if rollout_replaced:
                # The rollout SWAPS the objective on a drawn subset of steps
                # rather than estimating one objective sparsely, so nothing is
                # divided by the probability -- exactly as recipe mixing rescales
                # nothing. What would otherwise break is the running average,
                # which would jump between two objectives on different scales; it
                # is therefore reported as the ordinary data-velocity loss this
                # same forward already produced, which is what a run without the
                # flag would have logged.
                average_loss = average_loss - rescaled_rollout_loss + dense_loss
            if soar_weight > 0:
                # The running average stays in the ordinary data-loss units; the
                # separately backpropagated correction is visible in its own metric.
                average_loss = dense_loss
            metrics[LOSS_FOR_AVERAGE_KEY] = average_loss.detach()
        # Keep capture active until backward has completed. Non-reentrant
        # gradient checkpointing recomputes hooked blocks during backward and
        # requires the hook to perform the same tensor operations as forward.
        # begin_step() clears the captures before the next trainable pass.
        # Every consumer has run; nothing beyond this step may inherit the draw.
        self._step_mask = None
        self._step_row_video_timestep = None
        self._step_spatial_density_scale = None
        self._step_keyframes = None
        self._step_guides = None
        self._step_reference_modality = "av"
        self._step_qwen_control_dropout = False
        self._step_recipe = None
        term_every = int(getattr(args, "h3_term_grad_every", 0) or 0)
        if term_every > 0 and bool(self.blocks_to_swap):
            # Every block-swap offloader retires a block on its backward hook
            # firing; a separate autograd.grad per term fires those hooks before
            # the step's real backward and leaves the ring in the wrong state.
            if not getattr(self, "_term_grad_swap_warned", False):
                logger.warning("--h3_term_grad_every needs --blocks_to_swap 0; skipped under block swap")
                self._term_grad_swap_warned = True
            term_every = 0
        if term_every > 0 and int(getattr(accelerator, "num_processes", 1) or 1) > 1:
            # torch.autograd.grad is not an interface DDP's reducer supports; walking
            # a DDP-built graph before the real backward can trip its ready marks.
            if not getattr(self, "_term_grad_ddp_warned", False):
                logger.warning("--h3_term_grad_every is single-process only; skipped under distributed training")
                self._term_grad_ddp_warned = True
            term_every = 0
        if term_every > 0 and int(global_step) % term_every == 0 and torch.is_grad_enabled() and network is not None:
            terms = {
                "main": main_objective,
                "anchor": null_anchor,
                "floor": rollout_field_floor,
                "rollout_anchor": rollout_null_anchor,
                "preservation": base_preservation_term,
            }
            metrics.update(self._term_gradient_metrics(accelerator, network, terms))
        stats_every = int(getattr(args, "h3_adapter_stats_every", 0) or 0)
        if stats_every > 0 and int(global_step) % stats_every == 0 and network is not None:
            metrics.update(self._adapter_stat_metrics(accelerator, network))
        return loss, metrics

    def _term_gradient_metrics(self, accelerator, network, terms: dict) -> dict[str, float]:
        """Per-term gradients on the adapter: norms and pairwise cosines.

        Each term is differentiated separately with the graph retained, so the
        step's own backward runs unchanged afterwards. A term that does not
        reach a parameter contributes zeros there.
        """
        parameters = [parameter for _name, parameter in self._adapter_parameters(accelerator, network)]
        if not parameters:
            return {}
        flats: dict[str, torch.Tensor] = {}
        for name, term in terms.items():
            if term is None or not isinstance(term, torch.Tensor) or not term.requires_grad:
                continue
            grads = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
            flats[name] = torch.cat(
                [
                    (torch.zeros_like(parameter) if grad is None else grad).detach().float().reshape(-1)
                    for parameter, grad in zip(parameters, grads, strict=True)
                ]
            )
        metrics: dict[str, float] = {}
        names = list(flats)
        for name in names:
            metrics[f"h3/grad/{name}_norm"] = float(flats[name].norm())
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                denominator = float(flats[left].norm()) * float(flats[right].norm())
                metrics[f"h3/grad/cos_{left}_{right}"] = (
                    float(torch.dot(flats[left], flats[right])) / denominator if denominator > 0 else 0.0
                )
        return metrics

    def _adapter_stat_metrics(self, accelerator, network) -> dict[str, float]:
        """Norm of the adapter's weight delta and its distance from the EMA."""
        unwrapped = accelerator.unwrap_model(network)
        modules = list(getattr(unwrapped, "unet_loras", ())) + list(getattr(unwrapped, "text_encoder_loras", ()))
        from musubi_tuner.networks.lora import linear_lora_norm_sq

        metrics: dict[str, float] = {}

        if any(getattr(module, "lora_fused_bf16", False) for module in modules):
            metrics["h3/adapter/fused_bf16_hits"] = sum(getattr(module, "lora_fused_bf16_hits", 0) for module in modules)
        totals = torch.zeros(3, device=accelerator.device, dtype=torch.float32)
        contributed = 0
        with torch.no_grad():
            for module in modules:
                delta_norm_sq = getattr(module, "delta_norm_sq", None)
                if callable(delta_norm_sq):
                    totals[0] += delta_norm_sq()
                    contributed += 1
                    continue
                # Unsplit Linear adapters only: the delta is up @ down (NoRA's
                # normalised down weight when the module has one). Split and
                # convolutional adapters are skipped, so the norm covers what it
                # covers and is reported only when something contributed.
                down_module = getattr(module, "lora_down", None)
                effective = getattr(module, "effective_down_weight", None)
                if down_module is None or isinstance(down_module, torch.nn.ModuleList):
                    continue
                down = effective(down_module) if callable(effective) else getattr(down_module, "weight", None)
                up = getattr(getattr(module, "lora_up", None), "weight", None)
                if down is None or up is None or down.dim() != 2 or up.dim() != 2:
                    continue
                factor = getattr(module, "scale", 1.0) * getattr(module, "multiplier", 1.0)
                totals[0] += linear_lora_norm_sq(up, down) * (factor * factor)
                contributed += 1
            if self._adapter_ema is not None:
                for name, parameter in self._adapter_parameters(accelerator, network):
                    shadow = self._adapter_ema.get(name)
                    if shadow is None:
                        continue
                    live = parameter.detach().float()
                    totals[1] += live.square().sum()
                    totals[2] += (live - shadow).square().sum()
        total, live_sq, dist_sq = totals.tolist()
        if contributed:
            metrics["h3/adapter/delta_norm"] = total**0.5
        if live_sq > 0:
            metrics["h3/adapter/ema_rel_dist"] = (dist_sq / live_sq) ** 0.5
        return metrics

    def call_dit(self, *args, **kwargs):
        del args, kwargs
        raise RuntimeError("MiniMax H3 uses its joint audio-video process_batch implementation")

    def _target_slot_metadata(self, args: argparse.Namespace) -> dict[str, str]:
        """Record target slots, their noise coupling and the reference route for inference checks.

        Keys appear only when a run uses slots or a non-default route, so every
        other run's metadata is unchanged.
        """
        metadata: dict[str, str] = {}
        layouts = getattr(self, "_target_slot_layouts", ())
        if layouts:
            metadata["ss_h3_target_slots"] = ",".join(sorted({str(len(layout)) for layout in layouts}))
            metadata["ss_h3_target_indices"] = ",".join(";".join(str(value) for value in layout) for layout in layouts)
            metadata["ss_h3_target_noise_coupling"] = getattr(args, "h3_target_noise_coupling", "independent")
        route = getattr(args, "h3_reference_route", "dual")
        if route != "dual":
            metadata["ss_h3_reference_route"] = route
        return metadata

    def extra_metadata(self, args: argparse.Namespace) -> dict:
        return {
            "ss_minimax_h3_one_frame": str(bool(getattr(args, "one_frame", False))),
            **self._target_slot_metadata(args),
            **({"ss_h3_frozen_nvfp4": "True"} if getattr(args, "h3_frozen_nvfp4", False) else {}),
            "ss_h3_training_mode": args.h3_training_mode,
            "ss_h3_lora_token_refiner": str(args.h3_lora_token_refiner),
            "ss_h3_lora_targets": str(args.h3_lora_targets or "default"),
            "ss_h3_audio_only_spatial_tokens": str(args.h3_audio_only_spatial_tokens),
            "ss_h3_loss_balance": args.h3_loss_balance,
            "ss_h3_loss_mask_normalization": args.h3_loss_mask_normalization,
            "ss_h3_video_loss_weight": str(args.h3_video_loss_weight),
            "ss_h3_audio_loss_weight": str(args.h3_audio_loss_weight),
            "ss_h3_guide_specs": str(getattr(args, "h3_guide_specs", "") or "none"),
            "ss_h3_attn_auto_dispatch": str(args.h3_attn_auto_dispatch),
            "ss_h3_attn_autotune": str(bool(getattr(args, "h3_attn_autotune", False))),
            "ss_h3_attention_cache_blocks": str(getattr(args, "h3_attention_cache_blocks", 0)),
            "ss_h3_linear_cache_blocks": str(getattr(args, "h3_linear_cache_blocks", 0)),
            "ss_h3_linear_cache_mode": str(getattr(args, "h3_linear_cache_mode", "ffn_out")),
            "ss_h3_varlen_padding": str(bool(getattr(args, "h3_varlen_padding", False))),
            "ss_h3_fused_indexed_adaln": str(args.h3_fused_indexed_adaln),
            "ss_h3_fused_swiglu": str(args.h3_fused_swiglu),
            "ss_h3_fused_elementwise": str(getattr(args, "h3_fused_elementwise", False)),
            "ss_h3_lora_fused_bf16": str(bool(getattr(args, "h3_lora_fused_bf16", False))),
            "ss_h3_lora_owned_2d": str(bool(getattr(args, "h3_lora_owned_2d", False))),
            "ss_h3_lora_triton_up_add": str(bool(getattr(args, "h3_lora_triton_up_add", False))),
            "ss_h3_compile_attention": str(getattr(args, "h3_compile_attention", "inline")),
            "ss_h3_swiglu_chunk_rows": str(args.h3_swiglu_chunk_rows),
            "ss_h3_int8_attention": args.h3_int8_attention,
            "ss_h3_sparse_reference_attention": str(getattr(args, "h3_sparse_router", None) is not None),
            "ss_h3_sparse_exact_blocks": str(getattr(args, "h3_sparse_exact_blocks", 64)),
            "ss_h3_sparse_temporal_radius": str(getattr(args, "h3_sparse_temporal_radius", 2)),
            "ss_h3_sparse_data_path": getattr(args, "h3_sparse_data_path", "packed"),
            "ss_h3_sparse_teacher_loss_weight": str(getattr(args, "h3_sparse_teacher_loss_weight", 0.0)),
            "ss_h3_sparse_teacher_only": str(bool(getattr(args, "h3_sparse_teacher_only", False))),
            "ss_h3_sparse_teacher_eval_only": str(bool(getattr(args, "h3_sparse_teacher_eval_only", False))),
            "ss_h3_sparse_teacher_budgets": getattr(args, "h3_sparse_teacher_budgets", "") or "fixed",
            "ss_h3_sparse_teacher_budget_offset": str(getattr(args, "h3_sparse_teacher_budget_offset", 0)),
            "ss_h3_observed_modality": str(args.h3_observed_modality or "none"),
            "ss_h3_image_flow_shift": str(
                args.h3_image_flow_shift
                if args.h3_image_flow_shift is not None
                else ("resolution_aware" if _effective_image_timestep_sampling(args) == "krea2_shift" else "none")
            ),
            "ss_h3_image_timestep_sampling": _image_scheduler_args(args).timestep_sampling,
            **(
                {
                    "ss_h3_teacher_matching": "True",
                    "ss_h3_teacher_conditions": args.h3_teacher_conditions,
                    "ss_h3_teacher_condition_sigma_min": str(args.h3_teacher_condition_sigma_min),
                    "ss_h3_teacher_condition_sigma_max": str(args.h3_teacher_condition_sigma_max),
                    "ss_h3_teacher_loss_mag_weight": str(args.h3_teacher_loss_mag_weight),
                    "ss_h3_teacher_loss_dc_weight": str(args.h3_teacher_loss_dc_weight),
                    "ss_h3_teacher_preservation_weight": str(args.h3_teacher_preservation_weight),
                }
                if getattr(args, "h3_teacher_matching", False)
                else {}
            ),
            "ss_h3_repair_reference": str(getattr(args, "h3_repair_reference", None) or "none"),
            "ss_h3_repair_scale": str(getattr(args, "h3_repair_scale", None) or "none"),
            "ss_h3_repair_reference_weight": str(getattr(args, "h3_repair_reference_weight", 0.0)),
            "ss_h3_repair_null_anchor_weight": str(getattr(args, "h3_repair_null_anchor_weight", 0.0)),
            "ss_h3_attn_vid_iso_weight": str(getattr(args, "h3_attn_vid_iso_weight", 0.0)),
            "ss_h3_attn_vid_iso_qkv_out_weights": str(getattr(args, "h3_attn_vid_iso_qkv_out_weights", "0.1,1.0,1.0,0.5")),
            "ss_h3_attn_vid_iso_blocks": str(getattr(args, "h3_attn_vid_iso_blocks", "0:10")),
            "ss_h3_attn_vid_iso_out_mode": str(getattr(args, "h3_attn_vid_iso_out_mode", "empty")),
            "ss_h3_attn_vid_iso_loss_mode": str(getattr(args, "h3_attn_vid_iso_loss_mode", "mse")),
            "ss_h3_attn_vid_iso_empty_text_weight": str(getattr(args, "h3_attn_vid_iso_empty_text_weight", 0.0)),
            "ss_h3_repair_preservation_probability": str(getattr(args, "h3_repair_preservation_probability", 0.0)),
            "ss_h3_repair_caption_anchors": str(int(getattr(args, "h3_repair_caption_anchors", 4))),
            "ss_h3_repair_caption_probability": str(float(getattr(args, "h3_repair_caption_probability", 1.0))),
            "ss_h3_repair_sigma_weight": str(getattr(args, "h3_repair_sigma_weight", None)),
            "ss_h3_repair_target_multiplier": str(getattr(args, "h3_repair_target_multiplier", None)),
            "ss_h3_reamplify_scale": str(getattr(args, "h3_reamplify_scale", None) or "off"),
            "ss_h3_reamplify_after": str(getattr(args, "h3_reamplify_after", 0)),
            "ss_h3_reamplify_probability": str(getattr(args, "h3_reamplify_probability", 1.0)),
            "ss_h3_guidance_distillation_scale": str(args.h3_guidance_distillation_scale or "one_pass"),
            "ss_h3_guidance_audio_scale": str(getattr(args, "h3_guidance_audio_scale", None) or "same"),
            "ss_h3_guidance_scale_range": (
                "fixed"
                if self._guidance_scale_range is None
                else f"{self._guidance_scale_range[0]},{self._guidance_scale_range[1]}"
            ),
            "ss_h3_guidance_distillation_probability": str(args.h3_guidance_distillation_probability),
            "ss_h3_overlay_weights": _metadata_path_name(getattr(args, "h3_overlay_weights", None)),
            "ss_h3_base_weights_runtime_attach": str(bool(getattr(args, "h3_base_weights_runtime_attach", False))),
            "ss_h3_overlay_weights_multiplier": str(getattr(args, "h3_overlay_weights_multiplier", 1.0)),
            "ss_h3_overlay_training_only": str(bool(getattr(args, "h3_overlay_training_only", False))),
            "ss_h3_validate_without_overlay": str(bool(getattr(args, "h3_validate_without_overlay", False))),
            "ss_h3_guidance_loss_form": args.h3_guidance_loss_form,
            "ss_h3_guidance_loss_schedule": args.h3_guidance_loss_schedule,
            "ss_h3_guidance_null_source": args.h3_guidance_null_source,
            "ss_h3_fuse_frozen_teachers": str(args.h3_fuse_frozen_teachers),
            "ss_h3_guidance_cfg_zero": str(args.h3_guidance_cfg_zero),
            "ss_h3_caption_dropout_rate": str(args.h3_caption_dropout_rate),
            "ss_h3_qwen_control_dropout_rate": str(args.h3_qwen_control_dropout_rate),
            "ss_h3_fp8_quantization_mode": args.h3_fp8_quantization_mode,
            "ss_h3_convrot_int8": str(args.h3_convrot_int8),
            "ss_h3_convrot_int8_bwd": args.h3_convrot_int8_bwd,
            "ss_h3_convrot_int8_fwd": args.h3_convrot_int8_fwd,
            "ss_h3_convrot_int8_fused_bf16_dequant": str(bool(getattr(args, "h3_convrot_int8_fused_bf16_dequant", False))),
            "ss_h3_convrot_int8_lora_fused": str(args.h3_convrot_int8_lora_fused),
            "ss_h3_adaln_rank": str(args.h3_adaln_rank if args.h3_adaln_rank is not None else "full"),
            "ss_h3_reference_image_short_edge": str(args.reference_image_short_edge),
            "ss_h3_reference_image_size_mode": args.reference_image_size_mode,
            "ss_h3_reference_image_max_pixels": str(args.reference_image_max_pixels),
            "ss_h3_reference_video_short_edge": str(args.reference_video_short_edge),
            "ss_h3_reference_video_max_pixels": str(args.reference_video_max_pixels),
            "ss_h3_reference_video_fps": str(args.reference_video_fps),
            "ss_h3_reference_video_stride_rope": str(bool(getattr(args, "h3_reference_video_stride_rope", False))),
            "ss_h3_text_visual_max_pixels": str(args.h3_text_visual_max_pixels),
            "ss_h3_max_caption_tokens": str(args.h3_max_caption_tokens),
            "ss_h3_extension_video_frames": str(args.h3_extension_video_frames),
            "ss_h3_extension_audio_latents": str(args.h3_extension_audio_latents),
            "ss_h3_extension_route": args.h3_extension_route,
            "ss_h3_extension_probability": str(args.h3_extension_probability),
            "ss_h3_mask_probability": str(args.h3_mask_probability),
            "ss_h3_frame_sigma_jitter": str(args.h3_frame_sigma_jitter),
            "ss_h3_spatial_density_jitter": str(args.h3_spatial_density_jitter),
            "ss_h3_keyframe_anchors": args.h3_keyframe_anchors or "none",
            "ss_h3_keyframe_random_count": str(args.h3_keyframe_random_count),
            "ss_h3_mask_mode": args.h3_mask_mode,
            "ss_h3_mask_audio": str(args.h3_mask_audio),
            "ss_h3_base_preservation_loss_weight": str(args.h3_base_preservation_loss_weight),
            **(
                {
                    "ss_h3_audio_preservation_loss_weight": str(
                        float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0)
                    ),
                    "ss_h3_audio_preservation_probability": str(float(getattr(args, "h3_audio_preservation_probability", 1.0))),
                    "ss_h3_audio_preservation_frames": str(int(getattr(args, "h3_audio_preservation_frames", 56))),
                }
                if float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0) > 0
                else {}
            ),
            "ss_h3_field_preservation_weight": str(float(getattr(args, "h3_field_preservation_weight", 0.0) or 0.0)),
            "ss_h3_field_preservation_steps": str(int(getattr(args, "h3_field_preservation_steps", 0) or 0)),
            **(
                {
                    "ss_h3_cfg_consistency_weight": str(float(getattr(args, "h3_cfg_consistency_weight", 0.0) or 0.0)),
                    "ss_h3_cfg_consistency_fm_weight": str(float(getattr(args, "h3_cfg_consistency_fm_weight", 1.0))),
                    "ss_h3_cfg_consistency_probability": str(float(getattr(args, "h3_cfg_consistency_probability", 1.0))),
                    "ss_h3_cfg_consistency_video_scale": str(
                        getattr(args, "h3_cfg_consistency_video_scale", "1.07,2.09,3.31,3.59")
                    ),
                    "ss_h3_cfg_consistency_audio_scale": str(
                        getattr(args, "h3_cfg_consistency_audio_scale", "1.16,1.69,2.04,2.07")
                    ),
                    "ss_h3_cfg_consistency_staged": str(
                        (not bool(getattr(args, "h3_cfg_consistency_detach_empty", False)))
                        and (
                            bool(getattr(args, "h3_cfg_consistency_staged", False))
                            or (bool(getattr(args, "blocks_to_swap", 0) or 0) and not getattr(args, "block_swap_h2d_only", False))
                        )
                    ),
                    "ss_h3_cfg_consistency_detach_empty": str(bool(getattr(args, "h3_cfg_consistency_detach_empty", False))),
                    "ss_h3_cfg_consistency_target": str(getattr(args, "h3_cfg_consistency_target", "base_prompt") or "base_prompt"),
                    "ss_h3_cfg_consistency_normalize": str(getattr(args, "h3_cfg_consistency_normalize", "inv_s") or "inv_s"),
                    "ss_h3_cfg_consistency_empty_fm_weight": str(
                        float(getattr(args, "h3_cfg_consistency_empty_fm_weight", 0.0) or 0.0)
                    ),
                }
                if float(getattr(args, "h3_cfg_consistency_weight", 0.0) or 0.0) > 0
                else {}
            ),
            **(
                {
                    "ss_h3_token_refiner_lr_scale": str(float(getattr(args, "h3_token_refiner_lr_scale", 1.0))),
                }
                if float(getattr(args, "h3_token_refiner_lr_scale", 1.0)) != 1.0
                else {}
            ),
            **(
                {
                    "ss_h3_lora_lr_multipliers": str(getattr(args, "h3_lora_lr_multipliers", "")).strip(),
                }
                if str(getattr(args, "h3_lora_lr_multipliers", "") or "").strip()
                else {}
            ),
            "ss_h3_projection_scale": str(getattr(args, "h3_projection_scale", None) or "off"),
            "ss_h3_guidance_null_anchor_weight": str(getattr(args, "h3_guidance_null_anchor_weight", 0.0)),
            "ss_h3_guidance_null_anchor_weight_end": str(getattr(args, "h3_guidance_null_anchor_weight_end", None)),
            "ss_h3_guidance_null_anchor_probability": str(_anchor_probability(args)),
            "ss_h3_guidance_null_anchor_sigma_min": str(float(getattr(args, "h3_guidance_null_anchor_sigma_min", 0.0) or 0.0)),
            "ss_h3_null_anchor_reuse_empty": str(bool(getattr(args, "h3_null_anchor_reuse_empty", False))),
            "ss_h3_null_anchor_shared_draws": str(bool(getattr(args, "h3_null_anchor_shared_draws", False))),
            "ss_h3_rollout_supervision": str(bool(getattr(args, "h3_rollout_supervision", False))),
            **(
                {
                    "ss_h3_soar_weight": str(float(args.h3_soar_weight)),
                    "ss_h3_soar_aux_points": str(int(args.h3_soar_aux_points)),
                    "ss_h3_soar_rollout_steps": str(int(args.h3_soar_rollout_steps)),
                }
                if float(getattr(args, "h3_soar_weight", 0.0) or 0.0) > 0
                else {}
            ),
            "ss_h3_rollout_probability": str(args.h3_rollout_probability),
            "ss_h3_rollout_steps": str(args.h3_rollout_steps),
            "ss_h3_rollout_window": str(args.h3_rollout_window),
            "ss_h3_rollout_stop_shifted": str(bool(getattr(args, "h3_rollout_stop_shifted", False))),
            "ss_h3_rollout_stop_min": str(float(getattr(args, "h3_rollout_stop_min", 0.0) or 0.0)),
            "ss_h3_rollout_teacher_magnitude_weight": str(float(getattr(args, "h3_rollout_teacher_magnitude_weight", 1.0))),
            "ss_h3_adapter_prompt_only": str(bool(getattr(args, "h3_adapter_prompt_only", False))),
            "ss_h3_guidance_scale_sigma_max": str(float(getattr(args, "h3_guidance_scale_sigma_max", 1.0))),
            "ss_h3_adapter_ema_decay": str(float(getattr(args, "h3_adapter_ema_decay", 0.0) or 0.0)),
            "ss_h3_measured_variance_weighting": _metadata_path_name(getattr(args, "h3_measured_variance_weighting", None)),
            "ss_h3_measured_variance_weight_max": str(float(getattr(args, "h3_measured_variance_weight_max", 4.0))),
            "ss_h3_rollout_teacher": _metadata_path_name(getattr(args, "h3_rollout_teacher_config", None)),
            "ss_h3_rollout_teacher_privilege": str(getattr(args, "h3_rollout_teacher_privilege", "auto")),
            # Recorded although it defines no objective: it is the one rollout
            # knob that changes how the step is executed rather than what it
            # optimizes, and a reader comparing two runs' throughput needs it.
            "ss_h3_rollout_fused_teacher": str(bool(getattr(args, "h3_rollout_fused_teacher", False))),
            "ss_h3_rollout_inactive_supervision": str(getattr(args, "h3_rollout_inactive_supervision", "off")),
            "ss_h3_rollout_inactive_weight": str(getattr(args, "h3_rollout_inactive_weight", _ROLLOUT_INACTIVE_WEIGHT_DEFAULT)),
            "ss_h3_rollout_inactive_probability": str(
                getattr(args, "h3_rollout_inactive_probability", _ROLLOUT_INACTIVE_PROBABILITY_DEFAULT)
            ),
            "ss_h3_teacher_ema_decay": str(float(getattr(args, "h3_teacher_ema_decay", 0.0) or 0.0)),
            **{f"ss_{flag[2:]}": str(value) for flag, value, _default in _teacher_match_settings(args)},
            "ss_h3_rollout_field_floor": str(float(getattr(args, "h3_rollout_field_floor", 0.0) or 0.0)),
            "ss_h3_rollout_field_floor_direction": str(getattr(args, "h3_rollout_field_floor_direction", "self")),
            "ss_h3_rollout_field_cap": str(float(getattr(args, "h3_rollout_field_cap", 0.0) or 0.0)),
            "ss_h3_rollout_null_anchor_weight": str(float(getattr(args, "h3_rollout_null_anchor_weight", 0.0) or 0.0)),
            "ss_h3_rollout_prefix": str(getattr(args, "h3_rollout_prefix", "student")),
            "ss_h3_rollout_field_floor_sigma_max": str(float(getattr(args, "h3_rollout_field_floor_sigma_max", 1.0))),
            "ss_h3_rollout_field_floor_sigma_min": str(float(getattr(args, "h3_rollout_field_floor_sigma_min", 0.0) or 0.0)),
            "ss_h3_base_preservation_probability": str(args.h3_base_preservation_probability),
            "ss_h3_dop_loss_weight": str(args.h3_dop_loss_weight),
            "ss_h3_dop_probability": str(args.h3_dop_probability),
            "ss_h3_dop_trigger": args.h3_dop_trigger or "none",
            "ss_h3_dop_class_prompt": args.h3_dop_class_prompt or "none",
            "ss_h3_dop_caption_mode": args.h3_dop_caption_mode,
            "ss_h3_two_teacher_weights": _metadata_path_name(getattr(args, "h3_two_teacher_weights", None)),
            "ss_h3_two_teacher_loss_weight": str(float(getattr(args, "h3_two_teacher_loss_weight", 0.0) or 0.0)),
            "ss_h3_two_teacher_bare_weight": str(float(getattr(args, "h3_two_teacher_bare_weight", 1.0))),
            "ss_h3_two_teacher_data_weight": str(float(getattr(args, "h3_two_teacher_data_weight", 0.0) or 0.0)),
            "ss_h3_two_teacher_sigma_min": str(float(getattr(args, "h3_two_teacher_sigma_min", 0.0) or 0.0)),
            "ss_h3_two_teacher_snapshot_step": str(int(getattr(args, "h3_two_teacher_snapshot_step", 0) or 0)),
            "ss_h3_two_teacher_multiplier": str(float(getattr(args, "h3_two_teacher_multiplier", 1.0))),
            "ss_h3_dop_sigma_min": str(float(getattr(args, "h3_dop_sigma_min", 0.0) or 0.0)),
            "ss_h3_shift_video": str(args.h3_shift_video),
            "ss_h3_shift_audio": str(args.h3_shift_audio),
            "ss_h3_sigma_sqrt_max_weight": str(args.h3_sigma_sqrt_max_weight),
            "ss_h3_timestep_sampling": args.timestep_sampling,
            "ss_h3_timestep_focus_min": str(args.h3_timestep_focus_min),
            "ss_h3_timestep_focus_max": str(args.h3_timestep_focus_max),
            "ss_h3_timestep_focus_probability": str(args.h3_timestep_focus_probability),
            "ss_h3_crepa": _sanitize_crepa_metadata_json(self._crepa_config),
        }


def setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--block_swap_pin_pool_blocks",
        type=int,
        default=1,
        help="CPU masters per pinned allocation for block-level H2D-only swap or the trainable ring (default: 1)",
    )
    parser.add_argument(
        "--resume_as_new_shard",
        action="store_true",
        help="load --resume training state but start this new dataset at local step zero, preserving optimizer, scheduler and RNG",
    )
    parser.add_argument(
        "--h3_repair_reference",
        choices=("empty", "caption"),
        default=None,
        help=(
            "train a guidance-restoring LoRA using a frozen prompted branch and either the frozen empty branch or "
            "an average over other cached real captions"
        ),
    )
    parser.add_argument(
        "--h3_repair_scale",
        type=str,
        default=None,
        help="reconstruction scale: constant >=1, or intercept,slope evaluated at each modality's sigma and floored at 1",
    )
    parser.add_argument(
        "--h3_repair_reference_weight",
        type=float,
        default=0.0,
        help="caption mode only: hold the trainable empty branch to the caption-marginal reference; 0 disables",
    )
    parser.add_argument(
        "--h3_repair_null_anchor_weight",
        type=float,
        default=0.0,
        help=("hold an already-evaluated trainable empty branch to the frozen base empty branch; never adds a trainable forward"),
    )
    parser.add_argument(
        "--h3_attn_vid_iso_weight",
        type=float,
        default=0.0,
        help=(
            "video-token attention isolation penalty weight on detached video activations in blocks.<idx>.attn.{qkv,out}_proj; "
            "0 disables"
        ),
    )
    parser.add_argument(
        "--h3_attn_vid_iso_qkv_out_weights",
        type=str,
        default="0.1,1.0,1.0,0.5",
        help="comma-separated relative weights q,k,v,out for --h3_attn_vid_iso_weight (default 0.1,1.0,1.0,0.5)",
    )
    parser.add_argument(
        "--h3_attn_vid_iso_blocks",
        type=str,
        default="0:10",
        help="transformer block indices/slice targeted by --h3_attn_vid_iso_weight (default 0:10; supports 'all' or '0,1,2')",
    )
    parser.add_argument(
        "--h3_attn_vid_iso_max_tokens",
        type=int,
        default=256,
        help="maximum number of video tokens subsampled per block for --h3_attn_vid_iso_weight (default 256)",
    )
    parser.add_argument(
        "--h3_attn_vid_iso_out_mode",
        type=str,
        choices=("empty", "all"),
        default="empty",
        help="when to apply out_proj video-token isolation: strictly on empty branch ('empty', default) or all branches ('all')",
    )
    parser.add_argument(
        "--h3_attn_vid_iso_loss_mode",
        type=str,
        choices=("mse", "rms"),
        default="mse",
        help="scale mode for --h3_attn_vid_iso_weight: 'mse' (relative mean-square, default) or 'rms' (smooth Charbonnier relative RMS)",
    )
    parser.add_argument(
        "--h3_attn_vid_iso_empty_text_weight",
        type=float,
        default=0.0,
        help="relative weight for isolating empty-prompt text tokens on the empty branch in --h3_attn_vid_iso_weight (0 disables)",
    )
    parser.add_argument(
        "--h3_repair_preservation_probability",
        type=float,
        default=0.0,
        help=(
            "probability of replacing the complete repair objective with a frozen-base match under the step's "
            "selected conditioning; must lie in [0, 1)"
        ),
    )
    parser.add_argument(
        "--h3_repair_caption_anchors",
        type=int,
        default=4,
        help="number of other cached corpus captions averaged on an active caption-repair step (default 4)",
    )
    parser.add_argument(
        "--h3_repair_caption_probability",
        type=float,
        default=1.0,
        help=(
            "probability of evaluating caption anchors; below 1 uses the unbiased empty baseline plus the active "
            "caption-minus-empty correction divided by this probability"
        ),
    )
    parser.add_argument(
        "--h3_repair_sigma_weight",
        type=str,
        default=None,
        help="repair-only weights low,high at sigma .40/.95 or low,mid,high at .40/.80/.95",
    )
    parser.add_argument(
        "--h3_repair_target_multiplier",
        type=str,
        default=None,
        help="multiply prompted-to-recovered displacement at sigma .40/.80/.95; extrapolation past reference is rejected",
    )
    parser.description = "Train a MiniMax H3 LoRA with synchronized video and audio flow matching"
    parser.add_argument(
        "--h3_training_mode",
        choices=("fl2va", "ref2va", "ref2va_omni"),
        default="fl2va",
        help=(
            "select the conditioning pipeline: fl2va for T2VA/I2VA/FL2VA/L2VA caches "
            "(accepts an explicit FL2VA or Ref2VA checkpoint), ref2va for strict references, "
            "or ref2va_omni for zero-or-more references"
        ),
    )
    parser.add_argument(
        "--one_frame",
        action="store_true",
        help="accept MiniMax H3 one-frame caches with explicit target/control frame indices",
    )
    parser.add_argument(
        "--h3_target_noise_coupling",
        choices=H3_TARGET_NOISE_COUPLINGS,
        default="independent",
        help=(
            "noise of one-frame target slots (fp_1f_target_indices): an independent draw per slot, or slot 0's draw "
            "shared by every slot; requires --one_frame"
        ),
    )
    parser.add_argument(
        "--h3_reference_route",
        choices=H3_REFERENCE_ROUTES,
        default="dual",
        help=(
            "where one-frame timed controls and Ref2VA image references are shown: dual (released: Qwen3-VL and DiT "
            "rows), qwen_image_only, dit_latent_only, or text_only; must match the route the text cache was written with"
        ),
    )
    parser.add_argument(
        "--h3_teacher_matching", action="store_true", help="match a frozen same-base teacher given privileged conditions"
    )
    parser.add_argument("--h3_teacher_conditions", choices=tuple(_TEACHER_CONDITION_IDS), default="first,last")
    parser.add_argument("--h3_teacher_condition_sigma_min", type=float, default=0.0)
    parser.add_argument("--h3_teacher_condition_sigma_max", type=float, default=0.75)
    parser.add_argument("--h3_teacher_loss_mag_weight", type=float, default=1.0)
    parser.add_argument("--h3_teacher_loss_dc_weight", type=float, default=1.0)
    parser.add_argument("--h3_teacher_preservation_weight", type=float, default=1.0)
    parser.add_argument(
        "--h3_lora_token_refiner",
        action="store_true",
        help=(
            "also train LoRA adapters on the two H3 text token-refiner blocks; "
            "off by default and supported by networks.lora_minimax_h3, networks.loha and networks.lokr"
        ),
    )
    parser.add_argument(
        "--h3_lora_targets",
        type=str,
        default=None,
        metavar="SPEC",
        help=(
            "select H3 LoRA groups and optional block ranges in one expression, for example "
            "'attention:0-13;mlp:3-5;audio'; omitted preserves the normal attention+MLP block target"
        ),
    )
    parser.add_argument(
        "--h3_audio_only_spatial_tokens",
        action="store_true",
        help=(
            "for audio-only target datasets, add one zero-initialized H3 spatial token per latent frame "
            "to the forward while keeping video loss disabled; opt-in because it changes the "
            "packed sequence relative to the native zero-video-row audio-only path"
        ),
    )
    parser.add_argument("--text_encoder", type=str, help="Qwen3-VL H3 BF16 checkpoint used only for sampling prompts")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=default_text_encoder_assets(),
        help="H3 tokenizer/processor directory used for sampling; defaults to the metadata bundled with Musubi",
    )
    parser.add_argument("--audio_vae", type=str, help="MiniMax H3 audio VAE checkpoint used only for sampling")
    parser.add_argument(
        "--text_encoder_quantization",
        choices=("none", "int8", "nf4", "nvfp4", "nvfp4_awq"),
        default="none",
        help="optional Qwen3-VL quantization while pre-encoding sampling prompts",
    )
    parser.add_argument(
        "--h3_text_encoder_blocks_to_stream",
        type=int,
        default=0,
        help="stream this many of the 50 frozen Qwen3-VL layers from CPU while encoding sample prompts (CUDA only)",
    )
    parser.add_argument(
        "--h3_text_visual_max_pixels",
        type=int,
        default=0,
        help="maximum pixels per sampling control image presented to Qwen3-VL; 0 disables the cap",
    )
    parser.add_argument(
        "--h3_nvfp4_scaled_mm",
        "--nvfp4_scaled_mm",
        action="store_true",
        help="use Blackwell W4A4 scaled_mm for a native NVFP4/AWQ sampling text encoder (PyTorch 2.10+)",
    )
    parser.add_argument(
        "--h3_loss_balance",
        choices=("token", "modality"),
        default="token",
        help="combine joint AV loss over all valid latent elements or equally by modality means; token matches the validation accumulators and keeps the per-modality gradient scale stable regardless of packed token counts",
    )
    parser.add_argument(
        "--h3_loss_mask_normalization",
        choices=("weighted", "active", "full"),
        default="weighted",
        help=(
            "soft-mask reduction: weighted (alias active) divides by the sum of mask weights to keep loss scale stable; "
            "full divides by every latent element so lower coverage also lowers total gradient strength"
        ),
    )
    parser.add_argument("--h3_video_loss_weight", type=float, default=1.0)
    parser.add_argument("--h3_audio_loss_weight", type=float, default=1.0)
    parser.add_argument(
        "--h3_attn_auto_dispatch",
        action="store_true",
        help=(
            "prioritize cuDNN SDPA for large maskless CUDA BF16/FP16 attention shapes; "
            "short, masked, CPU, and FP32 workloads retain ordinary SDPA"
        ),
    )
    parser.add_argument(
        "--h3_attn_autotune",
        action="store_true",
        help=(
            "probe every runnable unmasked attention backend (plain SDPA, cuDNN-priority SDPA, and each installed "
            "FlashAttention) on the real packed Q/K/V once per exact shape and use the measured winner; "
            "requires --sdpa and replaces --h3_attn_auto_dispatch's fixed priority with an actual timing. Masked, "
            "block-sparse, and INT8 calls keep their existing paths"
        ),
    )
    parser.add_argument(
        "--h3_sample_keep_dit_resident",
        action="store_true",
        help=(
            "keep the DiT on the GPU while sample decoders run instead of evacuating ~66GB to CPU and back per "
            "sample; requires enough free VRAM for the VAE decode beside the resident weights (a decode OOM "
            "falls back to the evacuate-and-retry path automatically)"
        ),
    )
    parser.add_argument(
        "--h3_varlen_padding",
        action="store_true",
        help=(
            "run [B,1,S] key-validity padding masks as a flat flash-attn varlen call: each row's valid tokens are "
            "gathered, attended once, and scattered back instead of paying the O(S^2) masked SDPA path on every "
            "block. Semantics are identical (pad-row outputs are discarded downstream); requires flash_attn and "
            "falls back to masked SDPA when unavailable or when the mask is pairwise"
        ),
    )
    parser.add_argument(
        "--h3_observed_modality",
        type=str,
        default=None,
        choices=["video", "audio", "random"],
        help=(
            "Train one modality while the other is read as clean conditioning at the released "
            "transformer's own conditioning noise level. 'video' trains audio from video "
            "(video-to-audio / Foley); 'audio' trains video from audio; 'random' redraws the task "
            "each step across joint, video-observed and audio-observed, producing one adapter that "
            "keeps all three. Requires datasets that cache both modalities, and overrides the "
            "observed modality's loss weight to zero."
        ),
    )
    parser.add_argument(
        "--h3_image_timestep_sampling",
        choices=_H3_IMAGE_TIMESTEP_SAMPLING,
        default="auto",
        help=(
            "image-batch timestep distribution: auto preserves the resolution-aware historical default unless "
            "--timestep_sampling was explicitly set, inherit always uses that global selection, or choose an "
            "image-specific distribution"
        ),
    )
    parser.add_argument(
        "--h3_image_flow_shift",
        type=float,
        default=None,
        help=(
            "apply one fixed exponential shift after the selected image timestep distribution; with the historical "
            "auto image sampler this replaces its resolution-aware shift while preserving its sigmoid base. "
            "Video batches continue to use the released synchronized H3 schedule"
        ),
    )
    parser.add_argument(
        "--h3_guidance_distillation_scale",
        type=float,
        default=None,
        help="enable optional two-pass guidance-consistent training with an authoritative distillation scale",
    )
    parser.add_argument(
        "--h3_guidance_audio_scale",
        type=float,
        default=None,
        help=(
            "distillation scale for the AUDIO half of the guidance target; unset (default) uses the shared configured "
            "scale for both modalities, including a per-sample draw under --h3_guidance_scale_range. The audio field "
            "of the released checkpoints is not "
            "a clean amplification of a null-to-data difference (measured: its implied scale is not constant across "
            "sigma and its residual is nearly all systematic at the top), so an amplified audio target adds noise "
            "without a matching field to hold; 1.0 keeps the audio target plain while the video keeps the guidance "
            "form. Must be at least 1; ignored when the guidance objective is off"
        ),
    )
    parser.add_argument(
        "--h3_guidance_scale_range",
        type=str,
        default=None,
        metavar="LOWER,UPPER",
        help=(
            "draw the guidance-distillation scale uniformly in [LOWER, UPPER], once per micro-batch sample and step, "
            "instead of pinning the single --h3_guidance_distillation_scale (mutually exclusive with it). LOWER must "
            "be greater than 1 and no greater than UPPER. The draw uses its own distributed-synchronized generator, "
            "so adding the range leaves every other random branch of a seeded run untouched; validation reads the "
            "midpoint so its loss stays comparable. Composes with --h3_guidance_distillation_probability and with "
            "both --h3_guidance_loss_form and --h3_guidance_loss_schedule"
        ),
    )
    parser.add_argument(
        "--h3_overlay_weights",
        type=str,
        default=None,
        help=(
            "apply a LoRA (Musubi or Diffusers/PEFT keys) as a separate frozen module instead of merging it into the "
            "base weights; works on an INT8 ConvRot base, is excluded from the optimizer and saved checkpoints, and is "
            "by default active on all forwards including samples and the base-preservation reference"
        ),
    )
    parser.add_argument(
        "--h3_base_weights_runtime_attach",
        action="store_true",
        help=(
            "attach every --base_weights LoRA as an independently scaled frozen runtime module instead of merging "
            "it into the H3 checkpoint; adapters remain outside the optimizer and exported trainable LoRA"
        ),
    )
    parser.add_argument(
        "--h3_overlay_weights_multiplier",
        type=float,
        default=1.0,
        help="strength of --h3_overlay_weights (default 1.0); requires --h3_overlay_weights",
    )
    parser.add_argument(
        "--h3_overlay_training_only",
        action="store_true",
        help=(
            "keep --h3_overlay_weights active for training and (unless --h3_validate_without_overlay) data-loss "
            "validation, but disable only that frozen overlay during sample generation; the trainable LoRA remains active"
        ),
    )
    parser.add_argument(
        "--h3_validate_without_overlay",
        action="store_true",
        help=(
            "run validation (data loss and every probe) with the --h3_overlay_weights overlay disabled, so metrics "
            "describe the saved LoRA on the stock checkpoint; requires --h3_overlay_training_only"
        ),
    )
    parser.add_argument(
        "--h3_guidance_distillation_probability",
        type=float,
        default=1.0,
        help=(
            "probability of evaluating the empty-conditioning guidance branch on a batch; the guidance correction "
            "is divided by this probability to preserve the expected gradient, and the draw is synchronized across "
            "distributed ranks"
        ),
    )
    parser.add_argument(
        "--h3_extension_video_frames",
        type=int,
        default=0,
        help=(
            "leading latent video frames observed as context instead of generated, training video extension. "
            "The observed span is packed as clean condition rows and removed from the loss"
        ),
    )
    parser.add_argument(
        "--h3_extension_audio_latents",
        type=int,
        default=0,
        help="leading audio latents observed as context instead of generated, training audio extension",
    )
    parser.add_argument(
        "--h3_extension_probability",
        type=float,
        default=1.0,
        help=(
            "probability of training the extension recipe on a step; the remaining steps train the plain objective "
            "or, when masking is also configured, whichever recipe the shared per-step draw selects. Requires the "
            "extension flags and is synchronized across distributed ranks"
        ),
    )
    parser.add_argument(
        "--h3_frame_sigma_jitter",
        type=float,
        default=0.0,
        help=(
            "spread each latent frame's noise level around the step's shared schedule position by up to this much, "
            "so one forward supervises a range of the schedule instead of a single point"
        ),
    )
    parser.add_argument(
        "--h3_spatial_density_jitter",
        type=float,
        default=0.0,
        help=(
            "perturb the area normalization of the spatial RoPE grids by up to this fraction each step, drawn "
            "log-uniformly from [1/(1+j), 1+j], so fixed-resolution data still trains a range of token spacings. "
            "0 disables it"
        ),
    )
    parser.add_argument(
        "--h3_batched_microbatch",
        action="store_true",
        help=(
            "run the plain data objective for a multi-item batch through one shared forward, with each item's text padded "
            "to the batch maximum and the pad rows attention-masked. Best for image datasets with a per-dataset batch size "
            "above 1 (about five times faster per step); any non-plain step or layout-heterogeneous batch uses the "
            "ordinary per-item loop"
        ),
    )
    parser.add_argument(
        "--h3_timestep_focus_min",
        type=float,
        default=0.4,
        help="lower edge of the unshifted base-sigma focus band",
    )
    parser.add_argument(
        "--h3_timestep_focus_max",
        type=float,
        default=0.8,
        help="upper edge of the unshifted base-sigma focus band",
    )
    parser.add_argument(
        "--h3_timestep_focus_probability",
        type=float,
        default=0.0,
        help=(
            "probability of sampling video/AV batches uniformly from the focus band instead of the full base-sigma "
            "range; image batches retain their resolution-aware schedule, and 0 preserves H3's default distribution"
        ),
    )
    parser.add_argument(
        "--h3_keyframe_anchors",
        type=str,
        default="",
        help=(
            "comma-separated conditioning frames given as clean context, each 'first', 'last', or a latent frame "
            "index, for example 'first,last' or '0,11,21'. Generalizes first/last keyframe conditioning to any set, "
            "training interpolation between arbitrary anchors"
        ),
    )
    parser.add_argument(
        "--h3_keyframe_random_count",
        type=int,
        default=0,
        help="draw this many distinct conditioning frames at random each step instead of listing them",
    )
    parser.add_argument(
        "--h3_guide_specs",
        type=str,
        default="",
        metavar="START:VIDEO_LATENTS:AUDIO_LATENTS[;...]",
        help=(
            "target-derived Ref2VA guide spans on the decoded pixel-frame timeline; for example '0:2:4;21:0:8' "
            "adds one AV guide and one audio-only guide. Negative START counts from the end. Visual starts must "
            "land on a cached VAE-window boundary and audio starts must be multiples of 3 pixel frames; zero selects "
            "no guide for that stream"
        ),
    )
    parser.add_argument(
        "--reference_image_short_edge",
        type=int,
        default=REFERENCE_IMAGE_SHORT_EDGE,
        help=(
            "short edge in pixels the Ref2VA reference caches were built with; it selects the matching reference "
            "cache keys and must equal the value given to latent caching"
        ),
    )
    parser.add_argument(
        "--reference_image_size_mode",
        choices=REFERENCE_IMAGE_SIZE_MODES,
        default="short_edge",
        help="Ref2VA image sizing used by both text and latent caches",
    )
    parser.add_argument(
        "--reference_image_max_pixels",
        type=int,
        default=0,
        help="optional target-area reference pixel cap; 0 uses the target bucket area",
    )
    parser.add_argument(
        "--reference_video_short_edge",
        type=int,
        default=REFERENCE_VIDEO_SHORT_EDGE,
        help="Ref2VA reference-video short edge used by both text and latent caches (default 768)",
    )
    parser.add_argument(
        "--reference_video_max_pixels",
        type=int,
        default=REFERENCE_VIDEO_MAX_PIXELS,
        help="maximum pixels per Ref2VA reference-video frame (default 768x1344)",
    )
    parser.add_argument(
        "--reference_video_fps",
        type=float,
        default=REFERENCE_VIDEO_FPS,
        help=(
            "reference-video subsampling rate in frames per source second the Ref2VA caches were built with; "
            "0 (default) selects the truncating caches and must equal the value given to both caching stages"
        ),
    )
    parser.add_argument(
        "--h3_reference_video_stride_rope",
        action="store_true",
        help="use source-time RoPE for sampled reference videos; requires positive --reference_video_fps and matching cache metadata",
    )
    parser.add_argument(
        "--h3_mask_mode",
        choices=("off", "box", "border", "segment", "dataset"),
        default="off",
        help=(
            "video conditioning mask: box trains inpainting, border trains outpainting, segment hides a run of "
            "frames, all drawn procedurally per step; dataset instead reads the region the dataset authored via "
            "conditioning_mask_directory/conditioning_mask_path. The observed region is presented as clean context "
            "and excluded from the loss"
        ),
    )
    parser.add_argument(
        "--h3_mask_audio",
        action="store_true",
        help="also hide a contiguous run of audio latents, training audio inpainting alongside the video mask",
    )
    parser.add_argument(
        "--h3_mask_probability",
        type=float,
        default=1.0,
        help=(
            "probability of training the masked recipe on a step; the remaining steps train the plain objective "
            "or, when extension is also configured, whichever recipe the shared per-step draw selects. Requires "
            "--h3_mask_mode or --h3_mask_audio and is synchronized across distributed ranks"
        ),
    )
    parser.add_argument(
        "--h3_mask_min_fraction",
        type=float,
        default=0.25,
        help="smallest fraction of each masked axis the generated region may cover",
    )
    parser.add_argument(
        "--h3_mask_max_fraction",
        type=float,
        default=0.75,
        help="largest fraction of each masked axis the generated region may cover",
    )
    parser.add_argument(
        "--h3_extension_route",
        choices=("condition_rows", "per_row_sigma"),
        default="condition_rows",
        help=(
            "how the observed context is presented. condition_rows duplicates it as clean rows, generalizing the "
            "released keyframe contract. per_row_sigma pins the observed rows inside the target block, costing no "
            "extra tokens but placing intra-block noise levels outside what the released weights have seen"
        ),
    )
    parser.add_argument(
        "--h3_max_caption_tokens",
        type=int,
        default=0,
        help="caption-token cap used to build the H3 text cache; 0 expects uncapped caches",
    )
    parser.add_argument(
        "--h3_caption_dropout_rate",
        type=float,
        default=0.0,
        help=(
            "probability of replacing the prompt with the cached empty conditioning for a step, training the "
            "unconditional branch; requires --cache_guidance_empty. Steps that drop the caption skip the "
            "guidance-consistent correction, which has nothing to invert without a prompt"
        ),
    )
    parser.add_argument(
        "--h3_qwen_control_dropout_rate",
        type=float,
        default=0.0,
        help=(
            "EXPERIMENTAL probability of presenting a step without its qwen_control_* visuals, CFG style; requires a "
            "text cache written with --h3_qwen_control_dropout. 0 (default) always shows the controls"
        ),
    )
    parser.add_argument(
        "--h3_guidance_loss_form",
        choices=("normalized", "contrastive"),
        default="normalized",
        help=(
            "normalized applies flow loss to the reconstructed conditional field; contrastive applies the equivalent "
            "scale-squared loss magnitude of a direct extrapolated target"
        ),
    )
    parser.add_argument(
        "--h3_guidance_loss_schedule",
        choices=("sigma", "constant"),
        default="sigma",
        help=(
            "sigma uses effective_scale = 1 + (configured_scale - 1) * modality_sigma; "
            "constant applies the configured guidance scale at every noise level"
        ),
    )
    parser.add_argument(
        "--h3_guidance_null_source",
        choices=("live", "frozen"),
        default="live",
        help=(
            "live evaluates the null-conditioning branch with the trainable adapter active; frozen disables the "
            "adapter for that forward so the guidance correction inverts a fixed base field"
        ),
    )
    parser.add_argument(
        "--h3_guidance_cfg_zero",
        action="store_true",
        help=(
            "CFG-Zero* style rescale of the null branch before the guidance form is applied: each sample and "
            "modality projects the null prediction onto the conditional field"
        ),
    )
    parser.add_argument(
        "--h3_fuse_frozen_teachers",
        action="store_true",
        help=(
            "EXPERIMENTAL batch the frozen empty-guidance and base-preservation teachers into one transformer forward; "
            "requires frozen guidance and active base preservation, and may use more peak VRAM"
        ),
    )
    parser.add_argument(
        "--h3_validation_field_probe",
        action="store_true",
        help=(
            "DEBUG. Reported against the frozen base checkpoint, so it is incompatible with --base_weights, which "
            "merges an adapter into that checkpoint. val/velocity_err is an ENERGY ratio (squared error over squared "
            "target), so two runs are comparable at equal values but the axis is not linear -- interpolate on its "
            "square root, not on it. "
            "Report what the adapter has done to the guidance field, measured against the frozen base "
            "on the validation items. Diagnostic only, subject to removal, and not part of any recommended "
            "recipe. Requires a validation set and empty-text caches (--cache_guidance_empty)"
        ),
    )
    parser.add_argument(
        "--h3_validation_rollout_probe",
        type=int,
        default=0,
        help=(
            "roll the adapter and the frozen base out from the same noise for this many Euler steps and report, at "
            "the states reached, how wrong the adapter's own clean-clip estimate is and how much of the guidance "
            "field survives THERE. The field probe beside it measures on noised data states, which generation never "
            "visits, so a method that works by correcting where the sampler goes cannot register in it. Costs "
            "2*steps+4 no-grad forwards per validation, paid once per dataset rather than per item and bin. 0 "
            "disables"
        ),
    )
    parser.add_argument(
        "--h3_validation_rollout_stop",
        type=float,
        default=0.5,
        help=(
            "unshifted sigma the validation rollout walks down to (default 0.5); lower goes further along the "
            "trajectory and costs the same, higher stays nearer the noise the walk started from"
        ),
    )
    parser.add_argument(
        "--h3_profile_steps",
        type=int,
        default=0,
        help=(
            "profile this many optimizer steps with torch.profiler once three warm-up steps have passed and report "
            "one table of device time per kernel category (attention, GEMM, host<->device swap, elementwise/other) "
            "plus the idle time outside the union of all kernel intervals, to the log and to "
            "<output_dir>/<output_name>_profile.txt. Category shares can add up to more than the busy time because "
            "streams overlap. The run must be at least 3 + N optimizer steps long. Profiling stops afterwards and "
            "training continues. Diagnostic only. 0 disables"
        ),
    )
    parser.add_argument(
        "--h3_soar_weight",
        type=float,
        default=0.0,
        help=(
            "EXPERIMENTAL SOAR auxiliary correction weight. Each enabled step takes one detached adapted Euler step "
            "from the ordinary data state, re-noises toward the same noise, and regresses to the original clean data. "
            "The base and auxiliary losses are normalized by 1 + weight * auxiliary_points. 0 disables"
        ),
    )
    parser.add_argument(
        "--h3_soar_aux_points",
        type=int,
        default=1,
        help="number of independently re-noised SOAR correction points per data step",
    )
    parser.add_argument(
        "--h3_soar_rollout_steps",
        type=int,
        default=20,
        help="base-sigma schedule resolution; the detached Euler endpoint is one 1/N interval below the data state",
    )
    parser.add_argument(
        "--h3_rollout_supervision",
        action="store_true",
        help=(
            "EXPERIMENTAL truncated on-policy rollout supervision (D-OPSD). On a drawn subset of steps the VIDEO "
            "objective is replaced: the model's own sampler runs --h3_rollout_steps no-grad Euler steps from pure "
            "noise to a randomly drawn stopping sigma, and the next --h3_rollout_window states are supervised "
            "against the frozen base conditioned on the target clip's own frames (--h3_rollout_teacher_config). "
            "Audio keeps its ordinary data loss on those steps, because the Qwen conditioner has no audio path and "
            "the teacher was measured to carry no audio advantage"
        ),
    )
    parser.add_argument(
        "--h3_rollout_teacher_config",
        type=str,
        default=None,
        help=(
            "second dataset TOML whose text-encoder cache carries the privileged teacher conditioning -- the SAME "
            "items as --dataset_config, privileged either by the target clip's frames attached as qwen_control_* "
            "assets (variant A) or by extra target frames cached as additional references (variant B). Target "
            "latents always come from the training batch. Pairing is by item key and an unpaired or unprivileged "
            "corpus fails before the model loads"
        ),
    )
    parser.add_argument(
        "--h3_rollout_teacher_privilege",
        type=str,
        choices=TEACHER_PRIVILEGE_CHANNELS,
        default="auto",
        help=(
            "which channel carries the teacher's advantage. auto reads the caches: qwen_control_* visuals in the "
            "teacher's TEXT cache (variant A), otherwise strictly more reference entries in its LATENT cache than "
            "the student holds for the same item (variant B). Pin the channel only to measure one of two that a "
            "corpus happens to carry both of"
        ),
    )
    parser.add_argument(
        "--h3_rollout_probability",
        type=float,
        default=_ROLLOUT_PROBABILITY_DEFAULT,
        help=(
            "probability that a step trains the rollout objective instead of the data one for video. The draw is "
            "synchronized across distributed ranks. No loss is divided by it: the objective is swapped, not "
            "sparsely estimated, so the reported average loss is the ordinary data-velocity loss instead"
        ),
    )
    parser.add_argument(
        "--h3_rollout_steps",
        type=int,
        default=_ROLLOUT_STEPS_DEFAULT,
        help=(
            "no-grad Euler steps of the model's own sampler, from pure noise to the drawn stopping sigma, that "
            "carry the state on-policy before supervision starts. Each costs one forward and no memory beyond the "
            "state itself"
        ),
    )
    parser.add_argument(
        "--h3_rollout_window",
        type=int,
        default=_ROLLOUT_WINDOW_DEFAULT,
        help=(
            f"supervised sub-steps taken after the on-policy state, at most {MAX_ROLLOUT_WINDOW}. Each costs one "
            "trainable forward and one no-grad teacher forward, and the state advances between them under "
            "stop-grad from the student's own prediction, so a long window drifts away from the states the "
            "teacher's advantage was measured on"
        ),
    )
    parser.add_argument(
        "--h3_rollout_stop_shifted",
        action="store_true",
        help=(
            "draw the rollout's stopping point uniformly over the SHIFTED video sigma range instead of the "
            "unshifted base grid, then invert the shift to reach it. With --h3_shift_video 12 a uniform base draw "
            "lands almost every stop above shifted sigma 0.9, so the mid band the D-OPSD preflight measured the "
            "teacher to be strongest in (-50% relative error at .6) is never supervised. Reaching the lower base "
            "sigmas this produces needs more --h3_rollout_steps for the state to stay on-policy"
        ),
    )
    parser.add_argument(
        "--h3_rollout_fused_teacher",
        action="store_true",
        help=(
            "run each supervised sub-step's student and teacher forwards through ONE pass over the transformer "
            "blocks instead of two. The two arms pack different sequences -- the teacher's presentation is the "
            "longer one -- so they are interleaved block by block rather than batched, which leaves every arm's "
            "attention exactly what it was and makes --blocks_to_swap stream each swapped block once per sub-step "
            "instead of twice. Off by default so the two paths stay A/B comparable"
        ),
    )
    parser.add_argument(
        "--h3_rollout_inactive_supervision",
        choices=_ROLLOUT_INACTIVE_MODES,
        default="off",
        help="optional privileged depth-zero supervision on steps not selected for rollout",
    )
    parser.add_argument(
        "--h3_rollout_inactive_weight",
        type=float,
        default=_ROLLOUT_INACTIVE_WEIGHT_DEFAULT,
        help="positive weight of the inactive teacher-velocity or teacher-gap auxiliary",
    )
    parser.add_argument(
        "--h3_rollout_inactive_probability",
        type=float,
        default=_ROLLOUT_INACTIVE_PROBABILITY_DEFAULT,
        help="share of logical steps whose inactive branch is eligible; no probability correction is applied",
    )
    parser.add_argument(
        "--h3_teacher_ema_decay",
        type=float,
        default=0.0,
        help=("fixed EMA decay in (0, 1) for a frozen adapter used only by privileged depth-zero rollout teacher arms; 0 disables"),
    )
    parser.add_argument("--h3_rollout_teacher_match_sigma_max", type=float, default=_TEACHER_MATCH_SIGMA_MAX_DEFAULT)
    parser.add_argument("--h3_rollout_teacher_match_dc_weight", type=float, default=_TEACHER_MATCH_DC_WEIGHT_DEFAULT)
    parser.add_argument("--h3_rollout_teacher_match_mag_weight", type=float, default=_TEACHER_MATCH_MAG_WEIGHT_DEFAULT)
    parser.add_argument(
        "--h3_rollout_teacher_match_preservation_weight",
        type=float,
        default=_TEACHER_MATCH_PRESERVATION_WEIGHT_DEFAULT,
    )
    parser.add_argument(
        "--h3_rollout_teacher_magnitude_weight",
        type=float,
        default=1.0,
        help=(
            "how much of the teacher's field LENGTH the rollout term matches, in [0, 1]. 1 (default) matches the "
            "teacher's prediction whole, as before. Below 1 the video half of every supervised sub-step is split in "
            "field space against the frozen empty branch e: the direction term is the residual between the student's "
            "field g' - e rescaled to the teacher's field length and the teacher's field t - e (scale-invariant in the "
            "student's field, so it moves the field's direction and never its length), and the magnitude term "
            "weight * (||g' - e|| - ||t - e||)^2 is added separately. A privileged teacher predicts with less guidance "
            "and its field is shorter than the checkpoint's; matching it whole shortens the student's field while the "
            "floor lengthens it (the two gradients were measured at cosine -0.57). 0 leaves the length to the floor "
            "alone. The split is a REPLACEMENT objective, not a decomposition of the default one: direction plus "
            "weight * length gap is not the whole-prediction MSE, and exactly 1 switches back to the whole match. "
            "Requires --h3_rollout_field_floor above 0. Reports loss/rollout_teacher_magnitude and "
            "h3/rollout_teacher_length_ratio (student field length over the teacher's at the supervised states)"
        ),
    )
    parser.add_argument(
        "--h3_rollout_field_floor",
        type=float,
        default=0.0,
        help=(
            "weight of a LENGTH floor on the guidance field at each supervised rollout state: with the frozen "
            "base's empty-prompt prediction e and prompted prediction g evaluated at the same state, the student's "
            "prompted prediction g' is penalised by weight * relu(1 - ||g' - e|| / ||g - e||)^2, so the "
            "prompted-to-empty gap may not shrink below the checkpoint's but is free to grow and free to turn. The "
            "direction of the field belongs to the concept being learned and is left to the teacher term; only its "
            "length, which belongs to the distillation, is held. The null branch in both fields is the FROZEN one, "
            "so the floor cannot be satisfied by moving the student's own empty branch -- and, by the same token, it "
            "does not bound the gap to that branch: pair it with --h3_guidance_null_anchor_weight, which holds the "
            "student's empty branch at the frozen one, or the floor is only a displacement floor on the prompted "
            "prediction. Costs two no-grad frozen "
            "forwards per supervised sub-step (folded into the fused pass under --h3_rollout_fused_teacher). "
            "Requires --h3_rollout_supervision and a text cache built with --cache_guidance_empty. 0 disables"
        ),
    )
    parser.add_argument(
        "--h3_guidance_scale_sigma_max",
        type=float,
        default=1.0,
        help=(
            "cap on the guidance target's schedule: at a shifted sigma above this value the distillation scale is 1 "
            "and the step trains on the plain data target. The released checkpoints' implied scale runs to 11-16 "
            "above sigma 0.9 where the data are nearly noise. 1.0 (default) applies the schedule everywhere"
        ),
    )
    parser.add_argument(
        "--h3_validation_multipliers",
        type=str,
        default="",
        help=(
            "comma-separated LoRA multipliers (e.g. 0.75,1.25) at which validation repeats its data-state pass and "
            "reports val/m<multiplier>/velocity_err_rel, field, field_cos and drift/prompted_rel: how the adapter "
            "behaves when its strength is turned at inference, the analogue of a guidance-scale sensitivity curve. "
            "The rollout probe is not repeated. Each multiplier costs one more validation pass"
        ),
    )
    parser.add_argument(
        "--h3_adapter_ema_decay",
        type=float,
        default=0.0,
        help=(
            "keep an exponential moving average of the adapter's trainable parameters with this decay, updated after "
            "every optimizer step, and save it beside every checkpoint that is written as <checkpoint stem>-ema.safetensors "
            "(an ordinary adapter file). Damps the step-to-step swing between competing loss terms without changing "
            "what is optimised. 0 (default) keeps no average"
        ),
    )
    parser.add_argument(
        "--h3_validate_ema",
        action="store_true",
        help="run validation on the EMA adapter (--h3_adapter_ema_decay) instead of the live one",
    )
    parser.add_argument(
        "--h3_term_grad_every",
        type=int,
        default=0,
        help=(
            "every N optimizer steps, take each loss term's gradient on the adapter separately (main objective, "
            "null anchor, field floor, rollout anchor, base preservation) and report h3/grad/<term>_norm and the "
            "pairwise h3/grad/cos_<a>_<b>: whether the terms pull the adapter the same way or against each other. "
            "Each term costs one extra backward on those steps and one flattened fp32 copy of the adapter's gradient "
            "held at once. Single-process only and only without block swap (the offloader retires blocks on backward-hook "
            "firings, which a separate per-term backward would trip); skipped with a warning otherwise. 0 (default) disables"
        ),
    )
    parser.add_argument(
        "--h3_adapter_stats_every",
        type=int,
        default=0,
        help=(
            "every N steps report h3/adapter/delta_norm (Frobenius norm of the weight delta over the unsplit Linear LoRA "
            "modules; split and convolutional adapters are not counted) and, with --h3_adapter_ema_decay, "
            "h3/adapter/ema_rel_dist (distance of the live parameters from "
            "their EMA, relative): a direct reading of how far the adapter has moved and how much it swings. "
            "0 (default) disables"
        ),
    )
    parser.add_argument(
        "--h3_train_sigma_bins",
        action="store_true",
        help=(
            "report the data step's video loss under loss/video/bin<k> for the shifted-sigma bin it fell in "
            "(edges 0.5, 0.8, 0.9), so where learning happens along the schedule is visible during training"
        ),
    )
    parser.add_argument(
        "--h3_log_step_telemetry",
        action="store_true",
        help=(
            "report effective video sigma, conditioning mode fractions (t2va/i2va), and caption_dropped per step, "
            "and fail fast on non-finite training loss before backward"
        ),
    )
    parser.add_argument(
        "--no_h3_nan_guard",
        dest="h3_nan_guard",
        action="store_false",
        default=None,
        help=(
            "disable the non-finite loss and fused-gradient guard (enabled by default whenever "
            "--fused_backward_pass or --h3_log_step_telemetry is active)"
        ),
    )
    parser.add_argument(
        "--h3_validation_bare_dataset_config",
        type=str,
        default=None,
        help=(
            "DEBUG. Trigger probe: a second validation dataset over the SAME items as --validation_dataset_config whose "
            "captions lack the trigger word (share the latents with latent_cache_directory and cache only the text). "
            "Every validation runs the field probe on it as well and pairs the items: val/trigger/drift_gain is how much "
            "further the adapter moves the prompted prediction with the trigger than without (as a share of the base's "
            "field), val/trigger/err_gain how much more it improves the fit with the trigger than without "
            "(val/velocity_err_rel without minus with). An adapter that learned the concept scores well above 0 on both; "
            "one that only fitted the corpus scores about 0. val/trigger/leak_share is the adapter's move on the bare "
            "caption projected onto its move with the trigger at the same state (0: the bare prompt got none of the "
            "trigger's update, 1: all of it), val/trigger/leak_cos the cosine between the two moves. Also reports "
            "val/trigger/drift_bare, val/trigger/err_rel_bare and val/trigger/pairs. Needs --h3_validation_field_probe; "
            "LoRA runs only. Doubles the field-probe cost"
        ),
    )
    parser.add_argument(
        "--h3_validation_std",
        action="store_true",
        help=(
            "report the per-clip sample standard deviation beside each pooled validation metric (<key>_std) wherever "
            "at least two clips contributed: the noise floor of that metric"
        ),
    )
    parser.add_argument(
        "--h3_adapter_prompt_only",
        action="store_true",
        help=(
            "run every EMPTY-prompt forward with the adapter switched off, so the student's empty branch is the "
            "frozen checkpoint's by construction. A guidance-distilled checkpoint never evaluates its empty branch at "
            "inference, so nothing is lost there; in training the live-null degeneracy (empty branch chasing the "
            "clip) becomes impossible and --h3_guidance_null_anchor_weight has nothing left to hold, which saves its "
            "two forwards a step. Rejected with the anchor and with --h3_caption_dropout_rate above 0, whose "
            "dropped steps would train nothing"
        ),
    )
    parser.add_argument(
        "--h3_measured_variance_weighting",
        type=str,
        default=None,
        help=(
            "path to a probe_g_curve JSON report; weight every sample's loss by the inverse of the target DISPERSION "
            "PROXY measured at its shifted sigma (raw^2 - g^2 per bucket, per modality; a proxy, not a variance), "
            "normalised to mean 1 over the buckets and capped by --h3_measured_variance_weight_max. A heuristic "
            "sigma reweighting that counts noisy noise levels for less and so changes the objective; composes "
            "multiplicatively with --weighting_scheme"
        ),
    )
    parser.add_argument(
        "--h3_measured_variance_weight_max",
        type=float,
        default=4.0,
        help="cap on a measured inverse-variance weight after normalisation to mean 1 (default 4.0)",
    )
    parser.add_argument(
        "--h3_rollout_stop_min",
        type=float,
        default=0.0,
        help=(
            "lower bound of the rollout stop draw, on the coordinate the draw is made on (unshifted base, or the "
            "shifted video sigma under --h3_rollout_stop_shifted). Without --h3_rollout_stop_shifted both this and "
            "--h3_timestep_focus_max are unshifted base sigmas, and focus_max <= stop_min gives the data term and the "
            "rollout term disjoint noise bands; with it the two live on different coordinates and must be converted "
            "before any such claim. 0 (default) draws the whole range"
        ),
    )
    parser.add_argument(
        "--h3_rollout_prefix",
        choices=("student", "teacher"),
        default="student",
        help=(
            "who walks the no-gradient prefix of the rollout (the --h3_rollout_steps Euler steps from noise) before "
            "the supervised window. 'student' (default) is on-policy: the adapter walks and the teacher is asked at "
            "the states it reaches. 'teacher' walks the prefix with the FROZEN privileged teacher instead, so the "
            "supervised window starts from states the teacher's own trajectory produced and the student refines "
            "them for --h3_rollout_window sub-steps (a hybrid policy: a window of 1 is off-policy anchoring, a "
            "longer window approaches on-policy). Asking the teacher at states the student made from a conditioning "
            "it does not share (a clean keyframe beside content the student invented) hands it a conflicted input; "
            "the teacher prefix avoids that. Same forward count"
        ),
    )
    parser.add_argument(
        "--h3_rollout_null_anchor_weight",
        type=float,
        default=0.0,
        help=(
            "the null anchor at the supervised ROLLOUT states: at each one the student's empty-prompt prediction "
            "(adapter on, gradient) is held to the frozen base's empty prediction there, weighted by this value. The "
            "data-step anchor (--h3_guidance_null_anchor_weight) costs two forwards on every prompted step; this one "
            "costs one graded forward per supervised state on rollout steps only, and the frozen empty arm it needs "
            "is the one --h3_rollout_field_floor already evaluates. Use it with the data-step anchor at 0 to move "
            "the anchor onto the states generation walks, or with both for belt and braces. Requires "
            "--h3_rollout_supervision and --cache_guidance_empty; rejected with --h3_adapter_prompt_only. 0 disables"
        ),
    )
    parser.add_argument(
        "--h3_rollout_field_cap",
        type=float,
        default=0.0,
        help=(
            "upper bound on the field-length ratio the floor scores, as a multiple of the checkpoint's field length; "
            "adds relu(ratio - cap)^2 under the floor's weight so the field is held in a band [1, cap] rather than "
            "only from below. An over-long field shows as burnt colour and contrast, and a length that has been "
            "co-adapted into the weights is not undone by an inference multiplier. Under "
            "--h3_rollout_field_floor_direction teacher the ratio is the signed projection onto the teacher's direction, "
            "and the cap bounds that projection rather than the field's total length. Requires --h3_rollout_field_floor "
            "above 0 and a value above 1. 0 (default) disables the cap"
        ),
    )
    parser.add_argument(
        "--h3_rollout_field_floor_direction",
        choices=("self", "teacher"),
        default="self",
        help=(
            "which direction the field floor measures the student's field along. 'self' (default) floors the plain "
            "length ||g' - e||, whose gradient lengthens the field along the student's OWN current direction -- "
            "which at a sampler state has usually drifted, so the floor lengthens the error. 'teacher' floors the "
            "PROJECTION of the student's field onto the direction of the privileged teacher's field at the same "
            "state, <g' - e, t> / ||t|| against ||g - e|| with t = teacher - e: lengthening along a wrong direction "
            "earns nothing, and the gradient pulls toward the teacher's direction, so the floor lengthens and turns "
            "the field at once. No extra forward: the teacher is already evaluated at that state"
        ),
    )
    parser.add_argument(
        "--h3_rollout_field_floor_sigma_max",
        type=float,
        default=1.0,
        help=(
            "apply the field floor only at supervised states whose SHIFTED video sigma is at most this value; "
            "sub-steps above it are left out of the floor's mean. The checkpoint's implied guidance scale runs to "
            "11-16 above sigma 0.9 where the data are nearly noise, and a floor there pushes into noise. 1.0 (default) "
            "applies it everywhere"
        ),
    )
    parser.add_argument(
        "--h3_rollout_field_floor_sigma_min",
        type=float,
        default=0.0,
        help=(
            "apply the field floor only at supervised states whose SHIFTED video sigma is at least this value; "
            "sub-steps below it are left out of the floor's mean. The base's field is nearly zero below sigma 0.5, "
            "so a floor there is a ratio of two small numbers. Must lie below --h3_rollout_field_floor_sigma_max. "
            "0 (default) applies it everywhere"
        ),
    )
    parser.add_argument(
        "--h3_guidance_null_anchor_weight_end",
        type=float,
        default=None,
        help=(
            "DEBUG. Ramp the data-step null anchor's weight linearly from --h3_guidance_null_anchor_weight at step 0 "
            "to this value at --max_train_steps (constant after). A strong anchor early holds the empty branch while "
            "training is noisiest; a weaker one late lets a weakly conditioned concept (a trigger word) settle. "
            "Reports h3/null_anchor_weight. Needs the start weight above 0; the rollout-state anchor is not ramped"
        ),
    )
    parser.add_argument(
        "--h3_guidance_null_anchor_weight",
        type=float,
        default=0.0,
        help=(
            "DEBUG. Penalise movement of the EMPTY-prompt prediction away from the base checkpoint's, weighted by "
            "this value, while leaving the prompted prediction free. Unlike "
            "--h3_base_preservation_loss_weight it does not constrain the prompted branch, so it does not fight the "
            "data term directly; it constrains a degree of freedom that learning a concept does not need. Measured "
            "on one corpus pair, at matched amounts of learning, it left the PROMPTED prediction about 0.03 closer "
            "to the checkpoint's on val/drift/prompted_rel, and won a six-pair blind render comparison 6-0 against "
            "ordinary training. Read val/drift/prompted_rel to judge it: val/field and its relatives are built on "
            "the prompted-minus-empty difference, which this term directly holds, so they flatter it. Costs one "
            "extra grad forward and one no-grad forward, about 1.8x a step, and reaches a given fit in more steps. "
            "Skipped on caption-dropout steps. One seed, small corpora; treat as experimental. 0 disables"
        ),
    )
    parser.add_argument(
        "--h3_guidance_null_anchor_probability",
        type=float,
        default=1.0,
        help=(
            "evaluate the null anchor on this synchronized random fraction of prompted steps and divide the active "
            "term by it, so the expected gradient is the dense anchor's at a fraction of its two forwards a step "
            "(1.8x -> 1 + 0.8p). Its own random stream, like the other sparse branches. 1 (default) anchors every step"
        ),
    )
    parser.add_argument(
        "--h3_guidance_null_anchor_sigma_min",
        type=float,
        default=0.0,
        help=(
            "evaluate the null anchor only on prompted steps whose SHIFTED video sigma is at least this value; below "
            "it the two anchor forwards are skipped and the term is zero. The anchor is one forward per step, so the "
            "gate reads one number: the batch mean, and under --h3_frame_sigma_jitter the mean over frames as well, "
            "while the guidance schedule stays per-frame. The base's "
            "guidance field is a high-sigma object (its length against the empty prediction is about 0.05 of the "
            "prediction below sigma 0.5 and 0.7 above 0.9), so at low sigma the anchor pins the prompted branch as "
            "much as the empty one. Not a sparse estimator: nothing is rescaled. Reported as h3/null_anchor_active. "
            "0 (default) anchors at every sigma"
        ),
    )
    parser.add_argument(
        "--h3_null_anchor_shared_draws",
        action="store_true",
        help=(
            "replay the anchored empty-prompt student's entry RNG for the frozen null-anchor reference, so the pair "
            "describes one conditioning-noise sample like the rollout pairs do instead of the reference drawing the "
            "continuation of the student's stream; no effect without an active --h3_guidance_null_anchor_weight, and "
            "unused while --h3_null_anchor_reuse_empty supplies the reference"
        ),
    )
    parser.add_argument(
        "--h3_null_anchor_reuse_empty",
        action="store_true",
        help=(
            "SPEED. When the guidance distillation already evaluated the frozen base's empty-prompt prediction this "
            "step (--h3_guidance_distillation_scale with --h3_guidance_null_source frozen), reuse that tensor as the "
            "null anchor's frozen reference instead of running a second identical forward -- one less transformer "
            "pass on every anchored prompted step. The reference then shares the guidance branch's conditioning-noise "
            "draw rather than drawing its own; both are samples of the same 0.001-sigma conditioning distribution, "
            "and the anchored student's draw is independent of either. No effect without guidance distillation, a "
            "frozen null source, or an active anchor"
        ),
    )
    parser.add_argument(
        "--h3_field_preservation_weight",
        type=float,
        default=0.0,
        help=(
            "penalty on drift of the adapted prompt-to-empty prediction field from the frozen base field; "
            "both adapted branches carry gradient and the feature requires empty conditioning caches"
        ),
    )
    parser.add_argument(
        "--h3_field_preservation_steps",
        type=int,
        default=0,
        help="apply field preservation for this many optimizer steps; 0 applies it throughout",
    )
    parser.add_argument(
        "--h3_cfg_consistency_weight",
        type=float,
        default=0.0,
        help=(
            "opt-in reverse-distillation CFG-consistency term with a trainable empty branch: "
            "minimizes ||(A(empty) + s(sigma)*(A(prompt)-A(empty)) - g_base(prompt)) / s(sigma)||^2; "
            "requires --cache_guidance_empty. 0 disables"
        ),
    )
    parser.add_argument(
        "--h3_cfg_consistency_fm_weight",
        type=float,
        default=1.0,
        help=(
            "multiplier applied to the primary flow-matching loss on steps where CFG-consistency is active "
            "(default 1.0 = unchanged; 0.0 runs pure CFG-consistency without FM loss)"
        ),
    )
    parser.add_argument(
        "--h3_cfg_consistency_probability",
        type=float,
        default=1.0,
        help="probability in (0, 1] of evaluating CFG-consistency on a prompted step (loss is divided by probability)",
    )
    parser.add_argument(
        "--h3_cfg_consistency_video_scale",
        type=str,
        default="1.07,2.09,3.31,3.59",
        help="comma-separated video CFG scale s_v(base_sigma) across equal-width base-sigma bins",
    )
    parser.add_argument(
        "--h3_cfg_consistency_audio_scale",
        type=str,
        default="1.16,1.69,2.04,2.07",
        help="comma-separated audio CFG scale s_a(base_sigma) across equal-width base-sigma bins",
    )
    parser.add_argument(
        "--h3_cfg_consistency_staged",
        action="store_true",
        help="stage the empty-branch backward before the prompted forward to avoid holding two live autograd graphs in VRAM",
    )
    parser.add_argument(
        "--h3_cfg_consistency_detach_empty",
        action="store_true",
        help=(
            "stop gradients through the adapted empty branch in CFG-consistency so only the prompted branch "
            "receives CFG-consistency gradients (runs empty under torch.no_grad and skips staged empty backward)"
        ),
    )
    parser.add_argument(
        "--h3_cfg_consistency_target",
        type=str,
        choices=["base_prompt", "velocity"],
        default="base_prompt",
        help=(
            "target for CFG-consistency: 'base_prompt' (default) matches frozen base g_base(prompt); "
            "'velocity' runs Inverted-CFG flow matching against ground-truth velocity v_gt with no frozen teacher forward"
        ),
    )
    parser.add_argument(
        "--h3_cfg_consistency_normalize",
        type=str,
        choices=["inv_s", "none"],
        default="inv_s",
        help=(
            "scaling applied to the CFG-consistency residual: 'inv_s' (default) divides by s(sigma); "
            "'none' uses the unnormalized residual (1-s)*A(empty) + s*A(prompt) - target"
        ),
    )
    parser.add_argument(
        "--h3_cfg_consistency_empty_fm_weight",
        type=float,
        default=0.0,
        help=(
            "opt-in same-step empty-branch velocity FM weight added on top of Inverted-CFG FM "
            "using the already-computed adapted empty prediction: w_u * ||(A(empty) - v_gt) / denom||^2 "
            "(requires --h3_cfg_consistency_target velocity and non-detached empty; 0 disables)"
        ),
    )
    parser.add_argument(
        "--h3_token_refiner_lr_scale",
        type=float,
        default=1.0,
        help="opt-in learning-rate multiplier for trainable token_refiner adapter parameter groups (default 1.0 = unchanged)",
    )
    parser.add_argument(
        "--h3_lora_lr_multipliers",
        type=str,
        default="",
        help=(
            "opt-in comma- or semicolon-separated regex=multiplier rules applied to trainable LoRA module names "
            "(each rule must match >=1 module, modules may match at most 1 rule, unmatched modules keep 1.0x; "
            "mutually exclusive with --h3_token_refiner_lr_scale != 1.0)"
        ),
    )
    parser.add_argument(
        "--h3_projection_scale",
        type=float,
        default=None,
        help=(
            "replace the prompted-step data target with the frozen base prompt plus SCALE times the data increment "
            "projected perpendicular to the frozen base guidance field; projection is per sample and modality over "
            "the supervised elements and requires empty conditioning caches. Omit to disable"
        ),
    )
    parser.add_argument(
        "--h3_reamplify_scale",
        type=str,
        default=None,
        help=(
            "replace post-warmup data targets with a frozen adapter snapshot's prompt-to-empty field multiplied by "
            "one explicit factor or comma-separated equal-width base-sigma-bin factors; every factor must exceed 1"
        ),
    )
    parser.add_argument(
        "--h3_reamplify_after",
        type=int,
        default=0,
        help="completed optimizer steps before freezing this run's adapter as the reamplification snapshot",
    )
    parser.add_argument(
        "--h3_reamplify_probability",
        type=float,
        default=1.0,
        help="post-warmup share of steps using the reamplified target; other steps keep the ordinary data objective",
    )
    parser.add_argument(
        "--h3_base_preservation_loss_weight",
        type=float,
        default=0.0,
        help=(
            "optional frozen-base prediction-preservation loss weight; adds one no-grad transformer forward on each "
            "batch selected by --h3_base_preservation_probability"
        ),
    )
    parser.add_argument(
        "--h3_base_preservation_probability",
        type=float,
        default=1.0,
        help=(
            "probability of evaluating the frozen-base preservation branch on a batch; active losses are divided by "
            "this probability to preserve the expected gradient, and the draw is synchronized across distributed ranks"
        ),
    )
    parser.add_argument(
        "--h3_audio_preservation_loss_weight",
        type=float,
        default=0.0,
        help=(
            "optional data-free [text | audio] frozen-base preservation loss weight for image-only or silent training; "
            "penalizes drift of the adapter's audio velocity prediction from the frozen base on a synthetic audio window "
            "fused with the primary forward (or in a separate fused pass after rollout/fused-teacher steps). 0 disables it"
        ),
    )
    parser.add_argument(
        "--h3_audio_preservation_probability",
        type=float,
        default=1.0,
        help=(
            "probability of evaluating the audio preservation arm on a batch, synchronized across distributed ranks; "
            "active losses are divided by this probability to preserve the expected gradient"
        ),
    )
    parser.add_argument(
        "--h3_audio_preservation_frames",
        type=int,
        default=56,
        help=(
            "valid H3 17k+5 frame count sizing the synthetic audio window through "
            "temporal_shape(frames).audio_latent_frames (56 gives 93 audio latents)"
        ),
    )
    parser.add_argument(
        "--h3_sparse_teacher_loss_weight",
        type=float,
        default=0.0,
        help=(
            "optional sparse-compensation objective weight; matches a frozen dense reference-attention prediction "
            "before the sparse trainable pass and adds one no-grad transformer forward per batch"
        ),
    )
    parser.add_argument(
        "--h3_sparse_teacher_only",
        action="store_true",
        help="optimize only the sparse-compensation objective and exclude the ordinary flow loss",
    )
    parser.add_argument(
        "--h3_sparse_teacher_eval_only",
        action="store_true",
        help="measure sparse compensation without backward, optimizer, scheduler, EMA, or max-norm updates",
    )
    parser.add_argument(
        "--h3_sparse_teacher_budgets",
        type=str,
        default="",
        help="optional comma-separated exact-block budgets cycled by global step",
    )
    parser.add_argument(
        "--h3_sparse_teacher_budget_offset",
        type=int,
        default=0,
        help="non-negative offset added to global step when selecting a sparse-teacher budget",
    )
    parser.add_argument(
        "--h3_dop_loss_weight",
        type=float,
        default=0.0,
        help="optional Differential Output Preservation weight under trigger-free cached conditioning",
    )
    parser.add_argument(
        "--h3_dop_probability",
        type=float,
        default=1.0,
        help="probability of a DOP step; active loss is divided by this value",
    )
    parser.add_argument("--h3_dop_trigger", type=str, default="", help="trigger used to identify the matching DOP cache")
    parser.add_argument("--h3_dop_class_prompt", type=str, default="", help="class phrase used to identify the matching DOP cache")
    parser.add_argument(
        "--h3_dop_caption_mode",
        type=str,
        default="class",
        choices=["class", "bare"],
        help="DOP caption mode the text cache was written with: class (trigger replaced by the class prompt) or bare (trigger removed)",
    )
    parser.add_argument(
        "--h3_two_teacher_weights",
        type=str,
        default=None,
        help=(
            "LoRA of the concept teacher for two-teacher distillation: a frozen second adapter, live only on the "
            "teacher's own forward. Needs --h3_two_teacher_loss_weight above 0"
        ),
    )
    parser.add_argument(
        "--h3_two_teacher_multiplier",
        type=float,
        default=1.0,
        help="strength of --h3_two_teacher_weights on its forward (default 1.0)",
    )
    parser.add_argument(
        "--h3_two_teacher_loss_weight",
        type=float,
        default=0.0,
        help=(
            "two-teacher distillation: at each supervised state the student is matched to the concept teacher under "
            "the trigger and to the frozen base under the trigger-free presentation. Off at 0"
        ),
    )
    parser.add_argument(
        "--h3_two_teacher_bare_weight",
        type=float,
        default=1.0,
        help="relative weight of the trigger-free arm against the triggered one (default 1.0)",
    )
    parser.add_argument(
        "--h3_two_teacher_data_weight",
        type=float,
        default=0.0,
        help=(
            "multiplier on the ordinary data objective while two-teacher distillation is on; 0 (default) trains on "
            "the two teachers alone"
        ),
    )
    parser.add_argument(
        "--h3_two_teacher_snapshot_step",
        type=int,
        default=0,
        help=(
            "fold the two-run recipe into one: train the concept with the ordinary objective for this many steps, "
            "then freeze the adapter in memory as the two-teacher teacher and switch to the routing objective for the "
            "rest of the run (0 = off, use --h3_two_teacher_weights instead)"
        ),
    )
    parser.add_argument(
        "--h3_two_teacher_sigma_min",
        type=float,
        default=0.0,
        help="distil only on steps whose shifted video sigma is at least this value (0 = every step)",
    )
    parser.add_argument(
        "--h3_dop_sigma_min",
        type=float,
        default=0.0,
        help="evaluate DOP only on steps whose shifted video sigma is at least this value (0 = every step); not rescaled",
    )
    parser.add_argument(
        "--h3_frozen_nvfp4",
        action="store_true",
        help="experimental frozen NVFP4 block weights for H2D-only whole-block LoRA streaming",
    )
    parser.add_argument(
        "--crepa",
        nargs="*",
        metavar="KEY=VALUE",
        default=None,
        help=(
            "enable temporal representation alignment; optional values: student_block=16 teacher_block=33 "
            "weight=0.05 tau=1 neighbors=2 schedule=constant warmup_steps=0 max_steps=0 normalize=true "
            "cutoff_step=0 similarity_ema_decay=0.99 threshold_mode=permanent"
        ),
    )
    parser.add_argument(
        "--int8_convrot_base",
        action="store_true",
        help="load the pruned Comfy INT8 ConvRot transformer for LoRA training",
    )
    parser.add_argument(
        "--h3_convrot_int8",
        action="store_true",
        help=(
            "quantize the released BF16 transformer to ConvRot INT8 as it loads, rather than reading a checkpoint "
            "that was quantized offline. Because the quantization happens after the weight transforms, it composes "
            "with --h3_adaln_rank and so quantizes a reduced AdaLN instead of the full-width projections the "
            "published pruned checkpoints carry"
        ),
    )
    parser.add_argument(
        "--h3_convrot_int8_bwd",
        choices=("bf16", "int8"),
        default="bf16",
        help="precision of the ConvRot backward pass; int8 is faster and coarser",
    )
    parser.add_argument(
        "--h3_convrot_int8_fwd",
        choices=("int8", "bf16"),
        default="int8",
        help=(
            "how the ConvRot forward evaluates its matmul. 'int8' rotates the activations and runs the fused "
            "INT8 kernel; 'bf16' undoes the rotation on the weight instead and hands the vendor GEMM an ordinary "
            "matrix. The stored weights and the arithmetic result are the same either way, so this trades "
            "quantized compute for a better-tuned kernel and is worth measuring on GPUs with fast BF16"
        ),
    )
    parser.add_argument(
        "--h3_convrot_int8_fused_bf16_dequant",
        action="store_true",
        help=(
            "fuse INT8 weight conversion and row scaling in BF16 input-gradient computation; requires "
            "--h3_convrot_int8 with INT8 forward and BF16 backward, and falls back for unsupported tensors"
        ),
    )
    parser.add_argument(
        "--h3_lora_fused_bf16",
        action="store_true",
        help=(
            "fold the LoRA delta add into the base Linear's cuBLAS GEMM epilogue (addmm) on bf16 layers; "
            "falls back to the unfused path for dropout/split_dims/bias/quantized or non-bf16 modules and "
            "inside torch.compile regions"
        ),
    )
    parser.add_argument(
        "--h3_lora_owned_2d",
        action="store_true",
        help=(
            "use an owned 2-D up-projection output for eligible unit-scale standard LoRA; "
            "supports fresh and weight-restored adapters and falls back on unsupported calls"
        ),
    )
    parser.add_argument(
        "--h3_lora_triton_up_add",
        action="store_true",
        help=(
            "fuse BF16 LoRA up-projection and residual addition (org + (lx @ B^T) * scale) in a "
            "compile-safe Triton kernel; works with --compile, --h3_frozen_nvfp4, and FP32 adapter "
            "weights under BF16 autocast, falling back on unsupported layouts or hooks"
        ),
    )
    parser.add_argument(
        "--h3_convrot_int8_lora_fused",
        action="store_true",
        help=(
            "fuse the LoRA-up projection into the ConvRot INT8 dequantization epilogue; requires online or "
            "pre-quantized ConvRot INT8 weights with INT8 forward and backward, and automatically falls back for "
            "LoRA dropout or split dimensions"
        ),
    )
    parser.add_argument(
        "--h3_fp8_scaled_mm",
        action="store_true",
        help=(
            "compute FP8-base Linear forwards on the FP8 tensor cores via torch._scaled_mm with per-tensor "
            "scales and dynamic input quantization, instead of dequantizing weights to bf16. Requires "
            "--fp8_base and --h3_fp8_quantization_mode tensor"
        ),
    )
    parser.add_argument(
        "--h3_fp8_quantization_mode",
        choices=("block", "channel", "tensor"),
        default="block",
        help=(
            "granularity of the scale that accompanies each FP8 weight. Block is the finest and the default; the "
            "measured difference between them is small because FP8 error is dominated by the mantissa rather than "
            "the scale"
        ),
    )
    parser.add_argument(
        "--h3_adaln_rank",
        type=int,
        default=None,
        help=(
            "reduce the AdaLN timestep projection to this rank while loading, removing about 13B full-width "
            "parameters at rank 16; reduced projections and the frozen timestep table stay in FP32"
        ),
    )
    parser.add_argument(
        "--h3_fused_qk_norm_rope",
        dest="h3_fused_qk_norm_rope",
        action="store_true",
        default=None,
        help=(
            "use the Triton kernel that fuses H3 per-head Q/K RMSNorm with split RoPE; "
            "on by default when Triton is available, and unsupported shapes and torch.compile "
            "automatically use the eager/Inductor path"
        ),
    )
    parser.add_argument(
        "--no_h3_fused_qk_norm_rope",
        dest="h3_fused_qk_norm_rope",
        action="store_false",
        help="disable the fused Triton Q/K RMSNorm+RoPE kernel and always use the eager path",
    )
    parser.add_argument(
        "--h3_fused_indexed_adaln",
        dest="h3_fused_indexed_adaln",
        action="store_true",
        default=None,
        help=(
            "use the Triton kernel that fuses each main-block RMSNorm with token-indexed AdaLN shift/scale; "
            "on by default when Triton is available, frozen LoRA bases use the fused forward/backward path and "
            "unsupported cases fall back safely"
        ),
    )
    parser.add_argument(
        "--no_h3_fused_indexed_adaln",
        dest="h3_fused_indexed_adaln",
        action="store_false",
        help="disable the fused Triton RMSNorm+AdaLN kernel and always use the eager path",
    )
    parser.add_argument(
        "--fused_backward_pass",
        action="store_true",
        help="step and free each parameter's gradient inside the backward pass; requires --optimizer_type Adafactor and --max_grad_norm 0",
    )
    parser.add_argument(
        "--adafactor_triton",
        action="store_true",
        help="use the Triton 2D BF16 Adafactor fast path; requires --fused_backward_pass and manual-LR optimizer args",
    )
    parser.add_argument(
        "--h3_fused_swiglu",
        dest="h3_fused_swiglu",
        action="store_true",
        default=None,
        help=(
            "use the Triton kernel for the SwiGLU activation in H3 main and token-refiner feed-forward layers; "
            "on by default when Triton is available, unsupported cases fall back safely and compiled blocks use "
            "their Inductor path"
        ),
    )
    parser.add_argument(
        "--h3_quartet2_ffn",
        action="store_true",
        help=(
            "experimental BF16 full-fine-tuning main-block FFN projections; requires a separately supplied "
            "compatible native Quartet-II/FlashInfer cuDNN NVFP4 build and supported GPU"
        ),
    )
    parser.add_argument(
        "--h3_quartet2_backward",
        choices=("nvfp4",),
        default="nvfp4",
        help="native Quartet-II backward precision",
    )
    parser.add_argument(
        "--h3_quartet2_bf16_tail",
        type=int,
        default=0,
        metavar="N",
        help="use BF16 FFNs for the last N main blocks with --h3_quartet2_ffn",
    )
    parser.add_argument(
        "--no_h3_fused_swiglu",
        dest="h3_fused_swiglu",
        action="store_false",
        help="disable the fused Triton SwiGLU kernel and always use the eager silu*gate pair",
    )
    parser.add_argument(
        "--h3_fused_elementwise",
        action="store_true",
        help=(
            "apply the AdaLN modulation, the gated residual adds and a LoRA delta add whose factor is not a power of two "
            "as single addcmul / add(alpha=) kernels: the product stays in the fp32 accumulator and is rounded once, so "
            "results differ from the default two-kernel form by bf16 rounding (typically the last bit); saves about a "
            "third of the elementwise memory traffic of a block in eager mode"
        ),
    )
    parser.add_argument(
        "--h3_compile_attention",
        choices=("inline", "auto", "opaque"),
        default="inline",
        help=(
            "with --compile, how the attention kernel call is presented to Dynamo. 'inline' (default) traces it, which "
            "is the partitioning every existing --compile run has; 'opaque' hides it behind torch.compiler.disable so a "
            "block compiles to exactly one graph before and one after the kernel (for FlashAttention bindings Dynamo "
            "cannot trace, whose internal graph break otherwise cascades into unfusable fragments); 'auto' is opaque for "
            "--flash_attn/--flash3 and inline for --sdpa and under --compile_fullgraph, which forbids any break. "
            "Opt in after checking the compile log for graph breaks inside the attention call"
        ),
    )
    parser.add_argument(
        "--h3_swiglu_chunk_rows",
        type=int,
        default=0,
        help=(
            "split each H3 main-block feed-forward operation into at most this many sequence rows to reduce peak VRAM; "
            "0 disables chunking"
        ),
    )
    parser.add_argument(
        "--h3_gradient_checkpointing_blocks",
        type=int,
        default=None,
        help=(
            "checkpoint only the last N of H3's 50 main blocks; default checkpoints all blocks. "
            "Lower values trade more VRAM for less recomputation and require resident eager blocks"
        ),
    )
    parser.add_argument(
        "--h3_sparse_router",
        type=Path,
        default=None,
        help="frozen learned reference-attention router checkpoint used only during Ref2VA concept training",
    )
    parser.add_argument(
        "--h3_sparse_exact_blocks",
        type=int,
        default=64,
        help="number of exact 128-row visual-reference blocks retained per query block and head",
    )
    parser.add_argument("--h3_sparse_temporal_radius", type=int, default=2)
    parser.add_argument(
        "--h3_sparse_data_path",
        choices=("packed", "mapped_int64"),
        default="packed",
        help="sparse QKV data layout; packed uses contiguous head-major buffers and mapped_int64 maps logical rows",
    )
    parser.add_argument(
        "--h3_gradient_checkpointing_swapped",
        action="store_true",
        help=(
            "checkpoint exactly the blocks block-swap streams and leave the resident blocks eager, skipping "
            "their recomputation; requires --gradient_checkpointing and --blocks_to_swap and cannot be combined "
            "with --h3_gradient_checkpointing_blocks"
        ),
    )
    parser.add_argument(
        "--h3_attention_cache_blocks",
        type=int,
        default=0,
        help="experimental: save native flash SDPA output/LSE for the first N checkpointed main blocks; "
        "supports trainable ring and compile with graph breaks; requires --sdpa and gradient checkpointing; "
        "no masks, SAC, CPU activation offload, autotune, sparse attention or compile_fullgraph; zero disables",
    )
    parser.add_argument(
        "--h3_linear_cache_blocks",
        type=int,
        default=0,
        help="experimental (BF16 full fine-tuning): asynchronously offload selected main-block linear outputs "
        "to reusable pinned CPU slabs during forward and prefetch them one block ahead in backward to skip "
        "recompute GEMMs for the first N checkpointed main blocks; zero disables",
    )
    parser.add_argument(
        "--h3_linear_cache_mode",
        choices=("out_fc2", "fc1", "ffn_out", "all"),
        default="ffn_out",
        help="which main-block linear outputs --h3_linear_cache_blocks offloads to pinned CPU slabs: "
        "'out_fc2' (out_proj+fc2), 'fc1' (fc1), 'ffn_out' (out_proj+fc1+fc2, default), or 'all' (qkv+out+fc1+fc2)",
    )
    parser.add_argument(
        "--h3_linear_cache_max_ram_gib",
        type=float,
        default=0.0,
        help="optional per-step host RAM cap in GiB for --h3_linear_cache_blocks (0 = unlimited); "
        "blocks beyond the cap gracefully fall back to standard recomputation",
    )
    parser.add_argument(
        "--h3_checkpoint_keep",
        choices=("none", "attention", "qkv", "adaln", "mlp"),
        default="none",
        help=(
            "what block gradient checkpointing keeps instead of recomputing: 'attention' keeps each block's fused "
            "attention output so the recompute skips the attention forward; 'qkv' also keeps the base QKV projection "
            "output; 'adaln' additionally keeps each block's AdaLN modulation output; 'mlp' additionally keeps "
            "each block's SwiGLU input projection output, the largest single activation in the block. Costs one (or four, "
            "or the mlp rows-by-2x-ffn tensor) "
            "activations per checkpointed block and needs a fused attention "
            "kernel (SDPA flash/cuDNN/efficient or registered flash-attn ops); a batch that falls back to SDPA's math "
            "backend stops with an error. Requires --gradient_checkpointing; incompatible with "
            "--gradient_checkpointing_cpu_offload, --compile, --h3_int8_attention train, block-sparse attention, "
            "--block_swap_granularity layer and, for 'qkv', 'adaln' or 'mlp', --h3_convrot_int8_lora_fused"
        ),
    )
    parser.add_argument(
        "--h3_gradient_checkpointing_cpu_offload_pin_memory",
        action="store_true",
        help=(
            "pin H3 CPU-offloaded checkpoint activations for faster transfers; requires substantial non-pageable host RAM "
            "and --gradient_checkpointing --gradient_checkpointing_cpu_offload"
        ),
    )
    parser.add_argument(
        "--h3_reusable_activation_offload",
        action="store_true",
        help=(
            "reuse pinned CPU buffers for checkpoint activations and prefetch them in reverse block order; "
            "requires --gradient_checkpointing --gradient_checkpointing_cpu_offload"
        ),
    )
    parser.add_argument(
        "--h3_activation_offload_growth_mib",
        type=int,
        choices=(0, 4, 8),
        default=0,
        help="round reusable activation buffer capacity to 4 or 8 MiB instead of powers of two; 0 keeps the default",
    )
    parser.add_argument(
        "--gradient_checkpointing_cpu_offload_dtype",
        choices=("none", "fp8_e4m3"),
        default="none",
        help=(
            "wire dtype for CPU-offloaded checkpoint activations; 'fp8_e4m3' halves PCIe traffic and pinned host memory "
            "for bf16/fp16 activations at the cost of a slightly lossy recomputation. Requires "
            "--gradient_checkpointing --gradient_checkpointing_cpu_offload --h3_reusable_activation_offload"
        ),
    )
    parser.add_argument(
        "--h3_block_sparse_kv_fraction",
        type=float,
        default=0.0,
        help=(
            "share of key blocks each query block attends to; 0 disables block-sparse attention "
            "and 1.0 keeps every block, which reproduces dense attention"
        ),
    )
    parser.add_argument(
        "--h3_block_sparse_threshold",
        type=float,
        default=0.0,
        help=(
            "keep the highest scoring key blocks until they hold this share of the score mass, "
            "instead of a fixed count; takes precedence over --h3_block_sparse_kv_fraction"
        ),
    )
    parser.add_argument(
        "--h3_miowtion_predictor",
        type=str,
        default=None,
        help=(
            "Miowtion Veda predictor bundle (.safetensors) for learned block selection; requires "
            "--h3_block_sparse_kv_fraction above 0 and uses the geometry-specific tile plans embedded in the bundle"
        ),
    )
    parser.add_argument(
        "--h3_block_sparse_start_block",
        type=int,
        default=0,
        help="index of the first transformer block to run block-sparse; earlier blocks stay dense",
    )
    parser.add_argument(
        "--h3_block_sparse_block_shape",
        type=str,
        default=None,
        help=(
            "lattice tile for block-sparse selection as frames,height,width whose product is the block size "
            "(128), e.g. 1,8,16; text, audio, and reference rows stay dense"
        ),
    )
    parser.add_argument(
        "--h3_int8_attention",
        choices=("off", "aux", "train"),
        default="off",
        help=(
            "experimental H3-owned INT8 attention: 'aux' applies it only to guidance/base-preservation teacher "
            "forwards, while 'train' also uses its optimized backward for the trainable forward; default 'off' "
            "leaves the selected SDPA/FlashAttention backend unchanged"
        ),
    )
    parser.add_argument(
        "--h3_shift_video",
        type=float,
        default=VIDEO_FLOW_SHIFT,
        help="exponential flow shift for the target video stream (H3 released schedule: 12.0)",
    )
    parser.add_argument(
        "--h3_shift_audio",
        type=float,
        default=AUDIO_FLOW_SHIFT,
        help="exponential flow shift for the target audio stream (H3 released schedule: 3.0)",
    )
    parser.add_argument(
        "--h3_sigma_sqrt_max_weight",
        type=float,
        default=10.0,
        help="maximum inverse-square loss weight used by --weighting_scheme sigma_sqrt (default: 10.0)",
    )
    parser.set_defaults(
        network_module="networks.lora_minimax_h3",
        mixed_precision="bf16",
        # --timestep_sampling selects only the shape of the unshifted
        # coordinate; H3's per-modality shifts are applied on top of it. A
        # uniform base keeps usable sampling density at low sigma once the
        # video shift is applied.
        timestep_sampling="uniform",
        discrete_flow_shift=1.0,
        vae_dtype="float32",
    )
    return parser


def create_parser() -> argparse.ArgumentParser:
    return setup_parser(setup_parser_common())


def main(argv: Sequence[str] | None = None) -> None:
    parser = create_parser()
    args = parser.parse_args(argv)
    args = read_config_from_file(args, parser, argv)
    args.dit_dtype = None
    trainer = MiniMaxH3NetworkTrainer()
    trainer.train(args)


if __name__ == "__main__":
    main()
