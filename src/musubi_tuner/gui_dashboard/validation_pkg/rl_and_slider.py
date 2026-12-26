from __future__ import annotations

import math
from typing import Any

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig

from .common import (
    _build_report,
    _has_text,
    _has_training_checkpoint,
    _has_training_gemma_source,
    _make_issue,
    _parse_reward_spec_for_validation,
    _resolve_project_path,
    _split_cli_args,
)
from .h3_dataset import _h3_owned_2d_sds_conflict


def _reward_routes(weights: dict[str, float]) -> dict[str, str]:
    """Map each selected reward name to its declared route (video|audio|sync)."""
    try:
        from musubi_tuner.ltx2_rewards import get_reward_cls
    except Exception:  # pragma: no cover - registry import should always succeed
        return {}
    routes: dict[str, str] = {}
    for name in weights:
        try:
            routes[name] = getattr(get_reward_cls(name), "route", "")
        except Exception:
            routes[name] = ""
    return routes


def validate_rl_config(config: ProjectConfig, phase: str | None = None) -> dict[str, Any]:
    """Validate the NFT/GRPO RL post-training config before launch.

    ``phase`` ("cache_rollouts" | "train_rl") selects which phase's path requirements to check;
    when omitted it falls back to ``config.rl.phase``. The dashboard passes it per process type so
    the Phase A and Phase B forms each validate their own phase independently.
    """
    rl = config.rl
    t = config.training
    rl_loss = getattr(rl, "rl_loss", "nft") or "nft"
    effective_phase = phase or rl.phase
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not _has_training_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="rl",
            )
        )

    # Phase A may start from either an existing LoRA or a fresh adapter. Offline Phase B is stricter:
    # it must load the exact `old` snapshot that generated the cache, or the snapshot hash invariant
    # will fail before training.
    if effective_phase == "train_rl" and not rl.online and rl_loss != "refl" and not _has_text(t.network_weights):
        errors.append(
            _make_issue(
                "error",
                "training.network_weights",
                "Offline Phase B requires Network Weights to point at the Phase A `old` snapshot "
                "(the cache snapshot hash must match before training starts).",
                label="Network Weights",
                page="rl",
            )
        )
    elif effective_phase == "cache_rollouts" and not _has_text(t.network_weights):
        warnings.append(
            _make_issue(
                "warning",
                "training.network_weights",
                "Phase A will start from a fresh LoRA because Network Weights is empty. Set Save `old` "
                "Snapshot, then load that snapshot as Network Weights for Phase B.",
                label="Network Weights",
                page="rl",
            )
        )

    # Reward spec must be parseable and reference only registered rewards (incl. plugins).
    weights, reward_error = _parse_reward_spec_for_validation(rl.reward_fn, getattr(rl, "reward_plugins", ""))
    if reward_error is not None:
        errors.append(
            _make_issue(
                "error",
                "rl.reward_fn",
                f"Reward spec is invalid: {reward_error}",
                label="Reward Function",
                page="rl",
            )
        )
    elif not weights:
        errors.append(
            _make_issue(
                "error",
                "rl.reward_fn",
                "Reward spec must select at least one reward (e.g. 'hpsv3:1.0').",
                label="Reward Function",
                page="rl",
            )
        )
    else:
        # Branch-aware: audio/sync rewards need an audio-enabled (AV) transformer to route their
        # advantage to the audio branch.
        routes = _reward_routes(weights)
        needs_audio = {name for name, route in routes.items() if route in {"audio", "sync"}}
        if needs_audio and t.ltx2_mode == "video":
            errors.append(
                _make_issue(
                    "error",
                    "rl.reward_fn",
                    f"Reward(s) {sorted(needs_audio)} route to the audio/sync branch and require LTX2 Mode = av "
                    "(or audio). The narrow video-only RL path supports video-route rewards only.",
                    label="Reward Function",
                    page="rl",
                )
            )

    # refl (differentiable-reward backprop) is online-only and every reward must be differentiable.
    if rl_loss == "refl":
        if not _has_text(rl.rl_prompts):
            errors.append(
                _make_issue(
                    "error",
                    "rl.rl_prompts",
                    "refl (differentiable-reward backprop) generates rollouts inline and requires a Prompts "
                    "file (there is no rollout cache to replay).",
                    label="Prompts",
                    page="rl",
                )
            )
        if reward_error is None and weights:
            try:
                from musubi_tuner.ltx2_rewards import get_reward_cls

                blackbox = sorted(n for n in weights if getattr(get_reward_cls(n), "kind", "blackbox") != "differentiable")
            except Exception:
                blackbox = []
            if blackbox:
                errors.append(
                    _make_issue(
                        "error",
                        "rl.reward_fn",
                        f"refl backprops the reward, so every selected reward must be differentiable, but "
                        f"{blackbox} is/are black-box. Use a differentiable reward (e.g. latent_energy) or "
                        "switch to a policy-gradient rule (nft/rwr/dpo/ppo).",
                        label="Reward Function",
                        page="rl",
                    )
                )
        if getattr(rl, "refl_av", False) and t.ltx2_mode != "av":
            errors.append(
                _make_issue(
                    "error",
                    "rl.refl_av",
                    "AV ReFL requires LTX2 Mode = av.",
                    label="AV ReFL",
                    page="rl",
                )
            )
        if t.ltx2_mode == "av" and not getattr(rl, "refl_av", False):
            errors.append(
                _make_issue(
                    "error",
                    "rl.refl_av",
                    "Enable AV ReFL to use the refl update rule in AV mode.",
                    label="AV ReFL",
                    page="rl",
                )
            )

    # --reward_args must be parseable key=value entries.
    for entry in _split_cli_args(rl.reward_args):
        if "=" not in entry:
            errors.append(
                _make_issue(
                    "error",
                    "rl.reward_args",
                    f"Reward Args entry '{entry}' must be key=value.",
                    label="Reward Args",
                    page="rl",
                )
            )

    # K == GRPO group size: group-relative advantages need at least 2 samples for non-zero variance.
    if rl.rl_group_size < 2:
        errors.append(
            _make_issue(
                "error",
                "rl.rl_group_size",
                "RL Group Size (K) must be at least 2 for GRPO group-relative advantages.",
                label="RL Group Size",
                page="rl",
            )
        )

    # NFT coefficients
    if rl.nft_beta_mix <= 0.0:
        errors.append(_make_issue("error", "rl.nft_beta_mix", "NFT Beta Mix must be > 0.", label="NFT Beta Mix", page="rl"))
    if rl.nft_kl_beta < 0.0:
        errors.append(
            _make_issue(
                "error",
                "rl.nft_kl_beta",
                "Reference MSE Beta must be >= 0.",
                label="Reference MSE Beta",
                page="rl",
            )
        )
    if rl.nft_adv_clip_max <= 0.0:
        errors.append(
            _make_issue(
                "error",
                "rl.nft_adv_clip_max",
                "NFT Advantage Clip Max must be > 0.",
                label="NFT Adv Clip Max",
                page="rl",
            )
        )

    # Update-rule hyperparameters (only the active rule's value is used at train time).
    rl_loss = getattr(rl, "rl_loss", "nft") or "nft"
    if rl_loss == "rwr" and rl.rwr_temperature <= 0.0:
        errors.append(
            _make_issue("error", "rl.rwr_temperature", "RWR Temperature must be > 0.", label="RWR Temperature", page="rl")
        )
    if rl_loss == "dpo" and rl.dpo_beta <= 0.0:
        errors.append(_make_issue("error", "rl.dpo_beta", "DPO Beta must be > 0.", label="DPO Beta", page="rl"))
    if rl_loss == "ppo":
        if rl.ppo_clip_eps <= 0.0:
            errors.append(_make_issue("error", "rl.ppo_clip_eps", "PPO Clip Epsilon must be > 0.", label="PPO Clip Eps", page="rl"))
        if not (0.0 < getattr(rl, "rl_sde_eta", 1.0) <= 1.0):
            errors.append(
                _make_issue(
                    "error",
                    "rl.rl_sde_eta",
                    "SDE eta must be in (0, 1] for PPO: at eta=0 the step is deterministic and the PPO gradient is zero.",
                    label="SDE eta",
                    page="rl",
                )
            )

    if rl.rl_timesteps_per_sample < 1:
        errors.append(
            _make_issue(
                "error",
                "rl.rl_timesteps_per_sample",
                "RL Timesteps Per Sample must be at least 1.",
                label="RL Timesteps Per Sample",
                page="rl",
            )
        )
    if rl.rl_max_steps < 0:
        errors.append(
            _make_issue("error", "rl.rl_max_steps", "RL Max Steps must be >= 0 (0 = one pass).", label="RL Max Steps", page="rl")
        )

    # Phase-specific path requirements.
    if effective_phase == "cache_rollouts":
        if not _has_text(rl.rl_rollout_cache):
            errors.append(
                _make_issue(
                    "error",
                    "rl.rl_rollout_cache",
                    "Rollout Cache directory is required for Phase A (cache_rollouts).",
                    label="Rollout Cache",
                    page="rl",
                )
            )
        if not _has_text(rl.rl_prompts):
            errors.append(
                _make_issue(
                    "error",
                    "rl.rl_prompts",
                    "Prompts file is required for Phase A (cache_rollouts).",
                    label="RL Prompts",
                    page="rl",
                )
            )
        else:
            prompts_path = _resolve_project_path(config, rl.rl_prompts)
            if prompts_path is not None and not prompts_path.exists():
                errors.append(
                    _make_issue(
                        "error",
                        "rl.rl_prompts",
                        f"RL Prompts file not found: {prompts_path}",
                        label="RL Prompts",
                        page="rl",
                    )
                )
        if not _has_training_gemma_source(config):
            message = "Gemma Root or Gemma Safetensors is required to encode RL prompts in Phase A."
            errors.append(_make_issue("error", "training.gemma_root", message, label="Gemma Root", page="rl"))
            errors.append(_make_issue("error", "training.gemma_safetensors", message, label="Gemma Safetensors", page="rl"))
    else:  # train_rl
        if rl.online:
            if not _has_text(rl.rl_prompts):
                errors.append(
                    _make_issue(
                        "error",
                        "rl.rl_prompts",
                        "Prompts file is required for online RL training.",
                        label="RL Prompts",
                        page="rl",
                    )
                )
            warnings.append(
                _make_issue(
                    "warning",
                    "rl.online",
                    "Online RL is experimental and not cleanly VRAM-flat. Prefer the offline (cache replay) path: "
                    "run Phase A (cache_rollouts) then Phase B with a rollout cache.",
                    label="Online RL",
                    page="rl",
                )
            )
        else:
            if not _has_text(rl.rl_rollout_cache):
                errors.append(
                    _make_issue(
                        "error",
                        "rl.rl_rollout_cache",
                        "Rollout Cache directory is required for offline Phase B (train_rl). "
                        "Generate it with Phase A, or enable Online RL.",
                        label="Rollout Cache",
                        page="rl",
                    )
                )

    return _build_report(errors, warnings)


def validate_slider_config(config: ProjectConfig) -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    t = config.training
    s = config.slider
    if t.model_type != "minimax_h3":
        return _build_report(errors, warnings)
    from musubi_tuner.gui_dashboard.h3_training_validation import validate_h3_training_options

    validate_h3_training_options(config, errors, warnings, method="slider")

    def error(field: str, message: str) -> None:
        errors.append(_make_issue("error", field, message, page="training"))

    if t.h3_training_type not in {"lora", "slider"}:
        error("training.h3_training_type", "H3 sliders train a LoRA; select Slider LoRA or LoRA adapter.")
    elif t.h3_lora_owned_2d and _h3_owned_2d_sds_conflict(t.network_args, t.extra_args):
        error("training.h3_lora_owned_2d", "Owned 2-D LoRA does not support SDS-LoRA.")
    if not _has_text(t.h3_model):
        error("training.h3_model", "Select an H3 DiT checkpoint for slider training.")
    if s.mode == "text":
        valid_targets = [
            target
            for target in s.targets
            if _has_text(target.positive) and _has_text(target.negative) and _has_text(target.target_class)
        ]
        if not valid_targets:
            error(
                "slider.targets",
                "Text H3 sliders require positive, negative, and target-class prompts.",
            )
        if not _has_text(config.caching.h3_text_encoder):
            error("caching.h3_text_encoder", "Text H3 sliders require a Qwen3-VL text encoder checkpoint.")
        if s.latent_frames <= 0:
            error("slider.latent_frames", "H3 slider latent frames must be positive.")
        if s.latent_height % 32 or s.latent_width % 32:
            error("slider.latent_height", "H3 synthetic width and height must be divisible by 32.")
        if s.target_modality in {"audio", "av"} and s.h3_audio_latent_frames <= 0:
            error("slider.h3_audio_latent_frames", "H3 audio latent frames must be positive.")
    else:
        if not _has_text(s.pos_cache_dir):
            error("slider.pos_cache_dir", "Paired H3 sliders require a positive cache directory.")
        if not _has_text(s.neg_cache_dir):
            error("slider.neg_cache_dir", "Paired H3 sliders require a negative cache directory.")
        if s.mode in {"ref2va", "ic_reference"} and not _has_text(s.reference_cache_dir):
            error("slider.reference_cache_dir", "Ref2VA sliders require a shared conditioning cache directory.")

    ref2va = s.mode in {"ref2va", "ic_reference"}
    if ref2va and t.h3_training_mode not in {"ref2va", "ref2va_omni"}:
        error("training.h3_training_mode", "Ref2VA sliders require the Ref2VA or Ref2VA Omni H3 family.")
    if not ref2va and t.h3_training_mode != "fl2va":
        error("training.h3_training_mode", "Text and paired-media sliders use the FL2VA H3 family.")

    conflicts = {
        "training.h3_caption_dropout_rate": t.h3_caption_dropout_rate > 0,
        "training.h3_observed_modality": t.h3_observed_modality is not None,
        "training.h3_mask_mode": t.h3_mask_mode != "off",
        "training.h3_mask_audio": t.h3_mask_audio,
        "training.h3_extension_video_frames": t.h3_extension_video_frames > 0,
        "training.h3_extension_audio_latents": t.h3_extension_audio_latents > 0,
        "training.crepa": t.crepa,
    }
    for field, enabled in conflicts.items():
        if enabled:
            error(field, "This ordinary-training objective is not combined with the H3 slider objective.")

    guidance_range: tuple[float, float] | None = None
    if t.h3_guidance_scale_range:
        pieces = [piece.strip() for piece in str(t.h3_guidance_scale_range).split(",")]
        try:
            bounds = tuple(float(piece) for piece in pieces)
        except ValueError:
            bounds = ()
        if len(bounds) != 2 or not all(math.isfinite(bound) for bound in bounds):
            error("training.h3_guidance_scale_range", "H3 guidance scale range must contain two finite numbers.")
        elif bounds[0] <= 1.0 or bounds[0] > bounds[1]:
            error("training.h3_guidance_scale_range", "H3 guidance scale range must satisfy 1 < LOWER <= UPPER.")
        else:
            guidance_range = (bounds[0], bounds[1])
        if t.h3_guidance_distillation_scale is not None:
            error(
                "training.h3_guidance_scale_range",
                "H3 guidance scale range replaces the single distillation scale; set one, not both.",
            )
    guidance_enabled = t.h3_guidance_distillation_scale is not None or guidance_range is not None
    if t.h3_guidance_distillation_scale is not None:
        scale = float(t.h3_guidance_distillation_scale)
        if not math.isfinite(scale) or scale <= 1.0:
            error(
                "training.h3_guidance_distillation_scale",
                "H3 guidance distillation scale must be finite and greater than 1.",
            )
    guidance_probability = float(t.h3_guidance_distillation_probability)
    if not math.isfinite(guidance_probability) or not 0 < guidance_probability <= 1:
        error(
            "training.h3_guidance_distillation_probability",
            "H3 guidance distillation probability must be finite and lie in (0, 1].",
        )
    elif guidance_probability < 1 and not guidance_enabled:
        error(
            "training.h3_guidance_distillation_probability",
            "H3 guidance distillation probability requires a guidance scale.",
        )
    if t.h3_guidance_loss_form == "contrastive" and not guidance_enabled:
        error("training.h3_guidance_loss_form", "Contrastive H3 guidance loss requires a guidance scale.")
    if guidance_enabled and float(t.network_dropout or 0.0) > 0:
        error("training.network_dropout", "H3 guidance training is incompatible with network dropout.")
    preservation_weight = float(t.h3_base_preservation_loss_weight)
    if not math.isfinite(preservation_weight) or preservation_weight < 0:
        error(
            "training.h3_base_preservation_loss_weight",
            "H3 base preservation loss weight must be finite and non-negative.",
        )
    preservation_probability = float(t.h3_base_preservation_probability)
    if not math.isfinite(preservation_probability) or not 0 < preservation_probability <= 1:
        error(
            "training.h3_base_preservation_probability",
            "H3 base preservation probability must be finite and lie in (0, 1].",
        )
    if not guidance_enabled and t.h3_guidance_null_source != "live":
        error("training.h3_guidance_null_source", "H3 guidance null source requires a guidance scale.")
    if not guidance_enabled and t.h3_guidance_cfg_zero:
        error("training.h3_guidance_cfg_zero", "H3 guidance CFG-Zero rescaling requires a guidance scale.")
    if s.mode != "text" and guidance_enabled and not config.caching.h3_cache_guidance_empty:
        error("caching.h3_cache_guidance_empty", "Paired H3 slider guidance requires cached empty-text conditioning.")
    if s.mode == "text" and t.h3_fuse_frozen_teachers:
        error(
            "training.h3_fuse_frozen_teachers",
            "Fused frozen teachers are not available for online text-slider conditioning.",
        )
    elif t.h3_fuse_frozen_teachers and (not guidance_enabled or t.h3_guidance_null_source != "frozen" or preservation_weight <= 0):
        error(
            "training.h3_fuse_frozen_teachers",
            "Fused H3 teachers require frozen null guidance and active base preservation.",
        )
    return _build_report(errors, warnings)
