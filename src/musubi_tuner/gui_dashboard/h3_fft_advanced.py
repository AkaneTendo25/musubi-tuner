"""Allowlisted inherited options for dense H3 full fine-tuning."""

from __future__ import annotations

import argparse
import shlex
import uuid
from functools import lru_cache


# Only options consumed by dense FFT are admitted. In particular, do not add
# dataset/config, trainer selection, adapter, sparse, or optimizer-hook flags.
H3_FFT_ADVANCED_FLAGS = (
    "--h3_reference_route",
    "--h3_reference_video_stride_rope",
    "--h3_max_caption_tokens",
    "--h3_text_visual_max_pixels",
    "--h3_text_visual_max_tokens",
    "--h3_target_noise_coupling",
    "--h3_loss_mask_normalization",
    "--h3_video_loss_weight",
    "--h3_audio_loss_weight",
    "--h3_mask_mode",
    "--h3_mask_audio",
    "--h3_mask_probability",
    "--h3_mask_min_fraction",
    "--h3_mask_max_fraction",
    "--h3_observed_modality",
    "--h3_image_timestep_sampling",
    "--h3_image_flow_shift",
    "--h3_shift_video",
    "--h3_shift_audio",
    "--h3_sigma_sqrt_max_weight",
    "--h3_caption_dropout_rate",
    "--h3_gradient_checkpointing_blocks",
    "--h3_gradient_checkpointing_swapped",
    "--gradient_checkpointing_cpu_offload",
    "--h3_gradient_checkpointing_cpu_offload_pin_memory",
    "--h3_reusable_activation_offload",
    "--h3_activation_offload_growth_mib",
    "--gradient_checkpointing_cpu_offload_dtype",
    "--h3_sample_keep_dit_resident",
    "--h3_profile_steps",
    "--h3_validation_field_probe",
    "--h3_validation_std",
    "--validation_seed",
    "--max_validation_items",
    "--validation_timestep_bins",
    "--validation_min_timestep",
    "--validation_max_timestep",
    "--h3_fused_swiglu",
    "--no_h3_fused_swiglu",
    "--h3_swiglu_chunk_rows",
    "--h3_compile_attention",
    "--compile",
    "--compile_mode",
    "--compile_dynamic",
    "--compile_fullgraph",
    "--compile_cache_size_limit",
    "--compile_auto_cache_size_limit",
    "--compile_fallback_to_eager",
    "--h3_attn_auto_dispatch",
    "--h3_attn_autotune",
    "--h3_varlen_padding",
    "--h3_attention_cache_blocks",
    "--h3_adaln_rank",
    "--h3_train_sigma_bins",
    "--h3_log_step_telemetry",
    "--no_h3_nan_guard",
    "--h3_timestep_focus_min",
    "--h3_timestep_focus_max",
    "--h3_timestep_focus_probability",
    "--h3_batched_microbatch",
    "--h3_fused_qk_norm_rope",
    "--no_h3_fused_qk_norm_rope",
    "--h3_fused_indexed_adaln",
    "--no_h3_fused_indexed_adaln",
    "--h3_fused_trainable_adaln",
    "--h3_fused_elementwise",
    "--h3_measured_variance_weighting",
    "--h3_measured_variance_weight_max",
    "--resume_as_new_shard",
)


class _OptionsParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


@lru_cache(maxsize=1)
def h3_fft_parser() -> argparse.ArgumentParser:
    from musubi_tuner.minimax_h3.parsers import create_fft_parser as create_parser

    fft = create_parser()

    def fail(message: str) -> None:
        raise ValueError(message)

    fft.error = fail
    return fft


@lru_cache(maxsize=1)
def _parser() -> argparse.ArgumentParser:
    # Derive arity, types, choices and destinations from the real FFT parser;
    # an upstream change cannot silently turn a boolean into a value option.
    fft = h3_fft_parser()
    parser = _OptionsParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    for flag in H3_FFT_ADVANCED_FLAGS:
        action = fft._option_string_actions[flag]
        options = {"dest": action.dest, "default": argparse.SUPPRESS}
        if isinstance(action, argparse._StoreTrueAction):
            options["action"] = "store_true"
        elif isinstance(action, argparse._StoreFalseAction):
            options["action"] = "store_false"
        elif isinstance(action, argparse._StoreAction) and action.nargs is None:
            options["type"] = action.type
            options["choices"] = action.choices
        else:
            raise RuntimeError(f"Unsupported H3 FFT advanced option shape: {flag}")
        parser.add_argument(flag, **options)
    return parser


def parse_h3_fft_advanced(raw: str | None) -> tuple[list[str], dict]:
    """Return safe command tokens and parsed values, rejecting every other flag."""
    if not raw or not raw.strip():
        return [], {}
    try:
        tokens = shlex.split(raw, posix=False)
        tokens = [
            token[1:-1] if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'") else token for token in tokens
        ]
        for token in tokens:
            if token.startswith("--") and token.partition("=")[0] not in H3_FFT_ADVANCED_FLAGS:
                raise ValueError(f"unsupported H3 FFT advanced flag: {token.partition('=')[0]}")
        values = vars(_parser().parse_args(tokens))
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    return tokens, values


@lru_cache(maxsize=1)
def _cache_parser() -> argparse.ArgumentParser:
    from musubi_tuner.minimax_h3.parsers import create_text_cache_parser as create_parser

    parser = create_parser()

    def fail(message: str) -> None:
        raise ValueError(message)

    def no_exit(status: int = 0, message: str | None = None) -> None:
        raise ValueError(message or f"cache parser exited with status {status}")

    parser.error = fail
    parser.exit = no_exit
    return parser


def effective_h3_text_cache(c, *, apply_overrides=True):
    """Read cache identity after trailing options, using the real cache parser."""
    raw = (c.cache_text_extra_args or "") if apply_overrides else ""
    tokens = shlex.split(raw, posix=False)
    tokens = [token[1:-1] if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'") else token for token in tokens]
    defaults = argparse.Namespace(
        task=c.h3_task,
        h3_reference_route=c.h3_reference_route,
        h3_max_caption_tokens=c.h3_max_caption_tokens,
        h3_text_visual_max_pixels=c.h3_text_visual_max_pixels,
        h3_text_visual_max_tokens=c.h3_text_visual_max_tokens,
        reference_video_fps=c.h3_reference_video_fps,
        cache_guidance_empty=c.h3_cache_guidance_empty,
    )
    if not apply_overrides or not tokens:
        defaults._h3_gui_external_dataset = False
        return defaults
    parser = _cache_parser()
    sentinel = f"__h3_gui_cache_{uuid.uuid4().hex}__.toml"
    parsed, _ = parser.parse_known_args(["--dataset_config", sentinel, "--text_encoder", "__gui__", *tokens], defaults)
    parsed._h3_gui_external_dataset = str(parsed.dataset_config) != sentinel
    return parsed
