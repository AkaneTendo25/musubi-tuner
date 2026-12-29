"""Validate the effective public H3 training controls without preparing files."""

import math
from pathlib import Path
from typing import Any

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig


def warn_plain_fp8(kernel, warnings, section, page):
    if kernel == "sm120_fp8":
        from musubi_tuner.gui_dashboard.validation import _make_issue

        warnings.append(
            _make_issue(
                "warning",
                f"{section}.h3_attention_kernel",
                "Experimental sm120_fp8 without Hadamard rotation degrades convergence. Prefer sm120_fp8_hadamard.",
                page=page,
            )
        )


def _validate_cache_dtype(options, error):
    if options.h3_linear_cache_dtype not in {"bf16", "fp8"}:
        error("h3_linear_cache_dtype", "Choose bf16 or fp8.")
    elif options.h3_linear_cache_dtype == "fp8" and options.h3_linear_cache_blocks <= 0:
        error("h3_linear_cache_dtype", "FP8 storage requires a positive linear cache block count.")


def validate_attention_cache(args, error) -> None:
    blocks = args.h3_attention_cache_blocks
    if not blocks:
        return
    field = "h3_attention_cache_blocks"
    if not 0 <= blocks <= 50:
        error(field, "Cache size must be between 0 and 50 blocks.")
    if not args.gradient_checkpointing or args.gradient_checkpointing_cpu_offload or args.h3_checkpoint_keep != "none":
        error(field, "Attention caching requires gradient checkpointing without CPU offload and checkpoint keep=none.")
    if args.compile_fullgraph:
        error(field, "Attention caching is incompatible with fullgraph.")
    if not args.sdpa or args.h3_int8_attention == "train" or args.h3_attn_autotune:
        error(field, "Attention caching requires SDPA without training INT8 or attention autotuning.")
    if (
        args.h3_block_sparse_kv_fraction > 0
        or args.h3_block_sparse_threshold > 0
        or args.h3_sparse_router
        or args.h3_miowtion_predictor
    ):
        error(field, "Attention caching is incompatible with sparse attention.")


def validate_dense_options(t, advanced, error) -> None:
    from musubi_tuner.minimax_h3.options import compile_freeze_patterns, parse_block_spec

    _validate_cache_dtype(t, error)
    if t.h3_attention_kernel != "default" and t.h3_checkpoint_keep != "none":
        error("h3_attention_kernel", "SM120 FP8 attention requires checkpoint keep=none.")
    if t.h3_quartet2_attention:
        if not t.h3_quartet2_ffn:
            error("h3_quartet2_attention", "Quartet-II attention requires Quartet-II FFN.")
        if t.h3_checkpoint_keep not in {"none", "attention"}:
            error("h3_checkpoint_keep", "Quartet-II attention requires checkpoint keep=none or attention.")
        if t.h3_bf16_tma_dw:
            error("h3_bf16_tma_dw", "BF16 TMA weight gradients conflict with Quartet-II attention.")
        if t.h3_attention_mxfp8 != "off" and t.h3_quartet2_mxfp8_tail <= 0:
            error("h3_quartet2_mxfp8_tail", "MXFP8 attention projections require a positive tail with Quartet-II attention.")
    blocks = t.h3_linear_cache_blocks
    cap = t.h3_linear_cache_max_ram_gib
    if not 0 <= blocks <= 50:
        error("h3_linear_cache_blocks", "Cache size must be between 0 and 50 blocks.")
    if not math.isfinite(cap) or cap < 0 or (cap > 0 and not blocks):
        error("h3_linear_cache_max_ram_gib", "Use a finite nonnegative RAM limit. A positive limit requires cached blocks.")
    if blocks:
        if (
            advanced.get("gradient_checkpointing_cpu_offload")
            or t.h3_checkpoint_keep != "none"
            or advanced.get("compile_fullgraph")
        ):
            error("h3_linear_cache_blocks", "Linear caching requires checkpoint keep=none without CPU offload or fullgraph.")
        if t.h3_quartet2_ffn or advanced.get("h3_ffn_chunk_rows") or advanced.get("h3_swiglu_chunk_rows"):
            error("h3_linear_cache_blocks", "Linear caching is incompatible with Quartet-II and chunked FFN/SwiGLU.")
        if t.h3_attention_mxfp8 != "off" and t.h3_linear_cache_mode != "fc1":
            error("h3_linear_cache_mode", "MXFP8 attention requires fc1 linear caching.")
    if t.h3_bf16_tma_dw and (
        t.h3_checkpoint_keep not in {"none", "attention"} or (advanced.get("compile") and advanced.get("compile_fullgraph"))
    ):
        error("h3_bf16_tma_dw", "BF16 TMA requires checkpoint keep=none or attention and cannot use fullgraph compilation.")
    if t.h3_freeze_blocks:
        try:
            # Bound endpoints before the trainer expands ranges into a set.
            if any(int(x) >= 50 for item in t.h3_freeze_blocks.split(",") for x in item.split("-")):
                raise ValueError("Block indices must be between 0 and 49.")
            parse_block_spec(t.h3_freeze_blocks)
        except ValueError as exc:
            error("h3_freeze_blocks", f"Expected block indices or ranges such as 0-19,45. {exc}")
    patterns = t.freeze_patterns()
    try:
        compile_freeze_patterns(patterns)
    except (ValueError, OverflowError) as exc:
        error("h3_freeze_params", str(exc))
    if t.h3_quartet2_ffn and t.h3_freeze_blocks:
        error("h3_freeze_blocks", "Quartet-II requires trainable main blocks.")
    # The trainer preflight checks regexes against the projections actually using Quartet-II.


def _validate_adapter_options(args, method, error) -> None:
    from musubi_tuner.minimax_h3.options import _parse_h3_lora_targets, _parse_lora_lr_multipliers

    from musubi_tuner.minimax_h3.ref_token_compress import RefVisualCompression

    try:
        compression = RefVisualCompression.from_args(args)
    except ValueError as exc:
        error("extra_args", str(exc))
    else:
        if method != "lora" and compression != RefVisualCompression():
            error("extra_args", "Reference compression requires LoRA training.")
        elif compression.enabled:
            if args.h3_training_mode not in ("ref2va", "ref2va_omni"):
                error("h3_training_mode", "Visual token compression requires Ref2VA or Ref2VA omni.")
            if args.h3_sparse_router is not None:
                error("h3_sparse_router", "Visual token compression is incompatible with a sparse router.")
            if getattr(args, "h3_pack_clips", False):
                error("extra_args", "Visual token compression is incompatible with clip packing.")

    _validate_cache_dtype(args, error)
    blocks = args.h3_linear_cache_blocks
    cap = float(args.h3_linear_cache_max_ram_gib or 0.0)
    if not 0 <= blocks <= 50:
        error("h3_linear_cache_blocks", "Cache size must be between 0 and 50 blocks.")
    if not math.isfinite(cap) or cap < 0 or (cap > 0 and not blocks):
        error("h3_linear_cache_max_ram_gib", "Use a finite nonnegative RAM limit. A positive limit requires cached blocks.")
    if blocks:
        if args.fp8_base or args.int8_convrot_base or args.h3_convrot_int8:
            error("h3_linear_cache_blocks", "Linear caching in LoRA mode supports BF16 or frozen NVFP4 bases only.")
        if args.h3_lora_fused_bf16:
            error("h3_linear_cache_blocks", "Linear caching cannot be combined with fused BF16 LoRA.")
        if not args.gradient_checkpointing or args.gradient_checkpointing_cpu_offload or args.h3_checkpoint_keep != "none":
            error(
                "h3_linear_cache_blocks",
                "Linear caching requires gradient checkpointing without CPU offload and checkpoint keep=none.",
            )
        if args.compile_fullgraph:
            error("h3_linear_cache_blocks", "Linear caching is incompatible with fullgraph.")
        if getattr(args, "h3_ffn_chunk_rows", 0) or args.h3_swiglu_chunk_rows:
            error("h3_linear_cache_blocks", "Linear caching is incompatible with chunked FFN/SwiGLU.")
    if args.h3_lora_triton_up_add:
        options = dict(item.lower().split("=", 1) for item in args.network_args or [] if "=" in item)
        if (
            method != "lora"
            or options.get("sds") in {"true", "1"}
            or options.get("algo") in {"lokr", "loha"}
            or (args.network_module or "").endswith((".lokr", ".loha"))
        ):
            error("h3_lora_triton_up_add", "Triton up+add requires ordinary LoRA without SDS, LoKr or LoHa.")
    scale = args.h3_token_refiner_lr_scale
    if not math.isfinite(scale) or scale <= 0:
        error("h3_token_refiner_lr_scale", "The token refiner LR scale must be finite and positive.")
    elif scale != 1 and not args.h3_lora_token_refiner:
        try:
            if "token_refiner" not in _parse_h3_lora_targets(args.h3_lora_targets):
                error("h3_token_refiner_lr_scale", "Select token_refiner as a trainable LoRA target.")
        except ValueError as exc:
            error("h3_lora_targets", str(exc))
    try:
        if _parse_lora_lr_multipliers(args.h3_lora_lr_multipliers) and scale != 1:
            error("h3_lora_lr_multipliers", "Set the token refiner LR scale to 1 before using regex multipliers.")
    except (ValueError, OverflowError) as exc:
        error("h3_lora_lr_multipliers", str(exc))


def validate_h3_training_options(
    config: ProjectConfig, errors: list[dict[str, Any]], warnings: list[dict[str, Any]], *, method: str | None = None
) -> None:
    from musubi_tuner.gui_dashboard.command_builder import _build_h3_slider_training_cmd, _build_h3_training_cmd
    from musubi_tuner.gui_dashboard.h3_training_args import parse_h3_training_args, resolve_h3_training_config
    from musubi_tuner.gui_dashboard.validation import _make_issue

    t = config.training
    method = method or t.h3_training_type

    def error(field: str, message: str) -> None:
        errors.append(_make_issue("error", f"training.{field}", message, page="training"))

    if t.dataset_manifest.strip():
        error("dataset_manifest", "MiniMax H3 does not support dataset manifests; use a dataset config instead.")
        return
    try:
        if method == "slider":
            cmd = _build_h3_slider_training_cmd(config, Path(config.project_dir) / "slider.toml", prepare_files=False)
        else:
            cmd = _build_h3_training_cmd(config, prepare_files=False, method=method)
        index = next(i for i, value in enumerate(cmd) if Path(value).name.startswith("minimax_h3_train_"))
        argv = cmd[index + 1 :]
        args, parse_error = parse_h3_training_args(argv, method=method)
    except (ValueError, StopIteration) as exc:
        args, parse_error = None, str(exc)
    if parse_error:
        error("extra_args", f"Invalid H3 training arguments: {parse_error}")
        return
    args, config_error = resolve_h3_training_config(argv, args, method=method, project_dir=config.project_dir)
    if config_error:
        warnings.append(
            _make_issue(
                "warning",
                "training.config_file",
                f"Trainer config could not be read; effective option checks are deferred: {config_error}",
                page="training",
            )
        )
        return
    validate_attention_cache(args, error)
    warn_plain_fp8(args.h3_attention_kernel, warnings, "training", "training")
    _validate_adapter_options(args, method, error)
    if args.block_swap_pin_pool_blocks < 1:
        error("block_swap_pin_pool_blocks", "Pinned allocation size must be at least one block.")
    elif args.block_swap_pin_pool_blocks > 1 and not (
        args.block_swap_h2d_only
        and args.use_pinned_memory_for_block_swap
        and args.block_swap_granularity == "block"
        and (args.blocks_to_swap or 0) > 0
    ):
        error("block_swap_pin_pool_blocks", "Pooling requires swapped blocks, pinned memory and block-level H2D-only swap.")
    if not math.isfinite(args.h3_cfg_consistency_weight) or args.h3_cfg_consistency_weight < 0:
        error("h3_cfg_consistency_weight", "CFG consistency weight must be finite and non-negative.")
    if not 0 < args.h3_cfg_consistency_probability <= 1:
        error("h3_cfg_consistency_probability", "CFG consistency probability must be in (0, 1].")
    cfg_target = getattr(args, "h3_cfg_consistency_target", "base_prompt")
    fm_weight = getattr(args, "h3_cfg_consistency_fm_weight", 1.0)
    if not math.isfinite(fm_weight) or fm_weight < 0:
        error("h3_cfg_consistency_fm_weight", "Primary FM weight must be finite and non-negative.")
    empty_fm_weight = getattr(args, "h3_cfg_consistency_empty_fm_weight", 0.0)
    if not math.isfinite(empty_fm_weight) or empty_fm_weight < 0:
        error("h3_cfg_consistency_empty_fm_weight", "Empty FM weight must be finite and non-negative.")
    elif empty_fm_weight > 0:
        if args.h3_cfg_consistency_weight <= 0:
            error("h3_cfg_consistency_empty_fm_weight", "Empty FM requires a positive CFG consistency weight.")
        if cfg_target != "velocity":
            error("h3_cfg_consistency_empty_fm_weight", "Empty FM requires the velocity target.")
        if getattr(args, "h3_cfg_consistency_detach_empty", False):
            error("h3_cfg_consistency_empty_fm_weight", "Empty FM requires gradients on the empty branch.")
    if args.h3_cfg_consistency_weight > 0:
        from musubi_tuner.gui_dashboard.h3_fft_advanced import effective_h3_text_cache
        from musubi_tuner.minimax_h3.options import _parse_cfg_consistency_scales

        for field in ("h3_cfg_consistency_video_scale", "h3_cfg_consistency_audio_scale"):
            try:
                _parse_cfg_consistency_scales(getattr(args, field), f"--{field}")
            except ValueError as exc:
                error(field, str(exc))
        try:
            if not effective_h3_text_cache(config.caching).cache_guidance_empty:
                error("h3_cfg_consistency_weight", "Enable empty guidance on the Caching page and rebuild the text cache.")
        except ValueError as exc:
            error("h3_cfg_consistency_weight", str(exc))
        if args.h3_adapter_prompt_only or args.h3_reusable_activation_offload:
            error(
                "h3_cfg_consistency_weight", "CFG consistency conflicts with prompt-only adapters and reusable activation offload."
            )
        if cfg_target == "base_prompt" and args.base_weights and not args.h3_base_weights_runtime_attach:
            error("h3_cfg_consistency_weight", "CFG consistency requires runtime attachment of base weights.")
    if method in {"learned_context", "slider"} and args.h3_batched_microbatch:
        error("h3_batched_microbatch", "Batched microbatch is not used by learned-context or slider training.")
    if method == "slider" and config.slider.mode == "text":
        for field, active in (
            ("h3_teacher_matching", args.h3_teacher_matching),
            ("h3_soar_weight", args.h3_soar_weight > 0),
            ("h3_audio_preservation_loss_weight", args.h3_audio_preservation_loss_weight > 0),
            ("h3_reference_route", args.h3_reference_route != "dual"),
            ("h3_image_timestep_sampling", args.h3_image_timestep_sampling != "auto"),
        ):
            if active:
                error(field, "This control is not used by the H3 text-slider training path.")
    if args.resume_as_new_shard and not args.resume:
        error("resume_as_new_shard", "Resuming as a new shard requires a resume state.")
    if args.resume_as_new_shard and (args.h3_reamplify_scale is not None or args.h3_teacher_ema_decay):
        error("resume_as_new_shard", "A new shard cannot use re-amplification or teacher EMA.")
    if args.h3_target_noise_coupling != "independent" and not args.one_frame:
        error("h3_target_noise_coupling", "Shared target noise requires one-frame target slots.")
    if args.h3_reference_route != "dual" and not (args.one_frame or args.h3_training_mode in {"ref2va", "ref2va_omni"}):
        error("h3_reference_route", "A non-default reference route requires one-frame or Ref2VA training.")
    if t.h3_reference_route is not None or args.h3_reference_route != "dual":
        warnings.append(
            _make_issue(
                "warning",
                "training.h3_reference_route",
                "Text caches must use the same reference route; changing this setting does not rebuild them.",
                page="training",
            )
        )
    if args.h3_teacher_matching:
        if args.h3_training_mode != "fl2va" or (args.one_frame and args.h3_teacher_conditions != "subject_ref"):
            error("h3_teacher_matching", "Teacher matching requires FL2VA; one-frame mode requires subject_ref conditions.")
        teacher_conflict = (
            args.h3_guidance_distillation_scale is not None
            or args.h3_guidance_scale_range is not None
            or args.h3_rollout_supervision
            or args.h3_two_teacher_loss_weight > 0
            or args.h3_dop_loss_weight > 0
            or args.h3_base_preservation_loss_weight > 0
            or args.h3_guidance_null_anchor_weight > 0
            or args.h3_caption_dropout_rate > 0
            or args.h3_keyframe_anchors
            or args.h3_keyframe_random_count
            or args.h3_guide_specs
            or args.h3_mask_mode != "off"
            or args.h3_mask_audio
            or args.h3_extension_video_frames
            or args.h3_extension_audio_latents
            or args.h3_observed_modality is not None
            or args.h3_qwen_control_dropout_rate > 0
        )
        if teacher_conflict:
            error(
                "h3_teacher_matching", "Teacher matching requires the unconditioned student without other replacement objectives."
            )
        if not 0 <= args.h3_teacher_condition_sigma_min <= args.h3_teacher_condition_sigma_max <= 1:
            error("h3_teacher_condition_sigma_min", "Teacher sigma bounds must satisfy 0 <= min <= max <= 1.")
        if any(
            not math.isfinite(value) or value < 0
            for value in (args.h3_teacher_loss_mag_weight, args.h3_teacher_loss_dc_weight, args.h3_teacher_preservation_weight)
        ):
            error("h3_teacher_loss_mag_weight", "Teacher loss weights must be finite and non-negative.")
    if not math.isfinite(args.h3_audio_preservation_loss_weight) or args.h3_audio_preservation_loss_weight < 0:
        error("h3_audio_preservation_loss_weight", "Audio preservation weight must be finite and non-negative.")
    if not math.isfinite(args.h3_audio_preservation_probability) or not 0 < args.h3_audio_preservation_probability <= 1:
        error("h3_audio_preservation_probability", "Audio preservation probability must lie in (0, 1].")
    if args.h3_audio_preservation_frames < 5 or (args.h3_audio_preservation_frames - 5) % 17:
        error("h3_audio_preservation_frames", "Audio preservation frames must be 5 plus a multiple of 17.")
    if args.h3_audio_preservation_loss_weight > 0 and (
        method == "learned_context"
        or args.h3_reusable_activation_offload
        or args.h3_sparse_teacher_eval_only
        or (args.blocks_to_swap and not args.block_swap_h2d_only and (args.h3_fuse_frozen_teachers or args.h3_rollout_supervision))
    ):
        error(
            "h3_audio_preservation_loss_weight",
            "Audio preservation is incompatible with the selected context, offload, or staged objective.",
        )
    if not math.isfinite(args.h3_soar_weight) or args.h3_soar_weight < 0:
        error("h3_soar_weight", "SOAR weight must be finite and non-negative.")
    if args.h3_soar_aux_points < 1 or args.h3_soar_rollout_steps < 1:
        error("h3_soar_aux_points", "SOAR auxiliary points and rollout steps must be positive.")
    if args.h3_soar_weight > 0 and (
        args.h3_guidance_distillation_scale is not None
        or args.h3_guidance_scale_range is not None
        or args.h3_teacher_matching
        or args.h3_rollout_supervision
        or args.h3_base_preservation_loss_weight > 0
        or args.h3_dop_loss_weight > 0
        or args.h3_two_teacher_loss_weight > 0
        or args.h3_guidance_null_anchor_weight > 0
        or args.h3_observed_modality is not None
        or args.h3_frame_sigma_jitter > 0
        or args.h3_caption_dropout_rate > 0
        or args.h3_qwen_control_dropout_rate > 0
        or args.crepa is not None
        or args.h3_mask_mode != "off"
        or args.h3_mask_audio
        or args.h3_extension_video_frames
        or args.h3_extension_audio_latents
        or args.h3_keyframe_anchors
        or args.h3_keyframe_random_count
        or args.h3_guide_specs
    ):
        error("h3_soar_weight", "SOAR requires the plain data objective without auxiliary conditioning or replacement losses.")
    if args.h3_fp8_scaled_mm and (not args.fp8_base or args.h3_fp8_quantization_mode != "tensor"):
        error("h3_fp8_scaled_mm", "FP8 scaled GEMM requires FP8 base and tensor-scale quantization.")
    if args.h3_frozen_nvfp4_file:
        if not args.h3_frozen_nvfp4 or args.base_weights:
            error("h3_frozen_nvfp4_file", "Requires frozen NVFP4 without a base adapter merge.")
        elif not Path(args.h3_frozen_nvfp4_file).is_file():
            error("h3_frozen_nvfp4_file", "Calibrated weights file does not exist.")
    if getattr(args, "h3_frozen_nvfp4_compute", "bf16") != "bf16" and not args.h3_frozen_nvfp4:
        error("h3_frozen_nvfp4_compute", "Frozen NVFP4 compute kernels require frozen NVFP4 base.")
    if getattr(args, "h3_attention_kernel", "default") != "default":
        if not args.sdpa:
            error("h3_attention_kernel", "SM120 FP8 attention requires SDPA.")
        if args.h3_int8_attention != "off":
            error("h3_attention_kernel", "SM120 FP8 attention cannot be combined with INT8 attention.")
        if args.h3_attn_autotune or args.h3_attn_auto_dispatch:
            error("h3_attention_kernel", "SM120 FP8 attention cannot be combined with attention autotuning or auto-dispatch.")
        if args.h3_checkpoint_keep != "none":
            error("h3_attention_kernel", "SM120 FP8 attention requires checkpoint keep=none.")
        if (
            args.h3_block_sparse_kv_fraction > 0
            or args.h3_block_sparse_threshold > 0
            or args.h3_sparse_router
            or args.h3_miowtion_predictor
        ):
            error("h3_attention_kernel", "SM120 FP8 attention cannot be combined with sparse attention.")
    if args.h3_frozen_nvfp4 and (
        ((args.blocks_to_swap or 0) > 0 and (not args.block_swap_h2d_only or args.block_swap_granularity != "block"))
        or args.fp8_base
        or args.int8_convrot_base
        or args.h3_convrot_int8
    ):
        error(
            "h3_frozen_nvfp4",
            "Frozen NVFP4 requires H2D-only whole-block swap when swapping blocks, and no FP8 or ConvRot INT8 base.",
        )
    if args.h3_convrot_int8_fused_bf16_dequant and not (
        args.h3_convrot_int8 and args.h3_convrot_int8_fwd == "int8" and args.h3_convrot_int8_bwd == "bf16"
    ):
        error(
            "h3_convrot_int8_fused_bf16_dequant", "Fused BF16 dequant requires online ConvRot INT8, INT8 forward and BF16 backward."
        )
    if args.h3_activation_offload_growth_mib and not args.h3_reusable_activation_offload:
        error("h3_activation_offload_growth_mib", "Activation-offload growth requires reusable activation offload.")
    if args.h3_miowtion_backend != "flex" and not args.h3_miowtion_predictor:
        error("h3_miowtion_backend", "Miowtion auto and fa4 require a predictor.")
    if args.h3_miowtion_predictor and (
        args.h3_block_sparse_kv_fraction <= 0 or args.h3_block_sparse_threshold > 0 or args.h3_block_sparse_block_shape
    ):
        error(
            "h3_miowtion_predictor",
            "The predictor requires a positive sparse KV fraction, no threshold, and no explicit block shape.",
        )
    image_sampler = args.h3_image_timestep_sampling
    if image_sampler in {"auto", "inherit"}:
        image_sampler = args.timestep_sampling
    if args.num_timestep_buckets is not None and image_sampler == "sigma":
        error("h3_image_timestep_sampling", "Timestep bucketing is not consumed by the image sigma sampler.")
