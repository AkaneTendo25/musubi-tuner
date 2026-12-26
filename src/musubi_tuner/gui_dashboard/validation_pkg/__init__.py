"""Compatibility exports for the dashboard validation module."""

import argparse
import ast
import math
import re
import shlex
import struct
from pathlib import Path
from typing import Any

from musubi_tuner.gui_dashboard.cli_defaults import get_ltx2_training_network_module_default
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.minimax_h3.one_frame import parse_one_frame_options, validate_target_slot_indices
from musubi_tuner.minimax_h3.options import (
    parse_reamplify_schedule,
    parse_scale_schedule,
    validate_reference_image_short_edge,
    validate_reference_image_sizing,
)
from musubi_tuner.modules.group_lr_args import parse_group_lr_scheduler_args

from .common import (
    _accelerate_num_processes,
    _build_report,
    _dataset_source_label,
    _default_dataset_cache_directory,
    _effective_cache_preview_input,
    _effective_gemma_safetensors,
    _finite_float32,
    _group_by_field,
    _has_any_sample_prompts,
    _has_cache_text_checkpoint,
    _has_cache_text_gemma_source,
    _has_full_finetune_checkpoint,
    _has_inference_checkpoint,
    _has_inference_gemma_source,
    _has_inline_training_sample_prompts,
    _has_text,
    _has_training_checkpoint,
    _has_training_gemma_source,
    _make_issue,
    _normalized_cli_args,
    _parse_csv_ints,
    _parse_remote_stage_specs,
    _parse_reward_spec_for_validation,
    _reference_modalities,
    _resolve_project_path,
    _split_cli_args,
    _validate_dataset_entry,
    _validate_extra_args,
    _validate_gemma_quantization_combo,
    _validate_generated_av_metrics,
)
from .dispatch import validate_process_config, validate_training_config
from .h3_dataset import (
    _H3_CACHE_ROUTE_OPTION_PREFIXES,
    _H3_CONDITIONER_OPTION_PREFIXES,
    _H3_REFERENCE_TIMING_OPTION_PREFIXES,
    _h3_cache_route_extra_args,
    _h3_cache_route_settings,
    _h3_conditioner_extra_args,
    _h3_owned_2d_sds_conflict,
    _h3_reference_timing_extra_args,
    _h3_required_vaes,
    _H3ConditionerArgsParser,
    _validate_h3_cache_image_sizing,
    _validate_h3_cache_route_identity,
    _validate_h3_cache_shards,
    _validate_h3_dataset_entry,
)
from .h3_training import _validate_h3_full_finetune_config
from .inference_and_cache import (
    _validate_sample_prompt_path,
    validate_cache_latents_config,
    validate_cache_preview_config,
    validate_cache_text_config,
    validate_inference_config,
)
from .ltx2_full_finetune import (
    _has_remote_stage_server_checkpoint,
    validate_full_finetune_config,
    validate_remote_stage_launcher_config,
    validate_remote_stage_server_config,
)
from .ltx2_training import parse_av_cross_grad_surgery_args
from .rl_and_slider import _reward_routes, validate_rl_config, validate_slider_config

__all__ = [
    "_H3_CACHE_ROUTE_OPTION_PREFIXES",
    "_H3_CONDITIONER_OPTION_PREFIXES",
    "_H3_REFERENCE_TIMING_OPTION_PREFIXES",
    "Any",
    "DatasetEntry",
    "Path",
    "ProjectConfig",
    "_H3ConditionerArgsParser",
    "_accelerate_num_processes",
    "_build_report",
    "_dataset_source_label",
    "_default_dataset_cache_directory",
    "_effective_cache_preview_input",
    "_effective_gemma_safetensors",
    "_finite_float32",
    "_group_by_field",
    "_h3_cache_route_extra_args",
    "_h3_cache_route_settings",
    "_h3_conditioner_extra_args",
    "_h3_owned_2d_sds_conflict",
    "_h3_reference_timing_extra_args",
    "_h3_required_vaes",
    "_has_any_sample_prompts",
    "_has_cache_text_checkpoint",
    "_has_cache_text_gemma_source",
    "_has_full_finetune_checkpoint",
    "_has_inference_checkpoint",
    "_has_inference_gemma_source",
    "_has_inline_training_sample_prompts",
    "_has_remote_stage_server_checkpoint",
    "_has_text",
    "_has_training_checkpoint",
    "_has_training_gemma_source",
    "_make_issue",
    "_normalized_cli_args",
    "_parse_csv_ints",
    "_parse_remote_stage_specs",
    "_parse_reward_spec_for_validation",
    "_reference_modalities",
    "_resolve_project_path",
    "_reward_routes",
    "_split_cli_args",
    "_validate_dataset_entry",
    "_validate_extra_args",
    "_validate_gemma_quantization_combo",
    "_validate_generated_av_metrics",
    "_validate_h3_cache_image_sizing",
    "_validate_h3_cache_route_identity",
    "_validate_h3_cache_shards",
    "_validate_h3_dataset_entry",
    "_validate_h3_full_finetune_config",
    "_validate_sample_prompt_path",
    "argparse",
    "ast",
    "get_ltx2_training_network_module_default",
    "math",
    "parse_av_cross_grad_surgery_args",
    "parse_group_lr_scheduler_args",
    "parse_one_frame_options",
    "parse_reamplify_schedule",
    "parse_scale_schedule",
    "re",
    "shlex",
    "struct",
    "validate_cache_latents_config",
    "validate_cache_preview_config",
    "validate_cache_text_config",
    "validate_full_finetune_config",
    "validate_inference_config",
    "validate_process_config",
    "validate_reference_image_short_edge",
    "validate_reference_image_sizing",
    "validate_remote_stage_launcher_config",
    "validate_remote_stage_server_config",
    "validate_rl_config",
    "validate_slider_config",
    "validate_target_slot_indices",
    "validate_training_config",
]
