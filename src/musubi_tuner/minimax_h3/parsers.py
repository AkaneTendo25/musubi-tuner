"""CLI constructors shared by H3 entry points and dashboard validation."""

from __future__ import annotations

import argparse
from pathlib import Path

from musubi_tuner.training.parser_common import setup_parser_common
from musubi_tuner.minimax_h3.architecture import AUDIO_FLOW_SHIFT, VIDEO_FLOW_SHIFT
from musubi_tuner.minimax_h3.assets import default_text_encoder_assets
from musubi_tuner.minimax_h3.miowtion_fa4_backend import MIOWTION_BACKENDS
from musubi_tuner.minimax_h3.one_frame import H3_REFERENCE_ROUTES, H3_TARGET_NOISE_COUPLINGS
from musubi_tuner.minimax_h3.request import SUPPORTED_RATIOS
from musubi_tuner.minimax_h3.image_training import add_image_training_arguments
from musubi_tuner.minimax_h3.options import (
    REFERENCE_IMAGE_SHORT_EDGE,
    REFERENCE_IMAGE_SIZE_MODES,
    REFERENCE_VIDEO_SHORT_EDGE,
    REFERENCE_VIDEO_MAX_PIXELS,
    REFERENCE_VIDEO_FPS,
    TEACHER_PRIVILEGE_CHANNELS,
    MAX_ROLLOUT_WINDOW,
    H3_TEACHER_CONDITION_IDS,
    _H3_IMAGE_TIMESTEP_SAMPLING,
    _ROLLOUT_PROBABILITY_DEFAULT,
    _ROLLOUT_STEPS_DEFAULT,
    _ROLLOUT_WINDOW_DEFAULT,
    _ROLLOUT_INACTIVE_MODES,
    _ROLLOUT_INACTIVE_WEIGHT_DEFAULT,
    _ROLLOUT_INACTIVE_PROBABILITY_DEFAULT,
    _TEACHER_MATCH_SIGMA_MAX_DEFAULT,
    _TEACHER_MATCH_DC_WEIGHT_DEFAULT,
    _TEACHER_MATCH_MAG_WEIGHT_DEFAULT,
    _TEACHER_MATCH_PRESERVATION_WEIGHT_DEFAULT,
)
from musubi_tuner.training.text_cache_args import setup_parser_common as setup_text_cache_common


def _add_ref_compression(parser):
    def ratio(value):
        value = float(value)
        if not 0 < value <= 1:
            raise argparse.ArgumentTypeError("keep ratio must be in (0, 1]")
        return value

    parser.add_argument(
        "--h3_ref_visual_token_keep_ratio",
        type=ratio,
        default=1.0,
        help="Ref2VA LoRA/preview only. Fraction of encoded visual rows to retain (1 disables).",
    )
    parser.add_argument("--h3_ref_qwen_visual_keep_ratio", type=ratio, help="Override the Qwen visual fraction")
    parser.add_argument("--h3_ref_vae_visual_keep_ratio", type=ratio, help="Override the VAE reference fraction")
    parser.add_argument("--h3_ref_visual_token_compress_mode", choices=("drop", "merge"), default="merge")


def _add_visual_budget(parser: argparse.ArgumentParser) -> None:
    def nonnegative(value: str) -> int:
        budget = int(value)
        if budget < 0:
            raise argparse.ArgumentTypeError("visual token budget must be non-negative")
        return budget

    parser.add_argument(
        "--h3_text_visual_max_tokens",
        type=nonnegative,
        default=0,
        help="Total Qwen3-VL visual tokens per presentation, shared across images and temporal blocks before encoding. 0 disables the budget.",
    )


def setup_network_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--block_swap_pin_pool_blocks",
        type=int,
        default=1,
        help="CPU masters per pinned allocation for block-level H2D-only swap or the trainable ring (default: 1)",
    )
    parser.add_argument(
        "--resume_lr_policy",
        choices=("exact", "override_lr", "new_phase"),
        default="exact",
        help="On resume, restore saved rates and scheduler (exact), change rates at the saved schedule position "
        "(override_lr), or start the configured scheduler from scratch (new_phase).",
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
    parser.add_argument("--h3_teacher_conditions", choices=tuple(H3_TEACHER_CONDITION_IDS), default="first,last")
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
    _add_ref_compression(parser)
    _add_visual_budget(parser)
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
    parser.add_argument("--h3_async_sample_vae_device", help="Decode samples in a managed process on cpu or another GPU (cuda:1)")
    parser.add_argument("--h3_sample_vae_queue_dir", help="Write latent sample jobs for an independent VAE worker")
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
            "off by default. Run [B,1,S] key-validity padding masks as a flat flash-attn varlen call: each row's valid tokens are "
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
        "--h3_frozen_nvfp4_file",
        help="precalibrated frozen NVFP4 safetensors for this exact dense base",
    )
    parser.add_argument(
        "--h3_frozen_nvfp4",
        action="store_true",
        help="experimental frozen NVFP4 block weights for H2D-only whole-block or resident LoRA training",
    )
    parser.add_argument(
        "--h3_frozen_nvfp4_compute",
        choices=("bf16", "mxfp8", "w4a4_mxfp8", "w4a4"),
        default="bf16",
        help="LoRA compute for --h3_frozen_nvfp4 (faster low-bit modes are lossy and require native GPU support): 'bf16' (default, decode to BF16 GEMM), "
        "'mxfp8' (fused NVFP4->MXFP8 W8A8 forward+dX, 0 extra VRAM, SM100+/SM120+), "
        "'w4a4_mxfp8' (native W4A4 4/6 forward + fused MXFP8 dX, 0 extra VRAM), or "
        "'w4a4' (native W4A4 4/6 forward + W4A4 rht128 dX, fastest, 0 extra VRAM)",
    )
    parser.add_argument(
        "--h3_frozen_nvfp4_pack_mode",
        choices=("rtn", "four_over_six", "fp8_pm1"),
        default="rtn",
        help="online weight-only packing for --h3_frozen_nvfp4 (mutually exclusive with --h3_frozen_nvfp4_file): "
        "'rtn' (default, Comfy /6 RTN for bf16 or native 4/6 on SM100+), "
        "'four_over_six' (weight-only /6 vs /4), or "
        "'fp8_pm1' (+-1 FP8 ULP scale search around /6 and /4, zero runtime overhead)",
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
            "off by default. For ordinary LoRA without SDS, fuse BF16 LoRA up-projection and residual addition (org + (lx @ B^T) * scale) in a "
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
            "reduce memory traffic without extra quantization using the custom-op Triton kernel that fuses H3 "
            "QKV unpack, per-head Q/K RMSNorm, and split RoPE (eager and torch.compile, including trainable Q/K norms); "
            "on by default when Triton is available, and unsupported dtypes/shapes automatically use the eager/Inductor path"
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
            "reduce memory traffic without extra quantization using the Triton kernel that fuses each main-block RMSNorm with token-indexed AdaLN shift/scale; "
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
        help=(
            "Speed up 2D BF16 Adafactor updates with Triton (off, no additional quantization). Requires "
            "--fused_backward_pass and manual learning rate."
        ),
    )
    parser.add_argument(
        "--h3_fused_swiglu",
        dest="h3_fused_swiglu",
        action="store_true",
        default=None,
        help=(
            "reduce memory traffic without extra quantization using the Triton kernel for the SwiGLU activation in H3 main and token-refiner feed-forward layers; "
            "on by default when Triton is available, unsupported cases fall back safely and compiled blocks use "
            "their Inductor path"
        ),
    )
    parser.add_argument(
        "--h3_quartet2_ffn",
        action="store_true",
        help=(
            "Accelerate BF16 full training with lossy NVFP4 FFN projections (off by default). Requires native "
            "Quartet-II on supported Blackwell GPUs. No linear cache, fullgraph, chunking, frozen FFNs or keep=mlp."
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
        help="use BF16 for FFNs and enabled Quartet-II attention projections in the last N main blocks with --h3_quartet2_ffn",
    )
    parser.add_argument(
        "--h3_quartet2_mxfp8_tail",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Use higher precision MXFP8 before the BF16 tail (0 off, SM120 Quartet-II, combined tails <50). Covers FFNs "
            "and enabled Quartet-II QKV/output projections. Use --h3_attention_mxfp8 forward_dx_dw for MXFP8 weight "
            "gradients."
        ),
    )
    parser.add_argument(
        "--no_h3_fused_swiglu",
        dest="h3_fused_swiglu",
        action="store_false",
        help="disable the fused Triton SwiGLU kernel and always use the eager silu*gate pair",
    )
    parser.add_argument(
        "--h3_fused_trainable_adaln",
        action="store_true",
        help="Fuse eager CUDA indexed AdaLN and attention residuals with segmented FP32 gradient reductions.",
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
        "--h3_bf16_residual",
        action="store_true",
        help=(
            "keep the packed H3 residual stream and main-block RMSNorm outputs in BF16 under BF16 autocast when both "
            "hidden states and norm weights are BF16 (preserving FP32 RoPE cos/sin and final-layer norm); reduces "
            "checkpointed residual memory and elementwise traffic at the cost of BF16 residual rounding"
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
        help=(
            "Skip replay GEMMs for the first N blocks using pinned RAM (0 off, BF16 lossless). Requires checkpointing, "
            "keep=none and BF16 full training or BF16/frozen NVFP4 LoRA. No CPU offload, fullgraph, chunking, "
            "Quartet-II or fused BF16 LoRA. Dense MXFP8 requires fc1."
        ),
    )
    parser.add_argument(
        "--h3_linear_cache_dtype",
        choices=("bf16", "fp8"),
        default="bf16",
        help=(
            "Store cached activations as lossless bf16 (default) or lossy fp8 with FP32 scales per 128 values to reduce "
            "host RAM and PCIe traffic. fp8 requires --h3_linear_cache_blocks > 0."
        ),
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
        "--h3_activation_offload_max_pinned_mb",
        type=float,
        default=None,
        help="Limit the reusable pinned activation pool in MiB. Excess saves use temporary pageable memory.",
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
        "--h3_miowtion_backend",
        choices=MIOWTION_BACKENDS,
        default="flex",
        help="Miowtion attention backend. auto tries optional FA4 and falls back to FlexAttention. fa4 requires FA4.",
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
        "--h3_attention_kernel",
        choices=("default", "sm120_fp8", "sm120_fp8_hadamard"),
        default="default",
        help=(
            "Default uses the standard backend. For faster SM120 dense attention prefer lossy sm120_fp8_hadamard. "
            "Experimental sm120_fp8 without rotation degrades convergence. Requires SDPA, Triton TMA and keep=none. No "
            "INT8, sparse, packing or auto-dispatch/autotune. Native SM120a PTX backward is automatic on Linux "
            "SM120/121 with nvcc. Triton fallback or force it with H3_FP8_ATTN_NATIVE_BWD=0."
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


def create_network_parser() -> argparse.ArgumentParser:
    return setup_network_parser(setup_parser_common())


def setup_fft_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = setup_network_parser(parser)
    parser.add_argument(
        "--h3_quartet2_attention",
        action="store_true",
        default=False,
        help=(
            "Extend native Quartet-II NVFP4 to QKV and output projections (lossy, off). Requires --h3_quartet2_ffn, "
            "keep=none or attention and no BF16 TMA dW. Explicit MXFP8 projection modes require a positive MXFP8 tail."
        ),
    )
    parser.add_argument(
        "--h3_quartet2_replay_cache",
        type=str,
        default="",
        metavar="SPEC",
        help=(
            "Opt-in GPU cache of forward Quartet-II projection outputs to skip replay GEMMs during gradient "
            "checkpointing (off by default). Comma-separated NAME:BLOCKS entries such as 'fc2:46,out:46' or "
            "'fc2:46,out:46,qkv:10' (names: fc1, fc2, qkv, out; counts 0..50). Uses extra VRAM; requires --h3_quartet2_ffn."
        ),
    )
    parser.add_argument(
        "--h3_resume_precision_transition",
        choices=("bf16_to_quartet2", "quartet2_to_bf16"),
        default=None,
        help="Change FFN precision on local dense resume. Quartet-II starts at invocation zero using the run seed and saved global step (each defaults to zero).",
    )
    parser.description = "Full-parameter BF16 training for MiniMax H3 FL2VA and Ref2VA"
    parser.add_argument("--full_fp16", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--full_bf16", action="store_true", help="train MiniMax H3 weights directly in BF16")
    parser.add_argument(
        "--h3_apollo_mini",
        action="store_true",
        help="use experimental APOLLO-Mini on supported dense BF16 matrices; requires --adafactor_triton",
    )
    parser.add_argument(
        "--h3_attention_mxfp8",
        choices=("off", "forward", "forward_dx", "forward_dx_tma_qkv_dw", "forward_dx_dw"),
        default="off",
        help="experimental SM120 MXFP8 QKV and output projections for BF16 full fine-tuning (forward_dx_dw adds independent-seed stochastic-rounded MXFP8 weight gradients)",
    )
    parser.add_argument(
        "--h3_bf16_tma_dw",
        action="store_true",
        help="use SM120 BF16 TMA weight-gradient kernel (128x128x32) for eligible main-block Linear projections (QKV/Out/FC1/FC2) during BF16 full fine-tuning",
    )
    parser.add_argument(
        "--skip_final_save",
        action="store_true",
        help="skip automatic final weights and training state, including dashboard stop; periodic saves and explicit save-and-stop requests still save",
    )
    parser.add_argument(
        "--block_swap_trainable_ring",
        action="store_true",
        help="stream trainable blocks through a coalesced pinned-memory GPU ring; requires fused backward",
    )
    parser.add_argument(
        "--h3_defer_ring_writeback",
        action="store_true",
        help="delay a completed trainable ring's last writeback until the next block traversal",
    )
    parser.add_argument(
        "--h3_split_trainable_ring",
        action="store_true",
        help="use separate H2D and D2H streams with displaced prefetch in the three-slot trainable ring",
    )
    parser.add_argument(
        "--h3_sequential_draws", type=int, default=0, help="Draw K>=2 timesteps per clip in one cache-free block traversal"
    )
    parser.add_argument("--h3_pack_clips", action="store_true", help="Pack distinct video batch items with isolated attention")
    parser.add_argument(
        "--h3_pack_tokens", type=int, default=0, help="Fixed total token capacity for --h3_pack_clips (0 uses exact length)"
    )
    parser.add_argument(
        "--h3_block_stationary_batch",
        action="store_true",
        help="Run distinct batch items through one block-stationary forward_fused traversal to amortize weight H2D",
    )
    parser.add_argument(
        "--h3_multi_timestep_per_clip",
        action="store_true",
        help="train on two independent noise and timestep draws per clip in one update",
    )
    parser.add_argument(
        "--h3_short_batch_swap",
        type=int,
        nargs=2,
        metavar=("SWAP", "MAX_LATENT_FRAMES"),
        help=(
            "Reduce PCIe traffic without changing math by keeping more blocks in VRAM on short videos (off). Requires a "
            "trainable ring, smaller positive swap count, positive latent-frame limit, all blocks checkpointed and one "
            "microbatch per step."
        ),
    )
    parser.add_argument(
        "--h3_immiscible",
        action="store_true",
        help="assign existing video noise draws by minimum Euclidean distance for batch size 1 or 2",
    )
    parser.add_argument(
        "--h3_freeze_blocks",
        type=str,
        default=None,
        help="transformer blocks kept frozen, e.g. 0-19,45; they are saved unchanged",
    )
    parser.add_argument(
        "--h3_freeze_params",
        type=str,
        nargs="+",
        default=None,
        help="regexes (re.search) over transformer parameter names to keep frozen, e.g. adaln_proj",
    )
    parser.add_argument(
        "--mem_eff_save",
        action="store_true",
        help="stream the full checkpoint tensor-by-tensor instead of cloning the model in host memory (default)",
    )
    parser.add_argument(
        "--no_mem_eff_save",
        dest="mem_eff_save",
        action="store_false",
        help="write the checkpoint with the ordinary safetensors writer instead of the streaming writer",
    )
    parser.add_argument("--debug_no_save_weights", action="store_true", help=argparse.SUPPRESS)
    parser.set_defaults(
        network_module=None,
        mixed_precision="bf16",
        full_bf16=True,
        optimizer_type="Adafactor",
        optimizer_args=["scale_parameter=False", "relative_step=False", "warmup_init=False"],
        learning_rate=1e-6,
        lr_scheduler="constant_with_warmup",
        max_grad_norm=0.0,
        gradient_checkpointing=True,
        fused_backward_pass=True,
        mem_eff_save=True,
        output_name="minimax_h3_full_finetune",
    )
    return parser


def create_fft_parser() -> argparse.ArgumentParser:
    return setup_fft_parser(setup_parser_common())


def setup_slider_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = setup_network_parser(parser)
    parser.add_argument("--slider_config", type=str, required=True, help="H3 slider TOML configuration")
    return parser


def create_slider_parser() -> argparse.ArgumentParser:
    return setup_slider_parser(setup_parser_common())


def setup_learned_context_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = setup_network_parser(parser)
    parser.description = "Train a ComfyUI-compatible MiniMax H3 learned context"
    parser.add_argument("--h3_learned_context_init", type=Path, help="saved H3 learned context to continue training")
    parser.add_argument(
        "--h3_learned_context_init_prompt",
        type=str,
        help="encode this prompt once with frozen Qwen and use its complete hidden-state sequence as initialization",
    )
    parser.add_argument(
        "--h3_learned_context_composition",
        choices=("prepend", "replace"),
        default="prepend",
        help="prepend the context to the cached caption, or replace the caption with the context",
    )
    parser.set_defaults(
        network_module=None,
        network_dim=None,
        network_alpha=None,
        learning_rate=1e-4,
        optimizer_type="AdamW",
        lr_scheduler="constant",
        gradient_checkpointing=True,
        output_name="h3_learned_context",
        save_precision="bf16",
    )
    return parser


def create_learned_context_parser() -> argparse.ArgumentParser:
    return setup_learned_context_parser(setup_parser_common())


def create_inference_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniMax H3 local inference entrypoint")
    parser.add_argument("--model", type=Path, required=True, help="Local H3 checkpoint directory, index, or safetensors file")
    parser.add_argument("--text_encoder", type=Path, help="Qwen3-VL H3 BF16 checkpoint or component directory")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=default_text_encoder_assets(),
        help="H3 tokenizer/processor directory; defaults to the metadata bundled with Musubi",
    )
    parser.add_argument("--vae", type=Path, help="MiniMax H3 video VAE checkpoint or component directory")
    parser.add_argument("--audio_vae", type=Path, help="MiniMax H3 audio VAE checkpoint or component directory")
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from_file", type=Path, help="generate each prompt line into the output directory")
    parser.add_argument("--duration", type=int, default=5)
    parser.add_argument("--frame_count", type=int, help="explicit pixel-frame count; 1 enables one-frame generation")
    parser.add_argument("--ratio", choices=SUPPORTED_RATIOS, default="16:9")
    parser.add_argument("--height", type=int, help="explicit non-native canvas height; requires --width")
    parser.add_argument("--width", type=int, help="explicit non-native canvas width; requires --height")
    parser.add_argument("--steps", type=int, default=20, help="sigma grid points, including terminal zero")
    parser.add_argument(
        "--sampler",
        choices=("euler", "sde", "res_2s", "res_2m"),
        default="euler",
        help="FL2VA solver; res_2s adds an interior model evaluation on non-degenerate steps",
    )
    parser.add_argument(
        "--base_schedule",
        "--base-schedule",
        choices=("linear", "beta", "beta57"),
        default="linear",
        help="FL2VA spacing of unshifted sigma points before the modality-specific flow shifts",
    )
    parser.add_argument(
        "--sde_eta",
        "--sde-eta",
        type=float,
        default=0.0,
        help="fresh-noise share for --sampler sde in [0, 1]; 0 is deterministic",
    )
    parser.add_argument(
        "--video_shift",
        "--video-shift",
        type=float,
        default=VIDEO_FLOW_SHIFT,
        help=f"FL2VA video flow shift; the released value is {VIDEO_FLOW_SHIFT:g}",
    )
    parser.add_argument(
        "--audio_shift",
        "--audio-shift",
        type=float,
        default=AUDIO_FLOW_SHIFT,
        help=f"FL2VA audio flow shift; the released value is {AUDIO_FLOW_SHIFT:g}",
    )
    parser.add_argument(
        "--res_c2",
        "--res-c2",
        type=float,
        default=0.5,
        help="interior lambda-space node for --sampler res_2s in (0, 1]",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--first_frame")
    parser.add_argument("--last_frame")
    parser.add_argument(
        "--condition_image",
        action="append",
        default=[],
        help="ordered one-frame FL2VA control; repeatable",
    )
    parser.add_argument(
        "--one_frame",
        nargs="?",
        const="",
        default=None,
        metavar="target_index=N,control_index=A;B",
        help=(
            "generate one latent frame with optional 24 fps timeline placement; target_indices=A;B;... generates one "
            "target slot per signed index in one joint pass and saves <output stem>_<slot>_index<index> images"
        ),
    )
    parser.add_argument(
        "--h3_target_noise_coupling",
        choices=H3_TARGET_NOISE_COUPLINGS,
        default="independent",
        help="initial noise of one-frame target slots: an independent draw per slot, or slot 0's draw shared by all",
    )
    parser.add_argument(
        "--h3_reference_route",
        choices=H3_REFERENCE_ROUTES,
        default="dual",
        help=(
            "where one-frame condition images or image references are shown: dual (released: Qwen3-VL and DiT), "
            "qwen_image_only, dit_latent_only, or text_only; match the route the LoRA was trained with"
        ),
    )
    parser.add_argument(
        "--h3_image_mode",
        choices=("none", "first", "first_last"),
        default="none",
        help="generate a still image with one first-frame control or separate first/last controls",
    )
    parser.add_argument("--h3_image_frame_count", type=int, default=5)
    parser.add_argument("--h3_select_frame", type=int, default=0)
    _add_ref_compression(parser)
    _add_visual_budget(parser)
    parser.add_argument("--h3_text_visual_max_pixels", type=int, default=0)
    parser.add_argument(
        "--keyframe",
        action="append",
        default=[],
        metavar="INDEX:PATH",
        help=(
            "condition latent frame INDEX on an image, repeatable; negative indices count from the end. "
            "May be combined with Ref2VA reference media"
        ),
    )
    parser.add_argument("--reference_image", action="append", default=[])
    parser.add_argument("--reference_video", action="append", default=[])
    parser.add_argument("--reference_audio", action="append", default=[])
    parser.add_argument(
        "--guide_image",
        action="append",
        default=[],
        metavar="PIXEL_FRAME:PATH",
        help="anchor an image at an arbitrary pixel frame; repeatable, negative frames count from the end",
    )
    parser.add_argument(
        "--guide_video",
        action="append",
        default=[],
        metavar="PIXEL_FRAME:PATH",
        help="anchor a short 24-fps guide video at a pixel frame; repeatable, negative frames count from the end",
    )
    parser.add_argument(
        "--guide_audio",
        action="append",
        default=[],
        metavar="PIXEL_FRAME:PATH",
        help="anchor guide audio at a pixel frame; pair with --guide_video at the same frame for an AV guide",
    )
    parser.add_argument(
        "--reference_image_short_edge",
        type=int,
        default=REFERENCE_IMAGE_SHORT_EDGE,
        help=("scale every reference image so its short edge reaches this many pixels; match the value the LoRA was trained with"),
    )
    parser.add_argument(
        "--reference_image_size_mode",
        choices=REFERENCE_IMAGE_SIZE_MODES,
        default="short_edge",
        help="reference-image sizing strategy; target_area matches the output canvas area",
    )
    parser.add_argument(
        "--reference_image_max_pixels",
        type=int,
        default=0,
        help="optional target-area reference pixel cap; 0 uses the output canvas area",
    )
    parser.add_argument("--reference_video_short_edge", type=int, default=REFERENCE_VIDEO_SHORT_EDGE)
    parser.add_argument("--reference_video_max_pixels", type=int, default=REFERENCE_VIDEO_MAX_PIXELS)
    parser.add_argument(
        "--reference_video_fps", type=float, default=0.0, help="reference-video source sampling fps; 0 uses legacy truncation"
    )
    parser.add_argument(
        "--h3_reference_video_stride_rope",
        action="store_true",
        help="use source-time RoPE for sampled reference videos; match the setting used in training",
    )
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--fp8_base", action="store_true", help="use weight-only scaled FP8 transformer blocks")
    parser.add_argument(
        "--int8_convrot_base",
        action="store_true",
        help="load the pruned Comfy INT8 ConvRot transformer",
    )
    parser.add_argument(
        "--text_encoder_quantization",
        choices=("none", "int8", "nf4", "nvfp4", "nvfp4_awq"),
        default="none",
        help="quantize the Qwen3-VL conditioner while encoding the prompt",
    )
    parser.add_argument(
        "--h3_text_encoder_blocks_to_stream",
        type=int,
        default=0,
        help="stream this many of the 50 frozen Qwen3-VL layers from CPU while encoding prompts (CUDA only)",
    )
    parser.add_argument(
        "--h3_nvfp4_scaled_mm",
        "--nvfp4_scaled_mm",
        action="store_true",
        help="use Blackwell W4A4 scaled_mm for a native NVFP4/AWQ text encoder (PyTorch 2.10+)",
    )
    parser.add_argument("--blocks_to_swap", type=int, default=0)
    parser.add_argument("--block_swap_h2d_only", action="store_true")
    parser.add_argument("--block_swap_ring_size", type=int, default=2)
    parser.add_argument("--block_swap_granularity", choices=("block", "layer"), default="block")
    parser.add_argument("--use_pinned_memory_for_block_swap", action="store_true")
    parser.add_argument("--lora_weight", type=Path, action="append", default=[])
    parser.add_argument("--lora_multiplier", type=float, action="append", default=[])
    parser.add_argument(
        "--h3_learned_context",
        type=Path,
        action="append",
        default=[],
        help="ComfyUI-compatible H3 learned context; repeat to prepend multiple contexts in command-line order",
    )
    parser.add_argument(
        "--h3_learned_context_multiplier",
        type=float,
        action="append",
        default=[],
        help=(
            "scale the corresponding learned context; omitted values default to 1, zero disables that context, "
            "and negative values are experimental rather than a guaranteed inverse"
        ),
    )
    parser.add_argument(
        "--h3_learned_context_composition",
        choices=("prepend", "replace"),
        default="prepend",
        help="prepend the context to Qwen output, or replace the prompt conditioning with the context",
    )
    parser.add_argument(
        "--first_pass_scale",
        type=float,
        default=0.0,
        help=(
            "run a first pass at this fraction of the canvas, then refine at full size. Off by default. "
            "Speed adapters trade motion for steps, so the first pass runs without them and settles the "
            "motion, and the adapter is applied to the refinement that only sharpens"
        ),
    )
    parser.add_argument(
        "--first_pass_steps",
        type=int,
        default=0,
        help="steps for the first pass; defaults to --steps",
    )
    parser.add_argument(
        "--second_pass_strength",
        type=float,
        default=0.5,
        help=(
            "share of the schedule the refinement walks, the usual image-to-image meaning: 1.0 repeats the "
            "whole schedule, 0.5 runs its later half"
        ),
    )
    parser.add_argument(
        "--latent_upscaler",
        type=Path,
        default=None,
        help=(
            "trained latent upscaler weights. H3 is trained at one megapixel and adds no detail above it, "
            "so a larger canvas needs a second model; doing it in latent space keeps speech and lip "
            "movement intact, which a round trip out to pixels does not"
        ),
    )
    parser.add_argument(
        "--latent_upscale_scale",
        type=float,
        default=1.0,
        help="how much to enlarge the finished latent with --latent_upscaler; 1.0 leaves it alone",
    )
    parser.add_argument(
        "--first_pass_lora",
        action="store_true",
        help="also apply the adapters to the first pass, which the two-pass split exists to avoid",
    )
    parser.add_argument(
        "--h3_null_guidance_scale",
        type=float,
        default=0.0,
        help=(
            "classifier-free guidance at sampling time against the BASE checkpoint's empty-prompt branch: each step "
            "runs the prompted forward with the adapters and a null-prompt forward with the adapters off, and combines "
            "them as null + scale * (prompted - null). Restores amplification an adapter trained with a plain data loss "
            "lost (its field settles near 1/w of the base's; a scale near w brings it back). Two forwards per step. "
            "Needs --lora_weight. 0 (default) samples the prompted branch only"
        ),
    )
    parser.add_argument("--compile", action="store_true", help="regionally compile H3 transformer blocks")
    parser.add_argument("--compile_backend", default="inductor")
    parser.add_argument(
        "--compile_mode",
        default="max-autotune-no-cudagraphs",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
    )
    parser.add_argument("--compile_dynamic", choices=("true", "false", "auto"))
    parser.add_argument("--compile_fullgraph", action="store_true")
    parser.add_argument("--compile_cache_size_limit", type=int)
    parser.add_argument("--compile_auto_cache_size_limit", action="store_true")
    parser.add_argument("--compile_fallback_to_eager", action="store_true")
    parser.add_argument("--inductor_config", nargs="*", default=[])
    parser.add_argument("--h3_fused_qk_norm_rope", action="store_true")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Validate inputs and print checkpoint tensor metadata without loading weights or running inference",
    )
    return parser


def setup_text_cache_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.description = "Cache MiniMax H3 conditioning with Musubi's dataset and cache pipeline"
    parser.add_argument("--text_encoder", type=Path, required=True, help="H3 Qwen3-VL checkpoint or Comfy model directory")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=default_text_encoder_assets(),
        help="H3 tokenizer/processor directory; defaults to the metadata bundled with Musubi",
    )
    parser.add_argument(
        "--reference_image_size_mode",
        choices=REFERENCE_IMAGE_SIZE_MODES,
        default="short_edge",
        help="Ref2VA image sizing: released short-edge preprocessing or target-bucket area matching",
    )
    parser.add_argument(
        "--reference_image_max_pixels",
        type=int,
        default=0,
        help="optional target-area reference pixel cap; 0 uses the target bucket area",
    )
    parser.add_argument(
        "--task",
        choices=("t2va", "i2va", "fl2va", "l2va", "ref2va", "ref2va_omni"),
        default="t2va",
        help=(
            "conditioning presentation: text only, first-frame I2V, first+last-frame FL2VA, last-frame L2V, "
            "strict ordered references, or experimental zero-or-more Ref2VA references"
        ),
    )
    parser.add_argument("--text_encoder_dtype", default="bfloat16")
    parser.add_argument(
        "--teacher_conditions",
        choices=tuple(H3_TEACHER_CONDITION_IDS),
        default=None,
        help="also cache a privileged teacher presentation for T2VA: first,last, ref, or subject_ref",
    )
    parser.add_argument(
        "--text_encoder_quantization",
        choices=("none", "int8", "nf4", "nvfp4", "nvfp4_awq"),
        default="none",
        help=(
            "text-encoder weight mode: INT8/NF4 or NVFP4 W4A16 quantize the BF16 checkpoint while loading; "
            "NVFP4_AWQ loads the matching pre-quantized Comfy-Org checkpoint directly"
        ),
    )
    parser.add_argument(
        "--h3_max_caption_tokens",
        type=int,
        default=0,
        help="optionally truncate only caption text to this many tokens; 0 keeps the full caption",
    )
    parser.add_argument(
        "--h3_text_encoder_blocks_to_stream",
        type=int,
        default=0,
        help="stream this many of the 50 frozen Qwen3-VL layers from CPU during encoding (CUDA only)",
    )
    parser.add_argument(
        "--h3_nvfp4_scaled_mm",
        "--nvfp4_scaled_mm",
        action="store_true",
        help="use Blackwell W4A4 scaled_mm for a native NVFP4/AWQ text encoder (PyTorch 2.10+)",
    )
    parser.add_argument(
        "--reference_image_short_edge",
        type=int,
        default=REFERENCE_IMAGE_SHORT_EDGE,
        help=(
            "scale every Ref2VA reference image so its short edge reaches this many pixels before it is presented to "
            "the understanding encoder; keep it equal to the value given to latent caching"
        ),
    )
    parser.add_argument(
        "--reference_video_short_edge",
        type=int,
        default=REFERENCE_VIDEO_SHORT_EDGE,
        help="Ref2VA reference-video short edge; keep it equal to latent caching",
    )
    parser.add_argument(
        "--reference_video_max_pixels",
        type=int,
        default=REFERENCE_VIDEO_MAX_PIXELS,
        help="maximum pixels per Ref2VA reference-video frame; keep it equal to latent caching",
    )
    parser.add_argument(
        "--reference_video_fps",
        type=float,
        default=REFERENCE_VIDEO_FPS,
        help=(
            "subsample every Ref2VA reference video to this many frames per source second; 0 (default) keeps the "
            "released truncation. Keep it equal to latent caching and training"
        ),
    )
    parser.add_argument(
        "--h3_keyframe_visuals",
        type=str,
        default="",
        help=(
            "EXPERIMENTAL: comma-separated target-video frames -- 'first', 'last', or a frame index -- presented to "
            "the Qwen3-VL conditioner as picture spans, so a --task t2va cache shows the conditioner the frames "
            "--h3_keyframe_anchors will pin at training time. --task t2va only"
        ),
    )
    parser.add_argument(
        "--h3_qwen_control_dropout",
        action="store_true",
        help=(
            "EXPERIMENTAL: also cache the control-free presentation of every item that carries qwen_control_* assets, "
            "so training can drop the controls per step with --h3_qwen_control_dropout_rate"
        ),
    )
    parser.add_argument(
        "--cache_guidance_empty",
        action="store_true",
        help="also cache H3's empty-text conditioning for the optional guidance-consistent training objective",
    )
    parser.add_argument("--h3_dop_trigger", type=str, default="", help="standalone trigger replaced in the cached DOP caption")
    parser.add_argument("--h3_dop_class_prompt", type=str, default="", help="class phrase substituted for --h3_dop_trigger")
    parser.add_argument(
        "--h3_dop_caption_mode",
        type=str,
        default="class",
        choices=["class", "bare"],
        help="how the DOP caption is derived: class replaces the trigger with --h3_dop_class_prompt, bare removes it",
    )
    parser.add_argument(
        "--h3_reference_route",
        choices=H3_REFERENCE_ROUTES,
        default="dual",
        help=(
            "where one-frame timed controls and Ref2VA image references are shown: dual (released: Qwen3-VL and DiT), "
            "qwen_image_only, dit_latent_only, or text_only. The Qwen3-VL half is fixed here; pass the same route to "
            "training and inference"
        ),
    )
    _add_visual_budget(parser)
    add_image_training_arguments(parser, text_visual=True)
    return parser


def create_text_cache_parser() -> argparse.ArgumentParser:
    return setup_text_cache_parser(setup_text_cache_common())
