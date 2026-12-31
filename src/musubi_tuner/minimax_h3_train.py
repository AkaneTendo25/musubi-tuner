from __future__ import annotations

import argparse
import logging
import re
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import save_file

from musubi_tuner.minimax_h3.parsers import create_fft_parser as create_parser
from musubi_tuner.minimax_h3.parsers import setup_fft_parser as setup_parser  # noqa: F401 - public CLI API
from musubi_tuner.minimax_h3.options import parse_block_spec as parse_block_spec, compile_freeze_patterns as compile_freeze_patterns
from musubi_tuner.minimax_h3.adaln_lowrank import ADALN_INFIX, TABLE_KEY
from musubi_tuner.minimax_h3.model_loader import infer_transformer_config, resolve_transformer_checkpoint
from musubi_tuner.minimax_h3.weights import CheckpointInspectionError
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, read_config_from_file
from musubi_tuner.training.sampling_prompts import should_sample_images
from musubi_tuner.utils.safetensors_utils import mem_eff_save_file

logger = logging.getLogger(__name__)


def _match_immiscible_noise(video: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Assign the existing video noise draws by minimum total Euclidean distance."""
    if not isinstance(video, torch.Tensor) or not isinstance(noise, torch.Tensor):
        raise ValueError("--h3_immiscible requires video latents and noise as tensors")
    if video.layout != torch.strided or noise.layout != torch.strided:
        raise ValueError("--h3_immiscible requires strided video latents and noise")
    if video.ndim != 5 or video.shape != noise.shape:
        raise ValueError("--h3_immiscible requires matching homogeneous video latents and noise [B,C,T,H,W]")
    if video.shape[0] not in (1, 2):
        raise ValueError("--h3_immiscible supports video batch sizes 1 or 2 only")
    if any(size == 0 for size in video.shape[1:]):
        raise ValueError("--h3_immiscible requires nonempty video latent dimensions")
    if video.device != noise.device:
        raise ValueError("--h3_immiscible requires video latents and noise on the same device")
    if not video.is_floating_point() or not noise.is_floating_point():
        raise ValueError("--h3_immiscible requires floating-point video latents and noise")
    if video.shape[0] == 1:
        return noise

    # Tile the feature dimension so even low-precision clips need only bounded
    # FP32 scratch. Dot products avoid autocast/TF32 matrix multiplication.
    data, draws = video.flatten(1), noise.flatten(1)
    tile = 1 << 18
    totals = torch.zeros(8, device=video.device, dtype=torch.float32)
    for start in range(0, data.shape[1], tile):
        a, b = data[:, start : start + tile].float().unbind()
        c, d = draws[:, start : start + tile].float().unbind()
        totals.add_(torch.stack([a.dot(a), b.dot(b), c.dot(c), d.dot(d), a.dot(c), a.dot(d), b.dot(c), b.dot(d)]))
    del a, b, c, d
    scales = totals[:2, None] + totals[None, 2:4]
    distances = (scales - 2 * totals[4:].view(2, 2)).clamp_min_(0).sqrt_()
    identity = distances[0, 0] + distances[1, 1]
    swapped = distances[0, 1] + distances[1, 0]
    # Cancellation can turn either a tie or a small advantage into its opposite.
    # Resolve ambiguous costs with the original FP32 reduction, one row at a
    # time. Keep the decision on device (no scalar readback on CUDA).
    uncertainty = scales * (64 * torch.finfo(torch.float32).eps)
    margin = (uncertainty / distances.maximum(uncertainty.sqrt())).sum()
    ambiguous = ~((identity - swapped).abs() > margin)
    swap = swapped < identity
    if video.device.type != "cpu" or torch.equal(ambiguous, torch.ones_like(ambiguous)):
        # Eager CUDA evaluates both choices to avoid a host synchronization.
        # Reuse a single row for all four reductions, never a batch-sized buffer.
        row = torch.empty(data.shape[1], dtype=torch.float32, device=data.device)

        def direct(i, j):
            row.copy_(data[i])
            return row.sub_(draws[j].float() if draws.dtype == torch.float64 else draws[j]).norm()

        direct_swap = direct(0, 1) + direct(1, 0) < direct(0, 0) + direct(1, 1)
        swap = torch.where(ambiguous, direct_swap, swap)
    order = torch.arange(2, device=noise.device) ^ swap.long()
    return noise.index_select(0, order)


def freeze_transformer_parameters(
    transformer: torch.nn.Module, freeze_blocks: str | None, freeze_params: Sequence[str] | None
) -> tuple[int, int]:
    """Turn off gradients for the selected blocks and parameter-name patterns.

    Names are those of ``transformer.named_parameters()`` (``blocks.12.attn.qkv_proj.weight``);
    patterns use ``re.search``. A block index outside the model, or a pattern that matches
    nothing, is an error: a typo would otherwise train the whole model silently.
    Returns (frozen tensors, frozen elements).
    """
    blocks: set[int] = set()
    if freeze_blocks:
        blocks = parse_block_spec(freeze_blocks)
        num_blocks = len(transformer.blocks)
        outside = sorted(index for index in blocks if index >= num_blocks)
        if outside:
            raise ValueError(f"--h3_freeze_blocks names blocks {outside}, but the model has {num_blocks} (0-{num_blocks - 1})")
    patterns = compile_freeze_patterns(freeze_params)
    matched = [False] * len(patterns)
    block_name = re.compile(r"^blocks\.(\d+)\.")
    frozen_tensors = frozen_elements = 0
    for name, parameter in transformer.named_parameters():
        match = block_name.match(name)
        freeze = match is not None and int(match.group(1)) in blocks
        for index, pattern in enumerate(patterns):
            if pattern.search(name):
                matched[index] = True
                freeze = True
        if freeze and parameter.requires_grad:
            parameter.requires_grad_(False)
            frozen_tensors += 1
            frozen_elements += parameter.numel()
    unmatched = [pattern.pattern for pattern, hit in zip(patterns, matched) if not hit]
    if unmatched:
        raise ValueError(f"--h3_freeze_params patterns match no transformer parameter: {unmatched}")
    return frozen_tensors, frozen_elements


class MiniMaxH3FullFinetuneModule(torch.nn.Module):
    """Adapter between the shared trainer lifecycle and dense H3 parameters."""

    def __init__(self, transformer: torch.nn.Module, *, save_weights: bool = True, mem_eff_save: bool = True) -> None:
        super().__init__()
        self.transformer = transformer
        self._save_weights = save_weights
        self._mem_eff_save = mem_eff_save

    def forward(self, *args, **kwargs):
        return self.transformer(*args, **kwargs)

    def prepare_optimizer_params(self, unet_lr: float, **_kwargs):
        name_and_params = [(name, parameter) for name, parameter in self.transformer.named_parameters() if parameter.requires_grad]
        if not name_and_params:
            raise ValueError("no trainable MiniMax H3 transformer parameters were found")
        return [{"params": [parameter for _, parameter in name_and_params], "lr": unet_lr}], ["transformer"]

    def prepare_grad_etc(self, _transformer) -> None:
        self.train()

    def on_epoch_start(self, _transformer) -> None:
        self.train()

    def on_step_start(self) -> None:
        pass

    def get_trainable_params(self):
        return (parameter for parameter in self.transformer.parameters() if parameter.requires_grad)

    def apply_max_norm_regularization(self, *_args, **_kwargs):
        raise ValueError("--scale_weight_norms is not supported by MiniMax H3 full fine-tuning")

    def save_weights(self, file: str, dtype: torch.dtype | None, metadata: dict | None) -> None:
        if not self._save_weights:
            logger.warning("Skipping MiniMax H3 dense checkpoint write because --debug_no_save_weights is set")
            return
        offloader = getattr(self.transformer, "offloader", None)
        synchronize = getattr(offloader, "synchronize", None)
        if callable(synchronize):
            synchronize()
        state_dict = self.transformer.state_dict()
        if any("_orig_mod." in key for key in state_dict):
            state_dict = {key.replace("_orig_mod.", ""): value for key, value in state_dict.items()}
        if dtype not in (None, torch.bfloat16):
            raise ValueError("MiniMax H3 dense checkpoints can only be saved in native BF16 precision")
        if self._mem_eff_save:
            mem_eff_save_file(state_dict, file, metadata)
        else:
            # ``save_file`` needs the whole checkpoint contiguous in host memory,
            # but it is the reference writer: keep it available for users who hit
            # a problem with the streaming path.
            save_file(state_dict, file, metadata)


class MiniMaxH3Trainer(MiniMaxH3NetworkTrainer):
    """Full-parameter BF16 MiniMax H3 trainer with fused Adafactor updates."""

    def should_save_final_checkpoint(self, args: argparse.Namespace) -> bool:
        return not getattr(args, "skip_final_save", False)

    def _validate_full_finetune_args(self, args: argparse.Namespace) -> None:
        from musubi_tuner.minimax_h3.ref_token_compress import RefVisualCompression

        transition = getattr(args, "h3_resume_precision_transition", None)
        if transition is not None:
            if (
                not getattr(args, "resume", None)
                or getattr(args, "resume_from_huggingface", False)
                or not Path(args.resume).is_dir()
            ):
                raise ValueError("--h3_resume_precision_transition requires an explicit local --resume directory")
            if getattr(args, "resume_as_new_shard", False):
                raise ValueError("--h3_resume_precision_transition conflicts with --resume_as_new_shard")
            expected = "bf16_to_quartet2" if getattr(args, "h3_quartet2_ffn", False) else "quartet2_to_bf16"
            if transition != expected:
                raise ValueError("--h3_resume_precision_transition direction conflicts with --h3_quartet2_ffn")
            # _init_session randomizes an omitted seed after validation.
            self._transition_seed = getattr(args, "seed", None)

        if getattr(args, "h3_miowtion_backend", "flex") != "flex":
            raise ValueError("--h3_miowtion_backend auto and fa4 are unavailable in dense FFT")
        if RefVisualCompression.from_args(args) != RefVisualCompression():
            raise ValueError("Ref2VA visual token compression is non-dense and LoRA/inference-only, forbidden in FFT")
        if getattr(args, "h3_adapter_ema_decay", 0.0) > 0 or getattr(args, "h3_validate_ema", False):
            raise ValueError("--h3_adapter_ema_decay and --h3_validate_ema require LoRA adapters, unavailable in dense FFT")
        self._validate_fused_precision(args)
        draws = getattr(args, "h3_sequential_draws", 0)
        packing = getattr(args, "h3_pack_clips", False)
        block_stationary = getattr(args, "h3_block_stationary_batch", False)
        capacity = getattr(args, "h3_pack_tokens", 0)
        if capacity < 0 or (capacity and not packing):
            raise ValueError("--h3_pack_tokens requires --h3_pack_clips and a nonnegative capacity")
        if packing and getattr(args, "h3_caption_dropout_rate", 0.0) > 0:
            raise ValueError("--h3_pack_clips requires --h3_caption_dropout_rate 0")
        if packing and (
            getattr(args, "h3_block_sparse_kv_fraction", 0) > 0
            or getattr(args, "h3_block_sparse_threshold", 0) > 0
            or getattr(args, "h3_sparse_router", False)
            or getattr(args, "h3_sparse_teacher_loss_weight", 0) > 0
            or getattr(args, "h3_miowtion_predictor", None)
            or getattr(args, "h3_int8_attention", "off") == "train"
        ):
            raise ValueError("--h3_pack_clips is incompatible with sparse attention and --h3_int8_attention train")
        if (
            packing
            and (getattr(args, "h3_attention_kernel", "default") or "default") != "default"
            and getattr(args, "compile", False)
            and getattr(args, "compile_fullgraph", False)
        ):
            raise ValueError(
                "--h3_pack_clips with --h3_attention_kernel uses an eager attention boundary; --compile_fullgraph is unsupported"
            )
        if block_stationary:
            if packing or draws or getattr(args, "h3_multi_timestep_per_clip", False):
                raise ValueError("--h3_block_stationary_batch cannot be combined with --h3_pack_clips or repeated timesteps")
            if args.block_swap_trainable_ring and args.block_swap_ring_size < 3:
                raise ValueError("--h3_block_stationary_batch requires --block_swap_ring_size >= 3")
        if draws or packing or block_stationary:
            if getattr(args, "h3_checkpoint_keep", "none") != "none":
                raise ValueError("Grouped training requires --h3_checkpoint_keep none")
            if getattr(args, "h3_linear_cache_blocks", 0) or (draws and getattr(args, "h3_attention_cache_blocks", 0)):
                raise ValueError("Grouped training requires attention and linear caches disabled")
            if packing and (draws or getattr(args, "h3_multi_timestep_per_clip", False)):
                raise ValueError("--h3_pack_clips requires distinct clips, not repeated timesteps")
            args.h3_batched_microbatch = True
        if draws:
            if draws < 2:
                raise ValueError("--h3_sequential_draws requires at least two draws")
            if args.block_swap_trainable_ring and args.block_swap_ring_size < 3:
                raise ValueError("--h3_sequential_draws requires --block_swap_ring_size >= 3")
            args.h3_multi_timestep_per_clip = True
        if getattr(args, "h3_immiscible", False) and getattr(args, "h3_multi_timestep_per_clip", False):
            raise ValueError("--h3_immiscible cannot be combined with --h3_multi_timestep_per_clip")
        mx_mode = getattr(args, "h3_attention_mxfp8", "off")
        if mx_mode not in {"off", "forward", "forward_dx", "forward_dx_tma_qkv_dw", "forward_dx_dw"}:
            raise ValueError(f"unsupported MXFP8 attention mode: {mx_mode}")
        if mx_mode != "off" and getattr(args, "h3_checkpoint_keep", "none") not in {"none", "attention"}:
            raise ValueError("--h3_attention_mxfp8 cannot use --h3_checkpoint_keep qkv/adaln/mlp")
        if getattr(args, "h3_bf16_tma_dw", False):
            if getattr(args, "h3_checkpoint_keep", "none") not in {"none", "attention"}:
                raise ValueError("--h3_bf16_tma_dw cannot use --h3_checkpoint_keep qkv/adaln/mlp")
            if getattr(args, "compile", False) and getattr(args, "compile_fullgraph", False):
                raise ValueError("--h3_bf16_tma_dw uses an eager linear boundary; --compile_fullgraph is unsupported")
        if getattr(args, "h3_linear_cache_blocks", 0):
            if getattr(args, "h3_quartet2_ffn", False):
                raise ValueError("--h3_linear_cache_blocks cannot be combined with --h3_quartet2_ffn")
            if mx_mode != "off" and getattr(args, "h3_linear_cache_mode", "ffn_out") != "fc1":
                raise ValueError("--h3_linear_cache_blocks with --h3_attention_mxfp8 supports --h3_linear_cache_mode fc1 only")
        if (
            getattr(args, "h3_quartet2_ffn", False)
            or getattr(args, "h3_quartet2_attention", False)
            or getattr(args, "h3_quartet2_backward", "nvfp4") != "nvfp4"
            or getattr(args, "h3_quartet2_bf16_tail", 0) != 0
            or getattr(args, "h3_quartet2_mxfp8_tail", 0) != 0
            or bool(getattr(args, "h3_quartet2_replay_cache", ""))
        ):
            from musubi_tuner.minimax_h3.quartet2_ffn import validate_quartet2_training_args

            validate_quartet2_training_args(args)
        if args.mixed_precision != "bf16" or not args.full_bf16:
            raise ValueError("MiniMax H3 full fine-tuning requires --mixed_precision bf16 and --full_bf16")
        if args.full_fp16:
            raise ValueError("MiniMax H3 full fine-tuning does not support --full_fp16")
        if args.fp8_base or args.int8_convrot_base or args.h3_convrot_int8:
            raise ValueError(
                "MiniMax H3 full fine-tuning requires ordinary BF16 weights; FP8 and INT8 bases are frozen-weight paths"
            )
        if args.h3_adaln_rank is not None:
            self._validate_adaln_rank_source(args)
        if args.h3_convrot_int8_lora_fused:
            raise ValueError("--h3_convrot_int8_lora_fused is a LoRA-only option")
        if getattr(args, "h3_lora_triton_up_add", False):
            raise ValueError("--h3_lora_triton_up_add is a LoRA-only option")
        if args.h3_lora_token_refiner:
            raise ValueError("--h3_lora_token_refiner is a LoRA-only option")
        if args.block_swap_h2d_only:
            raise ValueError("MiniMax H3 full fine-tuning cannot use frozen-weight --block_swap_h2d_only")
        if args.block_swap_granularity != "block":
            raise ValueError("MiniMax H3 full fine-tuning supports block-granular swap only")
        if args.base_weights or args.network_weights or args.dim_from_weights:
            raise ValueError("MiniMax H3 full fine-tuning does not accept LoRA initialization or merge weights")
        if args.network_args or args.network_dropout is not None or args.scale_weight_norms:
            raise ValueError("MiniMax H3 full fine-tuning does not accept LoRA network/dropout/max-norm options")
        if int(getattr(args, "h3_validation_rollout_probe", 0) or 0) > 0:
            # The field probe works here through a step-zero reference; the rollout
            # probe cannot, because its base field is read at the state the trained
            # model walked to, and a full fine-tune keeps no frozen base to read it with.
            raise ValueError(
                "--h3_validation_rollout_probe is not supported by MiniMax H3 full fine-tuning; "
                "--h3_validation_field_probe with --validate_at_start is"
            )
        if args.h3_base_preservation_loss_weight > 0:
            raise ValueError("--h3_base_preservation_loss_weight is not supported by MiniMax H3 full fine-tuning")
        if float(getattr(args, "h3_audio_preservation_loss_weight", 0.0) or 0.0) > 0:
            raise ValueError("--h3_audio_preservation_loss_weight is not supported by MiniMax H3 full fine-tuning")
        if getattr(args, "h3_rollout_supervision", False):
            # The teacher is the frozen base reached by switching the trainable
            # network off. A full fine-tune has no such switch: its trainable
            # weights ARE the base, so the teacher would drift with the student
            # and the privileged target would dissolve within a few hundred steps.
            raise ValueError(
                "--h3_rollout_supervision needs an adapter it can disable to reach the frozen teacher, "
                "so it is not supported by MiniMax H3 full fine-tuning"
            )
        if getattr(args, "h3_overlay_weights", None):
            # The overlay is a live module the dense checkpoint cannot contain,
            # so a finished full fine-tune would not reproduce the field it was
            # trained inside. It is a LoRA-only recipe.
            raise ValueError("--h3_overlay_weights is a LoRA-only option; the dense H3 checkpoint cannot carry a live overlay")
        if args.h3_guidance_null_source != "live":
            # There is no adapter to disable, so the null branch cannot be pinned
            # to a base that the trained weights themselves are moving.
            raise ValueError("--h3_guidance_null_source frozen is not supported by MiniMax H3 full fine-tuning")
        if args.crepa is not None:
            raise ValueError("--crepa is not currently part of the dense H3 checkpoint")
        if args.save_precision not in (None, "bf16"):
            raise ValueError("MiniMax H3 dense checkpoints must be saved as BF16 (omit --save_precision or use bf16)")
        if args.fused_backward_pass:
            if args.optimizer_type.lower() != "adafactor":
                raise ValueError("--fused_backward_pass currently requires --optimizer_type Adafactor for dense H3")
            if args.max_grad_norm != 0.0:
                raise ValueError(
                    "--fused_backward_pass requires --max_grad_norm 0 so each gradient can be stepped and freed immediately"
                )
        if args.adafactor_triton and not args.fused_backward_pass:
            raise ValueError("--adafactor_triton requires --fused_backward_pass")
        if args.adafactor_triton:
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
        if getattr(args, "h3_apollo_mini", False):
            if not args.adafactor_triton:
                raise ValueError("--h3_apollo_mini requires --adafactor_triton")
            if optimizer_args.get("beta1", "none") != "none":
                raise ValueError("--h3_apollo_mini requires Adafactor beta1=None")
            try:
                weight_decay = float(optimizer_args.get("weight_decay", "0"))
            except ValueError:
                raise ValueError("--h3_apollo_mini requires Adafactor weight_decay=0") from None
            if weight_decay != 0:
                raise ValueError("--h3_apollo_mini requires Adafactor weight_decay=0")
        if getattr(args, "h3_defer_ring_writeback", False) and not args.block_swap_trainable_ring:
            raise ValueError("--h3_defer_ring_writeback requires --block_swap_trainable_ring")
        if args.block_swap_trainable_ring and not (args.blocks_to_swap or 0):
            raise ValueError("--block_swap_trainable_ring requires --blocks_to_swap")
        if getattr(args, "h3_multi_timestep_per_clip", False):
            if args.gradient_accumulation_steps != 1:
                raise ValueError("--h3_multi_timestep_per_clip requires one optimizer update per clip pair")
            if args.num_timestep_buckets is not None:
                raise ValueError("--h3_multi_timestep_per_clip does not support --num_timestep_buckets")
            if getattr(args, "h3_projection_scale", None) is not None:
                raise ValueError("--h3_multi_timestep_per_clip does not support --h3_projection_scale")
            for name in ("h3_timestep_focus_probability", "h3_sparse_teacher_loss_weight", "h3_sparse_router"):
                if getattr(args, name, 0):
                    raise ValueError(f"--h3_multi_timestep_per_clip does not support --{name}")
            args.h3_batched_microbatch = True
        short_residency = getattr(args, "h3_short_batch_swap", None)
        if short_residency is not None:
            short_swap, max_latent_frames = short_residency
            if not args.block_swap_trainable_ring or not 0 < short_swap < (args.blocks_to_swap or 0):
                raise ValueError("--h3_short_batch_swap requires a trainable ring and a smaller positive swap count")
            if max_latent_frames < 1 or args.gradient_accumulation_steps != 1:
                raise ValueError("--h3_short_batch_swap requires a positive latent-frame limit and one microbatch per step")
            if (
                not args.gradient_checkpointing
                or getattr(args, "h3_gradient_checkpointing_swapped", False)
                or getattr(args, "h3_gradient_checkpointing_blocks", None) not in (None, 50)
            ):
                raise ValueError("--h3_short_batch_swap requires gradient checkpointing for all blocks")
        pin_pool_blocks = getattr(args, "block_swap_pin_pool_blocks", 1)
        if pin_pool_blocks < 1:
            raise ValueError("--block_swap_pin_pool_blocks must be >= 1")
        if pin_pool_blocks > 1 and not args.block_swap_trainable_ring:
            raise ValueError("--block_swap_pin_pool_blocks requires --block_swap_trainable_ring")
        # Syntax only; block bounds and pattern matches need the loaded model.
        if args.h3_freeze_blocks:
            parse_block_spec(args.h3_freeze_blocks)
        compile_freeze_patterns(args.h3_freeze_params)

    @staticmethod
    def _validate_adaln_rank_source(args: argparse.Namespace) -> None:
        """``--h3_adaln_rank`` reduces the released full-rank AdaLN; it cannot apply twice.

        The loader raises the same rejection, but only after the transformer
        checkpoint has been opened and validated. Read the header here so a
        pruned source fails before any model memory is touched.
        """
        if args.int8_convrot_base:
            raise ValueError("MiniMax H3 INT8 ConvRot checkpoints ship pre-pruned; --h3_adaln_rank cannot apply")
        if not args.dit:
            return
        try:
            checkpoint_path = resolve_transformer_checkpoint(Path(args.dit), args.h3_training_mode)
            config = infer_transformer_config(checkpoint_path)
        except (FileNotFoundError, CheckpointInspectionError):
            return  # the loader reports missing or malformed checkpoints itself
        if config.adaln_t_table_size is not None:
            raise ValueError(
                f"MiniMax H3 checkpoint {checkpoint_path.name!r} is already pruned; --h3_adaln_rank cannot apply again. "
                "Continue training a pruned dense checkpoint by omitting the flag."
            )

    def _validate_args_and_init(self, args) -> bool:
        self._validate_full_finetune_args(args)
        return super()._validate_args_and_init(args)

    def _prepare_accelerator_and_dtypes(self, args):
        result = super()._prepare_accelerator_and_dtypes(args)
        accelerator = result[0]
        if accelerator.num_processes != 1:
            raise ValueError("MiniMax H3 block-swapped full fine-tuning currently supports one process/GPU")
        if getattr(args, "h3_attention_mxfp8", "off") != "off" or getattr(args, "h3_quartet2_mxfp8_tail", 0):
            from musubi_tuner.minimax_h3.mxfp8_attention import preflight

            preflight(accelerator.device, getattr(args, "h3_attention_mxfp8", "off"))
        if getattr(args, "h3_bf16_tma_dw", False):
            from musubi_tuner.minimax_h3.tma_qkv_dw import preflight_bf16_tma_dw

            preflight_bf16_tma_dw(accelerator.device)
        if getattr(args, "h3_quartet2_ffn", False):
            from musubi_tuner.minimax_h3.quartet2_ffn import load_quartet2_backend

            # This runs before transformer loading and never installs a fallback.
            self._quartet2_backend = load_quartet2_backend(
                accelerator.device, backward=getattr(args, "h3_quartet2_backward", "nvfp4")
            )
        return result

    def _build_network(self, args, accelerator, transformer, vae, weight_dtype):
        del accelerator, vae, weight_dtype
        # ``requires_grad_`` reaches parameters only. Under ``--h3_adaln_rank``
        # the transformer carries the reduced ``adaln_proj`` weights as ordinary
        # parameters and the timestep table (the basis coefficients the loader
        # fitted) as a buffer, so the projections train while the basis stays
        # frozen; the basis itself is never stored, only its coefficients.
        transformer.requires_grad_(True)
        transformer.train()
        if args.h3_freeze_blocks or args.h3_freeze_params:
            frozen_tensors, frozen_elements = freeze_transformer_parameters(
                transformer, args.h3_freeze_blocks, args.h3_freeze_params
            )
            trainable = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
            if trainable == 0:
                raise ValueError("--h3_freeze_blocks/--h3_freeze_params freeze every MiniMax H3 transformer parameter")
            logger.info(
                "MiniMax H3 dense training freezes %d tensors (%.3fB parameters); %.3fB parameters train",
                frozen_tensors,
                frozen_elements / 1e9,
                trainable / 1e9,
            )
        if getattr(args, "h3_quartet2_ffn", False):
            backend = getattr(self, "_quartet2_backend", None)
            if backend is None:
                raise RuntimeError("Quartet-II native preflight was not run before model loading")
            from musubi_tuner.minimax_h3.quartet2_ffn import (
                parse_quartet2_replay_cache,
                select_quartet2_bf16_tail,
                validate_quartet2_bf16_tail,
            )

            bf16_tail = getattr(args, "h3_quartet2_bf16_tail", 0)
            mx_tail = getattr(args, "h3_quartet2_mxfp8_tail", 0)
            mx_mode = getattr(args, "h3_attention_mxfp8", "off")
            replay_spec = getattr(args, "h3_quartet2_replay_cache", "")
            replay_cache = parse_quartet2_replay_cache(replay_spec)
            validate_quartet2_bf16_tail(bf16_tail, len(transformer.blocks), mx_tail)
            transformer.enable_quartet2_ffn(
                backend,
                attention=getattr(args, "h3_quartet2_attention", False),
                replay_cache=replay_cache,
            )
            if replay_cache:
                logger.info("MiniMax H3 Quartet-II checkpoint replay cache: %s", replay_spec)
            if bf16_tail or mx_tail:
                select_quartet2_bf16_tail(transformer, bf16_tail, mx_tail, mx_mode=mx_mode)
        mx_mode = getattr(args, "h3_attention_mxfp8", "off")
        if mx_mode != "off":
            from musubi_tuner.minimax_h3.mxfp8_attention import MXFP8_DW_MODE, install, seed_mxfp8_dw_rng

            if mx_mode == MXFP8_DW_MODE:
                raw_seed = getattr(args, "seed", None)
                seed_mxfp8_dw_rng(0 if raw_seed is None else int(raw_seed))
            if not getattr(args, "h3_quartet2_attention", False):
                install(transformer, mx_mode)
            logger.info("MiniMax H3 MXFP8 attention training mode: %s", mx_mode)
        if getattr(args, "h3_bf16_tma_dw", False):
            wrapped = transformer.set_bf16_tma_dw(True)
            logger.info("MiniMax H3 BF16 TMA dW enabled on %d main-block linear projections", wrapped)
        self._adaln_reduced = getattr(transformer, TABLE_KEY, None) is not None
        if self._adaln_reduced:
            reduced = [p for n, p in transformer.named_parameters() if ADALN_INFIX in n and p.requires_grad]
            logger.info(
                "MiniMax H3 dense training updates %d rank-reduced AdaLN parameters across %d tensors; "
                "the timestep table is a frozen buffer and the checkpoint is written in the pruned layout",
                sum(p.numel() for p in reduced),
                len(reduced),
            )
        if args.gradient_checkpointing:
            transformer.enable_gradient_checkpointing(args.gradient_checkpointing_cpu_offload)
        return MiniMaxH3FullFinetuneModule(
            transformer,
            save_weights=not args.debug_no_save_weights,
            mem_eff_save=bool(args.mem_eff_save),
        )

    def on_train_start(self, args, accelerator, network, transformer, optimizer) -> None:
        del network, transformer, optimizer
        # Dense preparation already installed optimizer hooks. Reuse only the
        # profiler lifecycle, not the parent's adapter/teacher startup work.
        self._start_h3_profiler(args, accelerator)
        self._dense_pending = deque(maxlen=16)
        self._dense_step_metrics: dict[str, float] = {}
        logger.info(
            "MiniMax H3 dense telemetry measures optimizer-boundary intervals on the current CUDA stream "
            "(wall time on CPU), including intervening validation, sampling, saves, logging and data waits"
        )
        if accelerator.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(accelerator.device)
            self._dense_start = torch.cuda.Event(enable_timing=True)
            self._dense_start.record(torch.cuda.current_stream(accelerator.device))
        else:
            self._dense_step_started_at = time.perf_counter()

    def process_batch(
        self,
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
    ):
        if getattr(args, "h3_multi_timestep_per_clip", False):
            if latents.ndim != 5 or latents.shape[0] != 1:
                raise ValueError("--h3_multi_timestep_per_clip requires one video clip per dataset batch")
            draws = getattr(args, "h3_sequential_draws", 0) or 2
            # The plain objective slices these read-only fields before packing.
            # Only the draws and the derived noisy states need independent storage.
            batch = {
                key: value.expand(draws, *value.shape[1:])
                if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 1
                else value * draws
                if isinstance(value, (list, tuple)) and len(value) == 1
                else value
                for key, value in batch.items()
            }
            latents = latents.expand(draws, *latents.shape[1:])
            noise = torch.cat([noise, *(torch.randn_like(noise) for _ in range(draws - 1))])
        if getattr(args, "block_swap_trainable_ring", False) and args.gradient_accumulation_steps > 1:
            # Inside accelerator.accumulate, the fused optimizer steps only on sync.
            ring = accelerator.unwrap_model(network).transformer.offloader
            ring.set_backward_writeback_enabled(accelerator.sync_gradients)
        short_residency = getattr(args, "h3_short_batch_swap", None)
        if short_residency is not None:
            short_swap, max_latent_frames = short_residency
            video = batch.get("latents", latents)
            target_swap = args.blocks_to_swap
            if video.ndim == 5 and video.shape[2] <= max_latent_frames:
                target_swap = short_swap
            model = accelerator.unwrap_model(network).transformer
            model.offloader.set_trainable_residency(target_swap)
        if getattr(args, "h3_immiscible", False):
            noise = _match_immiscible_noise(batch.get("latents", latents), noise)
        return super().process_batch(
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
        )

    def validate(self, accelerator, args, transformer, network, global_step, epoch) -> None:
        if getattr(args, "h3_short_batch_swap", None) is not None:
            model = accelerator.unwrap_model(network).transformer
            model.offloader.set_trainable_residency(args.blocks_to_swap)
        super().validate(accelerator, args, transformer, network, global_step, epoch)

    def sample_images(self, accelerator, args, epoch, steps, vae, transformer, sample_parameters, dit_dtype):
        if (
            getattr(args, "h3_short_batch_swap", None) is not None
            and sample_parameters is not None
            and should_sample_images(args, steps, epoch)
        ):
            model = accelerator.unwrap_model(transformer)
            model.offloader.set_trainable_residency(args.blocks_to_swap)
        return super().sample_images(accelerator, args, epoch, steps, vae, transformer, sample_parameters, dit_dtype)

    def on_post_optimizer_step(
        self,
        args,
        accelerator,
        network,
        transformer,
        sync_gradients: bool,
        global_step: int,
    ) -> None:
        del args, network, transformer
        if not sync_gradients:
            return
        self._step_h3_profiler(sync_gradients)
        if accelerator.device.type != "cuda":
            now = time.perf_counter()
            self._report_dense_interval(global_step + 1, now - self._dense_step_started_at, {})
            self._dense_step_started_at = now
            return

        device = accelerator.device
        end = torch.cuda.Event(enable_timing=True)
        end.record(torch.cuda.current_stream(device))
        peaks = {
            "dense_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
            "dense_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / (1024**3),
        }
        torch.cuda.reset_peak_memory_stats(device)
        self._dense_step_metrics = {}
        # Adjacent intervals share a boundary. If the host outruns the queue,
        # skip this sample instead of waiting for an in-flight event.
        if len(self._dense_pending) == self._dense_pending.maxlen:
            self._drain_dense_intervals()
        if len(self._dense_pending) < self._dense_pending.maxlen:
            self._dense_pending.append((global_step + 1, self._dense_start, end, peaks))
            self._drain_dense_intervals()
        self._dense_start = end

    def _drain_dense_intervals(self, *, finalize: bool = False) -> None:
        while self._dense_pending:
            step, start, end, peaks = self._dense_pending[0]
            if finalize:
                end.synchronize()
            elif not end.query():
                break
            self._dense_pending.popleft()
            self._report_dense_interval(step, start.elapsed_time(end) / 1000, peaks)

    def _report_dense_interval(self, step: int, elapsed: float, metrics: dict[str, float]) -> None:
        self._dense_step_metrics = {"dense_step_seconds": elapsed, **metrics}
        logger.info(
            "MiniMax H3 dense optimizer-boundary interval %d (includes intervening non-training work): "
            "%.3fs, peak allocated %.3f GiB, peak reserved %.3f GiB",
            step,
            elapsed,
            metrics.get("dense_peak_allocated_gib", 0.0),
            metrics.get("dense_peak_reserved_gib", 0.0),
        )

    def _finalize_h3_profiler(self) -> None:
        super()._finalize_h3_profiler()
        if getattr(self, "_dense_pending", None):
            self._drain_dense_intervals(finalize=True)

    def extra_step_logs(self, args: argparse.Namespace, logs: dict) -> dict:
        del args, logs
        if getattr(self, "_dense_pending", None):
            self._drain_dense_intervals()
        return getattr(self, "_dense_step_metrics", {})

    def _prepare_with_accelerator(
        self,
        args,
        accelerator,
        transformer,
        network,
        optimizer,
        train_dataloader,
        lr_scheduler,
        weight_dtype,
        dit_dtype,
        dit_weight_dtype,
    ):
        del weight_dtype, dit_weight_dtype
        blocks_to_swap = self.blocks_to_swap or 0
        if args.compile:
            transformer = self.compile_transformer(args, transformer)
            network.transformer = transformer

        if blocks_to_swap > 0:
            network = accelerator.prepare(network, device_placement=[False])
            unwrapped = accelerator.unwrap_model(network)
            unwrapped.transformer.move_to_device_except_swap_blocks(accelerator.device)
            unwrapped.transformer.prepare_block_swap_before_forward()
            unwrapped.transformer.switch_block_swap_for_training()
        else:
            network = accelerator.prepare(network)

        optimizer, train_dataloader, lr_scheduler = accelerator.prepare(optimizer, train_dataloader, lr_scheduler)
        transformer = accelerator.unwrap_model(network).transformer
        transformer.train()
        self._install_fused_optimizer(args, accelerator, optimizer)
        from musubi_tuner.training.h3_dense_state import install_adafactor_state_restore

        install_adafactor_state_restore(getattr(optimizer, "optimizer", optimizer))
        self._dense_optimizer = optimizer
        return transformer, network, optimizer, train_dataloader, lr_scheduler, network, dit_dtype

    def _register_hooks_and_resume(self, args, accelerator, network):
        from musubi_tuner.training.h3_dense_state import register_dense_state_hooks
        from musubi_tuner.minimax_h3.quartet2_ffn import register_quartet2_resume_precheck

        quartet_enabled = bool(getattr(args, "h3_quartet2_ffn", False))
        mxfp8_dw_enabled = getattr(args, "h3_attention_mxfp8", "off") == "forward_dx_dw"
        self._quartet2_resume_precheck = register_quartet2_resume_precheck(
            accelerator,
            network,
            quartet_enabled,
            resume_precision_transition=getattr(args, "h3_resume_precision_transition", None),
            seed=getattr(self, "_transition_seed", getattr(args, "seed", None)),
        )
        self._mxfp8_dw_resume_precheck = None
        if mxfp8_dw_enabled:
            from musubi_tuner.minimax_h3.mxfp8_attention import register_mxfp8_dw_resume_precheck

            self._mxfp8_dw_resume_precheck = register_mxfp8_dw_resume_precheck(accelerator)
        self._dense_state_hooks = register_dense_state_hooks(accelerator, network, self._dense_optimizer)
        if self._quartet2_resume_precheck.transition is not None:
            self._dense_state_hooks.resume_precheck = self._quartet2_resume_precheck
        if quartet_enabled:
            from musubi_tuner.minimax_h3.quartet2_ffn import register_quartet2_state_hooks

            self._quartet2_state_hooks = register_quartet2_state_hooks(
                accelerator, network, resume_precheck=self._quartet2_resume_precheck
            )
        else:
            from musubi_tuner.minimax_h3.quartet2_ffn import register_quartet2_disabled_state_hooks

            self._quartet2_state_hooks = register_quartet2_disabled_state_hooks(
                accelerator, network, resume_precheck=self._quartet2_resume_precheck
            )
        if mxfp8_dw_enabled:
            from musubi_tuner.minimax_h3.mxfp8_attention import register_mxfp8_dw_state_hooks

            self._mxfp8_dw_state_hooks = register_mxfp8_dw_state_hooks(accelerator, resume_precheck=self._mxfp8_dw_resume_precheck)
        else:
            from musubi_tuner.minimax_h3.mxfp8_attention import register_mxfp8_dw_disabled_save_hook

            self._mxfp8_dw_state_hooks = register_mxfp8_dw_disabled_save_hook(accelerator)
        return super()._register_hooks_and_resume(args, accelerator, network)

    @staticmethod
    def _check_multi_backward(args, route: str) -> None:
        if getattr(args, "fused_backward_pass", False):
            raise ValueError(
                f"Dense H3 --fused_backward_pass requires a single backward per batch. {route} requires multiple backwards. "
                "Use batch_size=1 without staged objectives, a single batched group, or disable fused backward."
            )

    @staticmethod
    def _patch_fused_optimizer(args, raw_optimizer) -> None:
        if getattr(args, "h3_apollo_mini", False):
            from musubi_tuner.modules.apollo_mini import patch_apollo_mini

            patch_apollo_mini(raw_optimizer)
            logger.info("MiniMax H3 dense training uses APOLLO-Mini on supported BF16 matrices")
        elif args.adafactor_triton:
            from musubi_tuner.modules.adafactor_triton import patch_adafactor_triton

            patch_adafactor_triton(raw_optimizer)
            logger.info("MiniMax H3 dense Adafactor uses the Triton 2D BF16 fast path")
        else:
            from musubi_tuner.modules.adafactor_fused import patch_adafactor_fused

            patch_adafactor_fused(raw_optimizer)
            logger.info("MiniMax H3 dense Adafactor uses fused per-parameter backward updates")

    def extra_metadata(self, args: argparse.Namespace) -> dict:
        metadata = super().extra_metadata(args)
        if getattr(args, "h3_resume_precision_transition", None):
            metadata["ss_h3_resume_precision_transition"] = args.h3_resume_precision_transition
            if getattr(self, "_resume_recovered_step", None) is not None:
                metadata["ss_h3_resume_precision_transition_step"] = str(self._resume_recovered_step)
        metadata.update(
            {
                "ss_training_type": "full_finetune",
                "ss_fused_backward_pass": str(args.fused_backward_pass),
                "ss_adafactor_triton": str(args.adafactor_triton),
                "ss_h3_apollo_mini": str(bool(getattr(args, "h3_apollo_mini", False))),
                "ss_block_swap_trainable_ring": str(args.block_swap_trainable_ring),
                "ss_h3_defer_ring_writeback": str(getattr(args, "h3_defer_ring_writeback", False)),
                "ss_h3_quartet2_ffn": str(bool(getattr(args, "h3_quartet2_ffn", False))),
                "ss_h3_quartet2_attention": str(bool(getattr(args, "h3_quartet2_attention", False))),
                "ss_h3_quartet2_backward": (
                    getattr(args, "h3_quartet2_backward", "nvfp4") if getattr(args, "h3_quartet2_ffn", False) else "disabled"
                ),
                "ss_h3_quartet2_mxfp8_tail": str(getattr(args, "h3_quartet2_mxfp8_tail", 0)),
                "ss_h3_quartet2_bf16_tail": str(getattr(args, "h3_quartet2_bf16_tail", 0)),
            }
        )
        if getattr(args, "h3_quartet2_replay_cache", ""):
            metadata["ss_h3_quartet2_replay_cache"] = args.h3_quartet2_replay_cache
        if getattr(args, "h3_attention_mxfp8", "off") != "off":
            metadata["ss_h3_attention_mxfp8"] = args.h3_attention_mxfp8
        if getattr(args, "h3_bf16_tma_dw", False):
            metadata["ss_h3_bf16_tma_dw"] = "True"
        if args.h3_freeze_blocks:
            metadata["ss_h3_freeze_blocks"] = args.h3_freeze_blocks
        if args.h3_freeze_params:
            metadata["ss_h3_freeze_params"] = " ".join(args.h3_freeze_params)
        if getattr(self, "_adaln_reduced", args.h3_adaln_rank is not None):
            # The saved checkpoint carries ``adaln_t_table`` plus rank-reduced
            # projections in float32, loaded like the released pruned checkpoints
            # without ``--h3_adaln_rank``. The key is what lets the loader admit
            # F32 there; a run without the reduction writes exactly what it wrote
            # before this option existed.
            metadata["ss_h3_adaln_layout"] = "pruned"
        return metadata


def main(argv: Sequence[str] | None = None) -> None:
    parser = create_parser()
    args = parser.parse_args(argv)
    args = read_config_from_file(args, parser, argv)
    args.dit_dtype = None
    MiniMaxH3Trainer().train(args)


if __name__ == "__main__":
    main()
