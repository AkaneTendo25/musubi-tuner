"""Separate native Kandinsky S2V base-checkpoint LoRA trainer."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin, set_seed
from safetensors.torch import load_file, save_file

from musubi_tuner.kandinsky_s2v import (
    UPSTREAM_COMMIT,
    CachedS2VDataset,
    add_source_repo,
    cache_signature,
    flow_training_pair,
    is_s2v_prequantized_checkpoint,
    load_s2v_dit,
    load_training_config,
    require_local_weights,
)
from musubi_tuner.kandinsky_s2v_training import S2VTrainingModel, configure_pinned_allocator_rounding
from musubi_tuner.networks.lora_kandinsky_s2v import create_arch_network, create_arch_network_from_weights
from musubi_tuner.training.parser_common import _add_lr_scheduler_args, _add_optimizer_args


def _collate_single(examples):
    return examples[0]


def setup_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2v_repo", required=True)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--dit", help="Override config's DiT with a native local checkpoint")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--output_name", default="kandinsky_s2v_lora")
    parser.add_argument("--network_dim", type=int, default=16)
    parser.add_argument("--network_alpha", type=float, default=16.0)
    parser.add_argument("--network_weights", help="Initialize adapter weights without restoring optimizer state")
    parser.add_argument("--max_train_steps", type=int, default=1000)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--gradient_checkpointing_cpu_offload", action="store_true")
    parser.add_argument("--blocks_to_swap", type=int, default=0)
    parser.add_argument("--use_pinned_memory_for_block_swap", action="store_true")
    parser.add_argument("--block_swap_h2d_only", action="store_true")
    parser.add_argument("--block_swap_ring_size", type=int, default=2)
    parser.add_argument(
        "--convrot_int8", action="store_true", help="Stream and quantize frozen S2V DiT Linear weights to ConvRot INT8"
    )
    parser.add_argument("--convrot_int8_bwd", choices=("bf16", "int8"), default="bf16")
    parser.add_argument("--disable_numpy_memmap", action="store_true")
    parser.add_argument("--mixed_precision", choices=["bf16"], default="bf16")
    attention = parser.add_mutually_exclusive_group()
    attention.add_argument("--sdpa", action="store_true", help="Use SDPA (default)")
    attention.add_argument("--flash_attn", action="store_true")
    attention.add_argument("--flash3", action="store_true")
    parser.add_argument("--save_every_n_steps", type=int, default=0)
    parser.add_argument("--save_state", action="store_true", help="Save resumable Accelerate state beside adapters")
    parser.add_argument("--resume", help="Accelerate state directory from a previous S2V run")
    parser.add_argument("--seed", type=int, default=42)
    _add_optimizer_args(parser)
    _add_lr_scheduler_args(parser)
    parser.set_defaults(optimizer_type="AdamW", learning_rate=1e-4)
    return parser


class TrainingProgress:
    def __init__(self, signature):
        self.step = 0
        self.epoch = 0
        self.batches_seen = 0
        self.signature = signature

    def state_dict(self):
        return vars(self).copy()

    def load_state_dict(self, state):
        if state["signature"] != self.signature:
            raise ValueError("Resume state uses an incompatible S2V configuration")
        self.__dict__.update(state)


def resume_signature(args, cfg, dataset_fingerprint, world_size):
    ignored = {
        "resume",
        "output_dir",
        "output_name",
        "save_every_n_steps",
        "save_state",
        "s2v_repo",
        "model_config",
        "cache_dir",
        "network_weights",
    }
    contract = {key: value for key, value in vars(args).items() if key not in ignored}
    contract.update(
        cache_signature=cache_signature(cfg),
        scheduler_scale=cfg.generation.scheduler_scale,
        dataset=dataset_fingerprint,
        base=cfg.paths.dit,
        world_size=world_size,
    )
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def register_adapter_state_hooks(accelerator, model):
    """Save/resume adapters without copying the frozen base into every state."""
    raw_model = accelerator.unwrap_model(model)

    def save_hook(models, weights, directory):
        if accelerator.is_main_process:
            save_file(
                {key: value.detach().cpu().contiguous() for key, value in raw_model.network.state_dict().items()},
                str(Path(directory) / "adapter.safetensors"),
            )
        weights.clear()

    def load_hook(models, directory):
        raw_model.network.load_state_dict(load_file(str(Path(directory) / "adapter.safetensors")), strict=True)
        for lora_module in raw_model.network.unet_loras:
            if hasattr(lora_module, "alpha") and hasattr(lora_module, "lora_dim"):
                lora_module.scale = float(lora_module.alpha.item()) / lora_module.lora_dim
        models.clear()

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)


def main(argv=None):
    args = setup_parser().parse_args(argv)
    if args.max_train_steps < 1 or args.gradient_accumulation_steps < 1 or args.network_dim < 1:
        raise ValueError("Training steps, accumulation steps and network_dim must be positive")
    if args.block_swap_h2d_only and not args.blocks_to_swap:
        raise ValueError("--block_swap_h2d_only requires --blocks_to_swap")
    if args.resume and args.network_weights:
        raise ValueError("Use either --resume or --network_weights")
    if (args.blocks_to_swap and args.use_pinned_memory_for_block_swap) or args.gradient_checkpointing_cpu_offload:
        configure_pinned_allocator_rounding()
    add_source_repo(args.s2v_repo)
    cfg = load_training_config(args.model_config)
    if args.dit:
        cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"dit": args.dit})})
    require_local_weights(cfg, ("dit",))
    if not args.convrot_int8 and is_s2v_prequantized_checkpoint(cfg.paths.dit, disable_numpy_memmap=args.disable_numpy_memmap):
        args.convrot_int8 = True
    dataset = CachedS2VDataset(args.cache_dir, cfg)
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=args.gradient_accumulation_steps,
            sync_with_dataloader=False,
        ),
    )
    if args.blocks_to_swap and accelerator.num_processes != 1:
        raise ValueError("S2V block swapping currently supports a single training process")
    if accelerator.device.type != "cuda":
        raise ValueError("S2V training requires a CUDA GPU with BF16 support; CPU supports unit tests only")
    set_seed(args.seed)

    from musubi_tuner.training.trainer_base import NetworkTrainer

    engine = "flash_attention_3" if args.flash3 else "flash_attention_2" if args.flash_attn else "sdpa"
    # Explicit kernel requests fail clearly instead of silently changing the run.
    if args.flash_attn or args.flash3:
        from kandinsky_s2v.core.components import attention

        if (attention._fa3 if args.flash3 else attention._fa2) is None:
            raise ImportError(f"Requested {engine} is not installed")
    dit = load_s2v_dit(
        cfg,
        "cpu",
        engine,
        convrot_int8=args.convrot_int8,
        convrot_int8_bwd=args.convrot_int8_bwd,
        quant_device=accelerator.device,
        disable_numpy_memmap=args.disable_numpy_memmap,
    )
    dit.requires_grad_(False)
    if args.network_weights:
        state = load_file(args.network_weights)
        network = create_arch_network_from_weights(1.0, state, text_encoders=[], unet=dit, for_inference=False)
        network.apply_to([], dit, apply_text_encoder=False)
        network.load_state_dict(state, strict=True)
        if not network.unet_loras:
            raise ValueError("Loaded --network_weights matched no Kandinsky S2V LoRA targets")
    else:
        network = create_arch_network(1.0, args.network_dim, args.network_alpha, None, [], dit)
        network.apply_to([], dit, apply_text_encoder=False)
    model = S2VTrainingModel(dit, network, cfg, args, accelerator.device)
    model.place(accelerator.device)
    parameters, _ = network.prepare_optimizer_params(args.learning_rate)
    # Shared optimizer and scheduler contracts, including AdamW8bit, Adafactor,
    # custom optimizers and K6 scheduler options.
    trainer = NetworkTrainer()
    _, _, optimizer, optimizer_train, optimizer_eval = trainer.get_optimizer(args, parameters)
    scheduler = trainer.get_lr_scheduler(args, optimizer, accelerator.num_processes)
    generator = torch.Generator()
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        generator=generator,
        collate_fn=_collate_single,
    )
    model, optimizer, loader, scheduler = accelerator.prepare(
        model, optimizer, loader, scheduler, device_placement=[False, True, True, True]
    )
    raw_model = accelerator.unwrap_model(model)
    progress = TrainingProgress(resume_signature(args, cfg, dataset.fingerprint, accelerator.num_processes))
    accelerator.register_for_checkpointing(progress)

    register_adapter_state_hooks(accelerator, model)
    if args.resume:
        accelerator.load_state(args.resume)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    def save(step):
        accelerator.wait_for_everyone()
        optimizer_eval()
        try:
            if accelerator.is_main_process:
                raw_model.network.save_weights(
                    str(output / f"{args.output_name}-{step:06d}.safetensors"),
                    torch.bfloat16,
                    {
                        "ss_base_model_version": "kandinsky_s2v",
                        "s2v_signature": cache_signature(cfg),
                        "s2v_upstream_commit": UPSTREAM_COMMIT,
                        "ss_steps": str(step),
                        "s2v_base": cfg.paths.dit,
                        "s2v_convrot_int8": str(bool(args.convrot_int8)),
                    },
                )
        finally:
            optimizer_train()
        # Optimizer state checkpoints remain in training mode, as does the FP32
        # adapter saved by the Accelerate hook; exported adapters use eval weights.
        if args.save_state:
            accelerator.save_state(str(output / f"{args.output_name}-{step:06d}-state"))

    try:
        model.train()
        optimizer_train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss_sum = 0.0
        accum_loss_count = 0
        while progress.step < args.max_train_steps:
            generator.manual_seed(args.seed + progress.epoch)
            if hasattr(loader, "set_epoch"):
                loader.set_epoch(progress.epoch)
            skip = progress.batches_seen
            for batch_index, example in enumerate(loader):
                if batch_index < skip:
                    continue
                example = {key: value.to(device=accelerator.device, dtype=torch.bfloat16) for key, value in example.items()}
                with accelerator.accumulate(model):
                    clean = example["latents"]
                    noisy, target, sigma = flow_training_pair(
                        clean,
                        torch.randn_like(clean),
                        torch.rand((), device=clean.device),
                        cfg.generation.scheduler_scale,
                    )
                    with accelerator.autocast():
                        prediction = model(noisy, sigma, example)
                        loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite S2V training loss")
                    accum_loss_sum += float(loss.detach().item())
                    accum_loss_count += 1
                    accelerator.backward(loss)
                    if accelerator.sync_gradients and args.max_grad_norm:
                        accelerator.clip_grad_norm_(raw_model.network.parameters(), args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                progress.batches_seen = batch_index + 1
                if accelerator.sync_gradients:
                    progress.step += 1
                    mean_loss = accum_loss_sum / max(1, accum_loss_count)
                    accum_loss_sum = 0.0
                    accum_loss_count = 0
                    accelerator.print(f"step {progress.step}/{args.max_train_steps} loss={mean_loss:.6f}")
                    if args.save_every_n_steps and progress.step % args.save_every_n_steps == 0:
                        save(progress.step)
                    if progress.step >= args.max_train_steps:
                        break
            if progress.batches_seen >= len(loader):
                progress.epoch += 1
                progress.batches_seen = 0
        if not args.save_every_n_steps or progress.step % args.save_every_n_steps:
            save(progress.step)
    finally:
        accelerator.print(f"peak_cuda_allocated_bytes={torch.cuda.max_memory_allocated(accelerator.device)}")
        accelerator.print(f"peak_cuda_reserved_bytes={torch.cuda.max_memory_reserved(accelerator.device)}")
        raw_model.close()
        accelerator.end_training()


if __name__ == "__main__":
    main()
