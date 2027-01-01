"""Train the MiniMax H3 video VAE decoder from cached latent windows."""

import argparse
from collections import defaultdict
from copy import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace
import weakref

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Adafactor

from musubi_tuner.minimax_h3.component_loader import load_video_vae_decoder, resolve_video_vae_checkpoint
from musubi_tuner.minimax_h3.video_vae import decode_latent_window_raw, decode_stitched_pair_raw
from musubi_tuner.minimax_h3.video_vae_cache import parse_dataset_config, read_view_cache
from musubi_tuner.minimax_h3.video_vae_dataset import (
    BucketedVideoVAEBatchSampler,
    VideoVAEDecoderDataset,
    collate_video_vae_batch,
    decode_video_window_u8,
)
from musubi_tuner.minimax_h3.video_vae_eval import (
    create_dists_metric,
    evaluate_video_vae_decoder,
    export_video_vae_decoder_safetensors,
)
from musubi_tuner.minimax_h3.video_vae_losses import VideoVAELossConfig, backward_video_vae_losses, create_lpips_vgg
from musubi_tuner.modules.adafactor_fused import (
    check_step_nonfinite_failure,
    patch_adafactor_fused,
    reset_step_nonfinite_state,
)


class DecoderLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=64, alpha=None):
        super().__init__()
        if rank <= 0:
            raise ValueError("lora_rank must be positive")
        self.base = base.requires_grad_(False)
        self.scale = (rank if alpha is None else alpha) / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        out = self.base(x)
        with torch.autocast(x.device.type, enabled=False):
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_weight_fp32(self):
        return self.base.weight.detach().float() + self.lora_delta_fp32()

    def lora_delta_fp32(self):
        return (self.lora_b.detach().float() @ self.lora_a.detach().float()) * self.scale


def setup_trainable(model, args):
    decoder = model.decoder
    blocks = decoder.transformer_blocks
    full = args.unfreeze_mode == "full"
    if args.early_blocks < 0 or (not full and args.early_blocks > len(blocks)):
        raise ValueError("early_blocks must be within the decoder depth")
    targets = {s.strip() for s in args.lora_targets.split(",")}
    if not full and not targets <= {"to_qkv", "to_out", "w1", "w2"}:
        raise ValueError("Invalid lora_targets")
    model.train().requires_grad_(False)
    decoder.set_gradient_checkpointing(min(args.checkpoint_blocks, len(blocks)))
    decoder.set_residual_dtype_policy(args.residual_dtype_policy)
    late_start = max(args.early_blocks, len(blocks) - max(1, len(blocks) // 3))
    groups = {}
    matrix_dtype = torch.float32 if args.optimizer_mode == "fp32_adamw8bit" else torch.bfloat16
    model.latents_mean = model.latents_mean.float()
    model.latents_std = model.latents_std.float()

    def add(name, param, group, train=True, sensitive=False):
        dtype = torch.float32 if sensitive else matrix_dtype
        param.data = param.detach().to(dtype)
        param.requires_grad_(train)
        if not train:
            return
        multiplier = {"norms": "scales", "proj_head": "head"}.get(group, group)
        lr = args.lr * getattr(args, multiplier + "_lr_mult", 1.0)
        wd = args.weight_decay if group in ("early", "mid", "late", "lora") else 0.0
        entry = groups.setdefault(group, dict(name=group, params=[], param_names=[], lr=lr, weight_decay=wd))
        entry["params"].append(param)
        entry["param_names"].append(name)

    for i, block in enumerate(blocks):
        dense = full or i < args.early_blocks
        section = "early" if i < args.early_blocks else "late" if i >= late_start else "mid"
        if not dense:
            for parent in (block.attn, block.ff):
                for key, layer in list(parent.named_children()):
                    if key in targets:
                        setattr(parent, key, DecoderLoRALinear(layer, args.lora_rank, args.lora_alpha))
        for key, param in block.named_parameters():
            name = f"decoder.transformer_blocks.{i}.{key}"
            if key in ("scale1", "scale2"):
                add(name, param, "scales", sensitive=True)
            elif key.startswith(("norm1.", "norm2.")):
                train_norm = dense or args.lora_train_norms
                add(name, param, "norms", train_norm, sensitive=True)
            elif key.endswith((".lora_a", ".lora_b")):
                add(name, param, "lora", sensitive=True)
            else:
                add(name, param, section, dense)
    for path, group, train, sensitive in (
        ("decoder.norm_out", "norms", True, True),
        ("decoder.proj_out", "proj_head", True, False),
        ("post_quant_conv", "proj_head", not args.freeze_post_quant, True),
        ("decoder.x_embedder", "embedder", args.train_embedder, True),
    ):
        for key, param in model.get_submodule(path).named_parameters():
            add(f"{path}.{key}", param, group, train, sensitive)
    add("decoder.register_tokens", decoder.register_tokens, "embedder", args.train_embedder, sensitive=True)
    return list(groups.values())


class CompositeOptimizer:
    def __init__(self, matrices, sensitive):
        self.matrices = matrices
        self.sensitive = sensitive

    @property
    def param_groups(self):
        return self.matrices.param_groups + self.sensitive.param_groups

    def step(self):
        self.matrices.step()
        self.sensitive.step()

    def zero_grad(self, set_to_none=True):
        self.matrices.zero_grad(set_to_none=set_to_none)
        self.sensitive.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return dict(matrices=self.matrices.state_dict(), sensitive=self.sensitive.state_dict())

    def load_state_dict(self, state):
        self.matrices.load_state_dict(state["matrices"])
        self.sensitive.load_state_dict(state["sensitive"])


def _adamw(groups, args, device):
    matrices, sensitive = [], []
    for group in groups:
        for dest, select in ((matrices, False), (sensitive, True)):
            pairs = [
                (n, p)
                for n, p in zip(group["param_names"], group["params"])
                if (group["name"] in ("scales", "norms") or n == "decoder.register_tokens") == select
            ]
            if pairs:
                dest.append(dict(group, param_names=[n for n, _ in pairs], params=[p for _, p in pairs]))
    if device.type == "cpu" and args.allow_cpu_adamw_fallback:
        cls = torch.optim.AdamW
    elif device.type == "cuda":
        try:
            import bitsandbytes as bnb
        except (ImportError, OSError) as exc:
            raise RuntimeError("CUDA AdamW8bit requires bitsandbytes") from exc
        cls = bnb.optim.PagedAdamW8bit if args.paged_adamw8bit else bnb.optim.AdamW8bit
    else:
        raise RuntimeError("CPU AdamW requires --allow_cpu_adamw_fallback")
    return CompositeOptimizer(cls(matrices, betas=(0.9, 0.99)), torch.optim.AdamW(sensitive, betas=(0.9, 0.99), weight_decay=0.0))


def _remove_handles(handles):
    for handle in handles:
        handle.remove()
    handles.clear()


def build_optimizer(groups, args):
    device = groups[0]["params"][0].device
    if args.optimizer_mode == "fp32_adamw8bit":
        return _adamw(groups, args, device)
    fused = args.optimizer_mode == "bf16_adafactor_sr_fused"
    if fused and (args.max_grad_norm != 0 or args.grad_accum != 1):
        raise ValueError("Fused Adafactor requires max_grad_norm=0 and grad_accum=1")
    opt = Adafactor(
        groups, lr=args.lr, relative_step=False, scale_parameter=False, warmup_init=False, beta1=None, clip_threshold=1.0
    )
    patch = patch_adafactor_fused
    if args.adafactor_triton and device.type == "cuda":
        try:
            from musubi_tuner.modules.adafactor_triton import patch_adafactor_triton
        except ImportError:
            pass
        else:
            patch = patch_adafactor_triton
    patch(opt)
    if fused:
        # A parameter's autograd hook must not retain its owning optimizer.
        opt_ref = weakref.ref(opt)
        handles = opt._h3_fused_handles = []
        opt.remove_fused_hooks = weakref.finalize(opt, _remove_handles, handles)
        for index, group in enumerate(opt.param_groups):

            def step_param(param, group_index=index):
                optimizer = opt_ref()
                if optimizer is None:
                    return
                optimizer.step_param(param, optimizer.param_groups[group_index])
                param.grad = None

            for p in group["params"]:
                handles.append(p.register_post_accumulate_grad_hook(step_param))
    return opt


class WarmupCosine:
    """Advance once per update, including updates performed inside backward."""

    def __init__(self, optimizer, total, warmup, minimum):
        self.optimizer = optimizer
        self.total, self.warmup, self.minimum = total, warmup, minimum
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.completed = 0
        self._apply()

    def _apply(self):
        if self.completed < self.warmup:
            factor = (self.completed + 1) / self.warmup
        else:
            progress = min(1.0, (self.completed - self.warmup) / max(1, self.total - self.warmup))
            factor = self.minimum + (1 - self.minimum) * (1 + math.cos(math.pi * progress)) / 2
        for group, base in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            group["lr"] = base * factor

    def step(self):
        self.completed += 1
        self._apply()

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if k != "optimizer"}

    def load_state_dict(self, state):
        self.completed = state["completed"]
        self.total = state["total"]
        self.base_lrs = state["base_lrs"]
        self.warmup = state["warmup"]
        self.minimum = state["minimum"]
        self._apply()


def _trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


class AsyncCPUEMA:
    def __init__(self, named_params, decay, every=1, device="cpu"):
        params = dict(named_params)
        self.decay, self.every = decay, every
        self.ema_updates = self.steps = 0
        self.ema_params = {n: p.detach().to(device=device, dtype=torch.float32, copy=True) for n, p in params.items()}
        source = next(iter(params.values())).device
        self.worker = None
        self.pending = self.backup = self.ema_stream = None
        if source.type == "cuda" and torch.device(device).type == "cpu":
            self.staging = {n: torch.empty_like(p, device="cpu", pin_memory=True) for n, p in params.items()}
            self.ema_stream = torch.cuda.Stream(device=source)
            self.step_ready_event = torch.cuda.Event()
            self.copy_done_event = torch.cuda.Event()
            self.worker = ThreadPoolExecutor(max_workers=1)

    def wait_ready_for_write(self):
        if self.pending is not None:
            torch.cuda.current_stream(self.ema_stream.device).wait_event(self.copy_done_event)

    def flush(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def close(self):
        try:
            self.flush()
        finally:
            if self.worker is not None:
                self.worker.shutdown()

    @torch.no_grad()
    def _blend(self, params, decay):
        if self.ema_stream is not None:
            self.copy_done_event.synchronize()
        for name, ema in self.ema_params.items():
            ema.mul_(decay).add_(params[name].float(), alpha=1 - decay)

    @torch.no_grad()
    def update(self, named_params, step_ok=True):
        if not step_ok:
            return
        self.steps += 1
        if self.steps % self.every:
            return
        self.flush()
        params = dict(named_params)
        decay = min(self.decay, (1 + self.ema_updates) / (10 + self.ema_updates)) ** self.every
        self.ema_updates += 1
        if self.ema_stream is None:
            self._blend(params, decay)
            return
        self.step_ready_event.record(torch.cuda.current_stream(self.ema_stream.device))
        with torch.cuda.stream(self.ema_stream):
            self.ema_stream.wait_event(self.step_ready_event)
            for name, buffer in self.staging.items():
                buffer.copy_(params[name].detach(), non_blocking=True)
            self.copy_done_event.record()
        self.pending = self.worker.submit(self._blend, self.staging, decay)

    @torch.no_grad()
    def swap_in(self, model):
        self.flush()
        if self.backup is not None:
            raise RuntimeError("EMA already applied")
        params = dict(model.named_parameters())
        self.backup = {n: params[n].detach().to("cpu", copy=True) for n in self.ema_params}
        for n, value in self.ema_params.items():
            params[n].copy_(value)

    @torch.no_grad()
    def restore(self, model):
        params = dict(model.named_parameters())
        for n, value in self.backup.items():
            params[n].copy_(value)
        self.backup = None

    @contextmanager
    def apply_ema(self, model):
        if self.ema_updates == 0:
            yield model
            return
        self.swap_in(model)
        try:
            yield model
        finally:
            self.restore(model)

    def state_dict(self):
        self.flush()
        return dict(ema_params=self.ema_params, ema_updates=self.ema_updates, steps=self.steps, decay=self.decay, every=self.every)

    def load_state_dict(self, state):
        self.flush()
        self.ema_updates, self.steps = state["ema_updates"], state["steps"]
        self.decay, self.every = state["decay"], state["every"]
        for n, value in self.ema_params.items():
            value.copy_(state["ema_params"][n])


def warmup_compiled_decoder(decoder_model, batch_size, device, dtype):
    device = torch.device(device)

    # Warm up backward before installing optimizer hooks, without keeping a full gradient copy.
    def discard_grad(param):
        param.grad = None

    handles = [
        p.register_post_accumulate_grad_hook(discard_grad)
        for module in (decoder_model.decoder, decoder_model.post_quant_conv)
        for p in module.parameters()
        if p.requires_grad
    ]
    try:
        for size in (batch_size, 2 * batch_size):
            z = torch.zeros(size, 24, 7, 16, 16, device=device, dtype=dtype)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype == torch.bfloat16):
                raw = decode_latent_window_raw(decoder_model, z)
            raw.mean().backward()
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def measure_parameter_update_stats(before_snap, model):
    sums = {}
    counts = defaultdict(int)
    for name, p in model.named_parameters():
        if name not in before_snap or not p.requires_grad:
            continue
        if name.endswith((".lora_a", ".lora_b")):
            key = "lora"
        elif name.endswith((".scale1", ".scale2")):
            key = "fp32_scales"
        elif ".norm" in name:
            key = "fp32_norms"
        elif p.dtype == torch.bfloat16 and p.ndim >= 2:
            key = "bf16_matrices"
        else:
            continue
        delta = (p.float() - before_snap[name].to(p.device).float()).abs_()
        counts[key] += delta.numel()
        if key not in sums:
            sums[key] = torch.zeros(3, dtype=torch.float64, device=p.device)
        sums[key][0] += delta.count_nonzero()
        sums[key][1] += delta.square().sum()
        sums[key][2] = torch.maximum(sums[key][2], delta.max())
    result = {}
    for key, values in sums.items():
        changed, squares, peak = values.tolist()
        result[key] = dict(changed_fraction=changed / counts[key], update_rms=math.sqrt(squares / counts[key]), max_abs_delta=peak)
    return result


def _rng_state():
    kind, keys, pos, gaussian, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, keys.tolist(), pos, gaussian, cached),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _resume_config(trainer):
    return dict(
        unfreeze_mode=trainer.args.unfreeze_mode,
        optimizer_mode=trainer.args.optimizer_mode,
        parameter_groups=[g["param_names"] for g in trainer.optimizer.param_groups],
        vae_sha256=trainer.vae_sha256,
        early_blocks=trainer.args.early_blocks,
        lora_rank=trainer.args.lora_rank,
        lora_alpha=trainer.args.lora_alpha,
        lora_scales={name: float(m.scale) for name, m in trainer.model.named_modules() if isinstance(m, DecoderLoRALinear)},
    )


def _validate_tensors(saved, expected):
    if not isinstance(saved, dict) or saved.keys() != expected.keys():
        raise ValueError("Incompatible tensor keys")
    for name, param in expected.items():
        value = saved[name]
        if not isinstance(value, torch.Tensor) or value.shape != param.shape or value.dtype != param.dtype:
            raise ValueError(f"Incompatible tensor shape or dtype for {name}")


def save_training_state(path, trainer):
    _validate_tensors(trainer.params, _trainable(trainer.model))
    path = Path(path)
    tmp = path.with_suffix(".pt.tmp")
    # Both Adafactor patches install portable counter and FP32 moment state hooks.
    state = dict(
        global_step=trainer.global_step,
        epoch=trainer.sampler.epoch,
        best_sel_score=trainer.best_sel_score,
        best_step=trainer.best_step,
        curve=trainer.curve,
        **_resume_config(trainer),
        trainable_state_dict={k: p.detach() for k, p in trainer.params.items()},
        optimizer_state_dict=trainer.optimizer.state_dict(),
        scheduler_state_dict=trainer.scheduler.state_dict(),
        sampler_state_dict=trainer.sampler.state_dict(),
        rng_state=_rng_state(),
        ema_state_dict=trainer.ema.state_dict() if trainer.ema else None,
    )
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def load_training_state(path, trainer):
    path = Path(path)
    state = torch.load(path / "trainer_state.pt" if path.is_dir() else path, map_location="cpu", weights_only=True)
    for key, expected in _resume_config(trainer).items():
        if key == "vae_sha256" and expected is None:
            continue
        if key not in state or state[key] != expected:
            raise ValueError(f"Incompatible {key}")
    _validate_tensors(state["trainable_state_dict"], trainer.params)
    if (state["ema_state_dict"] is None) != (trainer.ema is None):
        raise ValueError("Incompatible EMA configuration")
    if trainer.ema:
        _validate_tensors(state["ema_state_dict"]["ema_params"], trainer.ema.ema_params)
    copy(trainer.sampler).load_state_dict(state["sampler_state_dict"])
    for name, param in trainer.params.items():
        param.copy_(state["trainable_state_dict"][name])
    trainer.optimizer.load_state_dict(state["optimizer_state_dict"])
    trainer.scheduler.load_state_dict(state["scheduler_state_dict"])
    trainer.sampler.load_state_dict(state["sampler_state_dict"])
    if trainer.ema:
        trainer.ema.load_state_dict(state["ema_state_dict"])
    trainer.global_step = state["global_step"]
    trainer.best_sel_score, trainer.best_step, trainer.curve = state["best_sel_score"], state["best_step"], state["curve"]
    _restore_rng(state["rng_state"])


class StepProfile:
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.elapsed = defaultdict(float)
        self.events = []
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(device)
        self.start = time.perf_counter()

    @contextmanager
    def measure(self, key):
        if self.cuda and key != "data_ms":
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record(torch.cuda.current_stream(self.device))
            yield
            end.record(torch.cuda.current_stream(self.device))
            self.events.append((key, begin, end))
        else:
            start = time.perf_counter()
            yield
            self.elapsed[key] += 1000 * (time.perf_counter() - start)

    def finish(self, step, buckets):
        import psutil

        peak = 0
        if self.cuda:
            self.events[-1][2].synchronize()
            for key, begin, end in self.events:
                self.elapsed[key] += begin.elapsed_time(end)
            peak = torch.cuda.max_memory_allocated(self.device)
        return dict(
            step=step,
            bucket_id="+".join(dict.fromkeys(buckets)),
            **self.elapsed,
            step_ms=1000 * (time.perf_counter() - self.start),
            peak_vram_gib=peak / 2**30,
            rss_gib=psutil.Process().memory_info().rss / 2**30,
        )


def _profile_summary(rows):
    def aggregate(subset):
        return {
            "count": len(subset),
            **{
                k: (max if k.endswith("_gib") else np.mean)([r[k] for r in subset])
                for k in subset[0]
                if k.endswith(("_ms", "_gib"))
            },
        }

    buckets = defaultdict(list)
    for row in rows:
        buckets[row["bucket_id"]].append(row)
    return dict(steps=rows, aggregate=aggregate(rows), by_bucket={k: aggregate(v) for k, v in buckets.items()})


class DecoderTrainer:
    def __init__(self, model, args, sampler, total_steps, lpips_model=None, vae_sha256: str | None = None, dists_model=None):
        self.vae_sha256 = vae_sha256
        self.dists_model = dists_model
        self.model, self.args, self.sampler = model, args, sampler
        self.device = next(model.parameters()).device
        self.global_step = self.best_step = 0
        self.best_sel_score = math.inf
        self.curve = []
        self.loss_config = VideoVAELossConfig(**{f.name: getattr(args, f.name) for f in fields(VideoVAELossConfig)})
        self.lpips_model = lpips_model
        self.fused = args.optimizer_mode == "bf16_adafactor_sr_fused"
        self.amp = args.optimizer_mode != "fp32_adamw8bit" or args.use_amp
        groups = setup_trainable(model, args)
        self.params = _trainable(model)
        self.forward_model = model
        if args.compile:
            # Keep canonical module paths for the optimizer, evaluator and stock exporter.
            self.forward_model = SimpleNamespace(
                decoder=torch.compile(model.decoder, mode=args.compile_mode),
                post_quant_conv=model.post_quant_conv,
                latents_mean=model.latents_mean,
                latents_std=model.latents_std,
            )
            sizes = {args.batch_size or v.batch_size for v in sampler.views}
            if len(sizes) != 1:
                raise ValueError("Compilation requires a single batch size")
            self.batch_size = sizes.pop()
            warmup_compiled_decoder(self.forward_model, self.batch_size, self.device, torch.bfloat16 if self.amp else torch.float32)
        self.optimizer = build_optimizer(groups, args)
        self.scheduler = WarmupCosine(self.optimizer, total_steps, args.warmup_steps, args.min_lr_ratio)
        self.ema = None
        if args.ema_decay and args.ema_device != "none":
            self.ema = AsyncCPUEMA(self.params, args.ema_decay, args.ema_every, self.device if args.ema_device == "cuda" else "cpu")

    def _forward(self, batch):
        # Concatenating cached FP16 pairs under CPU BF16 autocast is unsupported.
        z = batch["latents"].to(self.device, non_blocking=True).float()
        target = batch["gt_u8"].to(self.device, non_blocking=True).permute(0, 4, 1, 2, 3).float().div_(255)
        size = len(z)
        if self.args.compile and size < self.batch_size:
            z = torch.cat((z, z[:1].expand(self.batch_size - size, *z.shape[1:])))
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            if batch["is_stitch"]:
                pred = decode_stitched_pair_raw(self.forward_model, z[:, 0], z[:, 1], batch["overlap_px"], batch["axis"])
            else:
                pred = decode_latent_window_raw(self.forward_model, z)
        return pred[:size], target

    def _guard_loss(self, loss):
        self.optimizer._h3_step_loss_finite = self.optimizer._h3_step_loss_finite & torch.isfinite(loss)

    def _check_adamw_step(self, total):
        opt = self.optimizer
        finite = opt._h3_step_loss_finite & torch.isfinite(total)
        if not self.args.max_grad_norm:
            for param in self.params.values():
                if param.grad is not None:
                    finite = finite & torch.isfinite(param.grad).all()
        if not finite:
            opt.zero_grad(set_to_none=True)
            raise FloatingPointError("Nonfinite AdamW loss or gradient")
        if self.args.max_grad_norm:
            try:
                torch.nn.utils.clip_grad_norm_(self.params.values(), self.args.max_grad_norm, error_if_nonfinite=True)
            except RuntimeError as exc:
                opt.zero_grad(set_to_none=True)
                if "non-finite" not in str(exc):
                    raise
                raise FloatingPointError("Nonfinite AdamW gradient norm") from exc

    def train_step(self, iterator, count, profile=None):
        measure = profile.measure if profile else lambda key: nullcontext()
        opt = self.optimizer
        opt.zero_grad(set_to_none=True)
        adafactor = isinstance(opt, Adafactor)
        if adafactor:
            reset_step_nonfinite_state(opt)
        opt._h3_step_loss_finite = torch.ones((), dtype=torch.bool, device=self.device)
        batches = []
        with measure("data_ms"):
            for _ in range(count):
                batch = next(iterator)
                self.sampler.advance_consumed(batch["sampler_checkpoint"])
                batches.append(batch)
        buckets = [batch["bucket_id"] for batch in batches]
        samples = sum(len(batch["latents"]) for batch in batches)
        total = 0
        for micro_idx, batch in enumerate(batches):
            weight = len(batch["latents"]) / samples
            with measure("fwd_ms"):
                pred, target = self._forward(batch)
            with measure("loss_bwd_ms"):
                if self.fused and self.ema:
                    self.ema.wait_ready_for_write()
                loss, _ = backward_video_vae_losses(
                    pred,
                    target,
                    self.lpips_model,
                    batch["start_frames"],
                    batch["is_replay"],
                    self.loss_config,
                    loss_scale=weight,
                    seed=self.args.seed + self.global_step * count + micro_idx,
                    before_backward=self._guard_loss,
                )
                total = total + loss * weight
                del pred, target
        with measure("opt_ms"):
            if not self.fused:
                if not adafactor:
                    self._check_adamw_step(total)
                elif self.args.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.params.values(), self.args.max_grad_norm)
                if self.ema:
                    self.ema.wait_ready_for_write()
                opt.step()
            if adafactor:
                failed, skips, names = check_step_nonfinite_failure(opt)
                if failed:
                    raise FloatingPointError(f"Nonfinite Adafactor update ({skips} skipped, {names})")
            self.scheduler.step()
            self.global_step += 1
        with measure("ema_ms"):
            if self.ema:
                self.ema.update(self.params)
        return total, buckets


def _eval_items(views, args, digest):
    for view in views:
        yield dict(
            clip_id=view.view_id,
            latents=read_view_cache(view, digest, args.fingerprint_mode)["latents"],
            gt_u8=decode_video_window_u8(
                view.video_path, view.frame_offset, view.num_frames, view.target_height, view.target_width, args.video_backend
            ),
        )


def _evaluate_and_export(trainer, stock, views, digest):
    args = trainer.args
    rng = _rng_state()
    try:
        parity = torch.randn((1, 24, 7, 4, 4), generator=torch.Generator(device="cpu").manual_seed(0), device="cpu")

        def export(filename):
            export_video_vae_decoder_safetensors(
                stock, trainer.model, args.output_dir / filename, verify_reload=True, parity_latents=parity, preserve_frozen=True
            )

        use_ema = trainer.ema is not None and trainer.ema.ema_updates > 0
        with trainer.ema.apply_ema(trainer.model) if use_ema else nullcontext():
            if views:
                metrics = evaluate_video_vae_decoder(
                    trainer.model,
                    _eval_items(views, args, digest),
                    lpips_model=trainer.lpips_model,
                    dists_model=trainer.dists_model,
                    device=trainer.device,
                )["mean"]
                # Without perceptual weights the evaluator cannot compute its composite score.
                score = metrics["sel_score"]
                if score is None:
                    score = metrics["halo_v2"]
                trainer.curve.append(dict(step=trainer.global_step, mean=metrics))
                if score < trainer.best_sel_score:
                    export("best_decoder.safetensors")
                    trainer.best_sel_score, trainer.best_step = score, trainer.global_step
            export("last_decoder.safetensors")
    finally:
        _restore_rng(rng)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    for name in ("dataset_config", "vae", "output_dir"):
        add("--" + name, type=Path, required=True)
    add("--eval_dataset_config", type=Path)
    add("--resume_from", type=Path)
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add("--video_backend", choices=("pyav", "cv2", "pyav_seek"), default="pyav")
    add("--fingerprint_mode", choices=("stat", "name"), default="stat")
    add("--unfreeze_mode", choices=("full", "early_lora"), default="full")
    add("--optimizer_mode", choices=("bf16_adafactor_sr", "bf16_adafactor_sr_fused", "fp32_adamw8bit"), default="bf16_adafactor_sr")
    add("--residual_dtype_policy", choices=("fp32_accum_cast", "cast_scale", "default"), default="fp32_accum_cast")
    add("--lora_targets", default="to_qkv,to_out,w1,w2")
    add("--ema_device", choices=("none", "cpu", "cuda"), default="none")
    add("--compile_mode", default="default")
    for flag in (
        "compile",
        "freeze_post_quant",
        "train_embedder",
        "lora_train_norms",
        "weighted_sampling",
        "paged_adamw8bit",
        "allow_cpu_adamw_fallback",
    ):
        add("--" + flag, action="store_true")
    for flag in ("adafactor_triton", "use_amp"):
        add("--" + flag, action=argparse.BooleanOptionalAction, default=True)
    for key, default in dict(
        early_blocks=6,
        lora_rank=64,
        checkpoint_blocks=36,
        grad_accum=1,
        warmup_steps=100,
        seed=42,
        epochs=1,
        max_steps=None,
        batch_size=None,
        num_workers=0,
        ema_every=4,
        log_every=10,
        profile_steps=0,
        eval_every=0,
        save_every=0,
    ).items():
        add("--" + key, type=int, default=default)
    for key, default in dict(
        lr=1e-5,
        weight_decay=1e-4,
        lora_alpha=None,
        lora_lr_mult=1.0,
        early_lr_mult=1.0,
        mid_lr_mult=1.0,
        late_lr_mult=1.0,
        scales_lr_mult=1.0,
        head_lr_mult=1.0,
        embedder_lr_mult=1.0,
        max_grad_norm=1.0,
        min_lr_ratio=0.08,
        ema_decay=0.0,
        stitch_prob=0.28,
        jitter_prob=0.1,
        motion_crop_prob=0.5,
        frag_crop_prob=0.0,
        latent_noise_prob=0.25,
        latent_noise_std=0.0,
    ).items():
        add("--" + key, type=float, default=default)
    for field in fields(VideoVAELossConfig):
        if isinstance(field.default, bool):
            add("--" + field.name, action="store_true")
        else:
            add("--" + field.name, type=type(field.default), default=field.default)
    args = parser.parse_args(argv)
    if args.optimizer_mode == "bf16_adafactor_sr_fused" and (args.max_grad_norm or args.grad_accum != 1):
        raise ValueError("Fused Adafactor requires max_grad_norm=0 and grad_accum=1")
    if min(args.grad_accum, args.epochs, args.ema_every, args.log_every, args.lora_rank) < 1 or (
        args.max_steps is not None and args.max_steps < 1
    ):
        raise ValueError("Step counts, accumulation, epochs, rank and intervals must be positive")
    if min(args.max_grad_norm, args.warmup_steps, args.num_workers, args.profile_steps, args.save_every, args.eval_every) < 0:
        raise ValueError("Negative training limits are invalid")
    if not 0 <= args.ema_decay <= 1 or not 0 <= args.min_lr_ratio <= 1:
        raise ValueError("Invalid EMA decay or minimum LR ratio")
    if (args.ema_decay > 0) != (args.ema_device != "none"):
        raise ValueError("Set ema_decay and ema_device together")
    if args.ema_device == "cuda" and torch.device(args.device).type != "cuda":
        raise ValueError("CUDA EMA requires a CUDA model")
    return args


def _total_steps(args, sampler):
    if args.max_steps is not None:
        return args.max_steps
    plan = copy(sampler)
    total = 0
    for epoch in range(args.epochs):
        plan.set_epoch(epoch)
        total += math.ceil(len(plan) / args.grad_accum)
    return total


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    stock = resolve_video_vae_checkpoint(args.vae)
    sha = hashlib.sha256()
    with stock.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    digest = sha.hexdigest()
    views = parse_dataset_config(args.dataset_config, fingerprint_mode=args.fingerprint_mode)
    eval_views = (
        parse_dataset_config(args.eval_dataset_config, fingerprint_mode=args.fingerprint_mode) if args.eval_dataset_config else []
    )
    dataset = VideoVAEDecoderDataset(
        views,
        video_backend=args.video_backend,
        latent_noise_std=args.latent_noise_std,
        vae_sha256=digest,
        fingerprint_mode=args.fingerprint_mode,
    )
    sampler = BucketedVideoVAEBatchSampler(
        views,
        args.batch_size,
        seed=args.seed,
        weighted_sampling=args.weighted_sampling,
        stitch_prob=args.stitch_prob,
        jitter_prob=args.jitter_prob,
        motion_crop_prob=args.motion_crop_prob,
        frag_crop_prob=args.frag_crop_prob,
        latent_noise_prob=args.latent_noise_prob,
    )
    if not len(sampler):
        raise ValueError("Empty training dataset")
    total = _total_steps(args, sampler)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_video_vae_batch,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    lpips = create_lpips_vgg(device) if args.w_lpips else None
    dists_model = create_dists_metric(device, optional=True) if eval_views else None
    trainer = DecoderTrainer(
        load_video_vae_decoder(stock, device), args, sampler, total, lpips, vae_sha256=digest, dists_model=dists_model
    )
    try:
        if args.resume_from:
            load_training_state(args.resume_from, trainer)
            if args.max_steps is None:
                total = _total_steps(args, sampler)
        _run_training(trainer, loader, stock, eval_views, digest, total)
    finally:
        if trainer.ema is not None:
            trainer.ema.close()


def _run_training(trainer, loader, stock, eval_views, digest, total):
    args, sampler, device = trainer.args, trainer.sampler, trainer.device
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    while trainer.global_step < total:
        if not len(sampler):
            sampler.set_epoch(sampler.epoch + 1)
        iterator = iter(loader)
        while len(sampler) and trainer.global_step < total:
            profile = StepProfile(device) if len(rows) < args.profile_steps else None
            lr = trainer.optimizer.param_groups[0]["lr"]
            loss, buckets = trainer.train_step(iterator, min(args.grad_accum, len(sampler)), profile)
            step = trainer.global_step
            final = step == total
            if profile:
                rows.append(profile.finish(step, buckets))
                if len(rows) == args.profile_steps or final:
                    (args.output_dir / "profile_summary.json").write_text(
                        json.dumps(_profile_summary(rows), indent=2), encoding="utf-8"
                    )
            if step == 1 or final or step % args.log_every == 0:
                print(f"step={step}/{total} lr={lr:.6g} loss={float(loss):.6g}", flush=True)
            evaluate = eval_views and args.eval_every and step % args.eval_every == 0
            if final or evaluate:
                _evaluate_and_export(trainer, stock, eval_views, digest)
            if final or evaluate or (args.save_every and step % args.save_every == 0):
                save_training_state(args.output_dir / "trainer_state.pt", trainer)


if __name__ == "__main__":
    main()
