"""Checkpointing and the shared K6 block offloader for the native S2V DiT."""

from contextlib import contextmanager, nullcontext
import functools
import os

import torch
from torch.utils.checkpoint import checkpoint

from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig, create_offloader

DEFAULT_PINNED_MAX_ROUND_THRESHOLD_MB = 128


def _has_allocator_option(conf: str, option: str) -> bool:
    for item in conf.split(","):
        if item.split(":", 1)[0].strip() == option:
            return True
    return False


def configure_pinned_allocator_rounding(
    threshold_mb: int = DEFAULT_PINNED_MAX_ROUND_THRESHOLD_MB,
    *,
    environ=None,
    apply_runtime: bool = True,
) -> str | None:
    """Cap PyTorch pinned-host power-of-2 rounding while preserving existing allocator options."""
    if threshold_mb <= 0:
        raise ValueError("pinned_max_round_threshold_mb must be positive")
    env = os.environ if environ is None else environ
    option = "pinned_max_round_threshold_mb"
    setting = f"{option}:{threshold_mb}"

    alloc_conf = env.get("PYTORCH_ALLOC_CONF", "").strip()
    cuda_alloc_conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "").strip()
    runtime_conf = ""
    if apply_runtime and environ is None:
        getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
        if callable(getter):
            runtime_conf = (getter() or "").strip()

    for existing in (alloc_conf, cuda_alloc_conf, runtime_conf):
        if existing and _has_allocator_option(existing, option):
            return None

    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None) if apply_runtime else None
    if alloc_conf:
        target_key, base = "PYTORCH_ALLOC_CONF", alloc_conf
    elif cuda_alloc_conf:
        target_key, base = "PYTORCH_CUDA_ALLOC_CONF", cuda_alloc_conf
    elif callable(setter):
        target_key, base = "PYTORCH_ALLOC_CONF", runtime_conf
    else:
        target_key, base = "PYTORCH_CUDA_ALLOC_CONF", ""

    parts = [part.strip() for part in base.split(",") if part.strip()]
    parts.append(setting)
    updated = ",".join(parts)

    if apply_runtime:
        if not callable(setter):
            return None
        try:
            setter(updated)
        except (RuntimeError, ValueError):
            return None

    env[target_key] = updated
    return updated


def block_swap_groups(blocks, count):
    """Partition sparse audio-injection blocks into homogeneous swap groups."""
    groups = [[(index, block) for index, block in enumerate(blocks) if block.enable_audio == enabled] for enabled in (False, True)]
    groups.sort(key=len, reverse=True)
    capacity = sum(max(0, len(group) - 2) for group in groups)
    if count < 0 or count > capacity:
        raise ValueError(f"S2V blocks_to_swap must be in [0, {capacity}] (two resident blocks per audio-layout group)")
    result = []
    for group in groups:
        swap = min(count, max(0, len(group) - 2))
        if swap:
            result.append((group, swap))
            count -= swap
    return result


class S2VTrainingModel(torch.nn.Module):
    def __init__(self, dit, network, cfg, args, device, *, supports_backward=True):
        super().__init__()
        device = torch.device(device)
        self.dit = dit
        self.network = network
        self.cfg = cfg
        self.offloaders = []
        self.swap_plan = {}
        self.activation_streams = {}
        self._wrapped_forwards = []
        self._supports_backward = bool(supports_backward)
        self._placed = False
        self._offloaders_prepared = False
        if args.blocks_to_swap:
            if torch.device(device).type != "cuda":
                raise ValueError("S2V block swapping requires CUDA")
            if getattr(args, "use_pinned_memory_for_block_swap", False):
                configure_pinned_allocator_rounding()
            config = BlockSwapConfig.from_args(args, device, supports_backward=supports_backward)
            for group, swap in block_swap_groups(dit.visual_transformer_blocks, args.blocks_to_swap):
                blocks = [block for _, block in group]
                offloader = create_offloader("kandinsky_s2v", blocks, len(blocks), swap, config)
                self.offloaders.append((blocks, offloader))
                for rank, (index, _) in enumerate(group):
                    self.swap_plan[index] = (blocks, offloader, rank)
        self.checkpointing = args.gradient_checkpointing
        self.activation_offload = args.gradient_checkpointing_cpu_offload
        if self.activation_offload and not self.checkpointing:
            raise ValueError("--gradient_checkpointing_cpu_offload requires --gradient_checkpointing")
        if self.activation_offload:
            configure_pinned_allocator_rounding()
        for block in (*dit.text_transformer_blocks, *dit.audio_transformer_blocks):
            self._wrap_block(block)
        for index, block in enumerate(dit.visual_transformer_blocks):
            self._wrap_block(block, index)

    def _wrap_block(self, block, index=None):
        original = block.forward

        @functools.wraps(original)
        def forward(*args, **kwargs):
            blocks, offloader, rank = self.swap_plan.get(index, (None, None, None))
            if offloader is not None:
                offloader.wait_for_block(rank)
            if self.checkpointing and self.training:

                @contextmanager
                def recompute_context():
                    if offloader is not None and getattr(offloader, "recompute_requires_wait", False):
                        offloader.wait_for_block(rank)
                    yield

                # Offload saved input activations, never the ring's aliased weight
                # views. The shared offloader owns those weights and their lifetime.
                activation_ids = {id(value) for value in args[:1] if isinstance(value, torch.Tensor)}

                def pack(value):
                    if id(value) in activation_ids and value.device.type == "cuda":
                        device = value.device
                        stream = self.activation_streams.get(device)
                        if stream is None:
                            stream = torch.cuda.Stream(device=device)
                            self.activation_streams[device] = stream
                        packed = torch.empty_like(value, device="cpu", pin_memory=True)
                        ready = torch.cuda.Event()
                        stream.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(stream):
                            packed.copy_(value, non_blocking=True)
                            ready.record(stream)
                        value.record_stream(stream)
                        return device, packed, ready
                    return value.device, value, None

                def unpack(value):
                    device, tensor, ready = value
                    if ready is None:
                        return tensor
                    torch.cuda.current_stream(device).wait_event(ready)
                    return tensor.to(device, non_blocking=True)

                context = torch.autograd.graph.saved_tensors_hooks(pack, unpack) if self.activation_offload else nullcontext()
                with context:
                    output = checkpoint(
                        original,
                        *args,
                        use_reentrant=False,
                        context_fn=lambda: (nullcontext(), recompute_context()),
                        **kwargs,
                    )
            else:
                output = original(*args, **kwargs)
            if offloader is not None:
                offloader.submit_move_blocks_forward(blocks, rank)
            return output

        self._wrapped_forwards.append((block, original))
        block.forward = forward

    def prepare_block_swap_before_forward(self):
        for group, offloader in self.offloaders:
            offloader.prepare_block_devices_before_forward(group)
        self._offloaders_prepared = True

    def _sync_offloader_mode(self, training: bool):
        if not self.offloaders:
            return
        target_forward_only = (not self._supports_backward) or (not training)
        changed = False
        for _, offloader in self.offloaders:
            if getattr(offloader, "forward_only", None) != target_forward_only:
                offloader.set_forward_only(target_forward_only)
                changed = True
        if changed and self._placed:
            self.prepare_block_swap_before_forward()

    def switch_block_swap_for_inference(self):
        if not self.offloaders:
            return
        for _, offloader in self.offloaders:
            offloader.set_forward_only(True)
        if self._placed:
            self.prepare_block_swap_before_forward()

    def switch_block_swap_for_training(self):
        if not self.offloaders:
            return
        if not self._supports_backward:
            raise ValueError("Cannot switch a forward-only S2V model to training block swap")
        for _, offloader in self.offloaders:
            offloader.set_forward_only(False)
        if self._placed:
            self.prepare_block_swap_before_forward()

    def train(self, mode: bool = True):
        super().train(mode)
        self._sync_offloader_mode(bool(mode))
        return self

    def place(self, device):
        # Keep visual blocks under the offloader's ownership as in K6.
        if not self.offloaders:
            self.to(device)
            self._placed = True
            return
        blocks = self.dit.visual_transformer_blocks
        self.dit.visual_transformer_blocks = torch.nn.ModuleList()
        self.dit.to(device)
        self.dit.visual_transformer_blocks = blocks
        self.network.to(device)
        managed = {id(block) for group, _ in self.offloaders for block in group}
        for block in blocks:
            if id(block) not in managed:
                block.to(device)
        self._placed = True
        target_forward_only = (not self._supports_backward) or (not self.training)
        for _, offloader in self.offloaders:
            if getattr(offloader, "forward_only", None) != target_forward_only:
                offloader.set_forward_only(target_forward_only)
        self.prepare_block_swap_before_forward()

    def forward(self, noisy, sigma, example):
        from musubi_tuner.kandinsky_s2v import conditioned_forward

        if self.offloaders and not self._offloaders_prepared:
            self.prepare_block_swap_before_forward()
        try:
            output = conditioned_forward(self.dit, noisy, sigma, example, self.cfg)
        except BaseException:
            if self.offloaders:
                self._offloaders_prepared = False
            raise
        if (
            self.offloaders
            and not torch.is_grad_enabled()
            and any(not getattr(offloader, "forward_only", True) for _, offloader in self.offloaders)
        ):
            self._offloaders_prepared = False
        return output

    def close(self):
        try:
            for stream in self.activation_streams.values():
                stream.synchronize()
            self.activation_streams.clear()
            for _, offloader in self.offloaders:
                copier = getattr(offloader, "copier", None)
                if copier is not None:
                    copier.sync()
                    pool = getattr(copier, "_pool", None)
                    if pool is not None:
                        pool.shutdown(wait=True)
                for future in list(getattr(offloader, "futures", {}).values()):
                    future.result()
                futures = getattr(offloader, "futures", None)
                if isinstance(futures, dict):
                    futures.clear()
                pool = getattr(offloader, "thread_pool", None)
                if pool is not None:
                    pool.shutdown(wait=True)
                for handle in getattr(offloader, "remove_handles", []):
                    handle.remove()
                remove_handles = getattr(offloader, "remove_handles", None)
                if isinstance(remove_handles, list):
                    remove_handles.clear()
                cpu_master = getattr(offloader, "cpu_master", None)
                bind = getattr(offloader, "_bind", None)
                if isinstance(cpu_master, dict) and callable(bind):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    for index, master in cpu_master.items():
                        bind(index, master)
                if hasattr(offloader, "ring_flat"):
                    offloader.ring_flat = None
                if hasattr(offloader, "ring_param"):
                    offloader.ring_param = None
        finally:
            for block, original in self._wrapped_forwards:
                block.forward = original
            self._wrapped_forwards.clear()
            self.swap_plan.clear()
            self.offloaders.clear()
            self._placed = False
            self._offloaders_prepared = False
