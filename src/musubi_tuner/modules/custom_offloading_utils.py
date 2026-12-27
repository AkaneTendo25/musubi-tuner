from __future__ import annotations

import gc
import time
import types
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn


# Keep these functions here for portability, and private to avoid confusion with the ones in device_utils.py
def _clean_memory_on_device(device: torch.device):
    r"""
    Clean memory on the specified device, will be called from training scripts.
    """
    gc.collect()

    # device may "cuda" or "cuda:0", so we need to check the type of device
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if device.type == "xpu":
        torch.xpu.empty_cache()
    if device.type == "mps":
        torch.mps.empty_cache()


def _synchronize_device(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def swap_weight_devices_no_cuda(device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module):
    """
    not tested
    """
    assert layer_to_cpu.__class__ == layer_to_cuda.__class__

    weight_swap_jobs = []
    for module_to_cpu, module_to_cuda in zip(layer_to_cpu.modules(), layer_to_cuda.modules()):
        if hasattr(module_to_cpu, "weight") and module_to_cpu.weight is not None:
            weight_swap_jobs.append((module_to_cpu, module_to_cuda, module_to_cpu.weight.data, module_to_cuda.weight.data))

    # device to cpu
    for module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view in weight_swap_jobs:
        module_to_cpu.weight.data = cuda_data_view.data.to("cpu", non_blocking=True)

    _synchronize_device(device)

    # cpu to device
    for module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view in weight_swap_jobs:
        cuda_data_view.copy_(module_to_cuda.weight.data, non_blocking=True)
        module_to_cuda.weight.data = cuda_data_view

    _synchronize_device(device)


def weighs_to_device(layer: nn.Module, device: torch.device):
    for module in layer.modules():
        if hasattr(module, "weight") and module.weight is not None and module.__class__.__name__.endswith("Linear"):
            module.weight.data = module.weight.data.to(device, non_blocking=device.type != "cpu")


def compute_offload_block_indices(
    num_blocks: int,
    blocks_to_swap: int,
    *,
    h2d_only: bool,
) -> tuple[int, ...]:
    """Return the initial CPU-resident blocks for a block-swap policy.

    Loaders use this same mapping to stream weights directly to their final
    initial device, avoiding a full-model CPU staging copy before block swap is
    configured.
    """
    if blocks_to_swap <= 0:
        return ()
    if blocks_to_swap > num_blocks:
        raise ValueError(f"cannot offload {blocks_to_swap} of {num_blocks} blocks")
    if h2d_only:
        return tuple(sorted({((2 * index + 1) * num_blocks) // (2 * blocks_to_swap) for index in range(blocks_to_swap)}))
    return tuple(range(num_blocks - blocks_to_swap, num_blocks))


@dataclass
class BlockSwapConfig:
    """
    Construction policy for a block-swap offloader, assembled once by the training/inference script and
    passed through each architecture's ``enable_block_swap`` to ``create_offloader``.

    It holds everything the offloader constructor needs that is *not* architecture-specific. The
    architecture-specific arguments (the block-type label, the block list, and its counts) are supplied by
    ``enable_block_swap`` per block list. Adding a new offloader knob (or a whole new offloader type) means
    adding a field here and a branch in ``create_offloader`` -- the per-architecture ``enable_block_swap``
    signatures stay ``(blocks_to_swap, config)`` and never change.
    """

    device: torch.device
    supports_backward: bool
    use_pinned_memory: bool = False
    h2d_only: bool = False  # frozen-base (LoRA / LoHa / LoKr) only: H2D-only streaming, no device->host copy
    ring_size: int = 2  # (h2d_only) number of GPU ring buffers for streamed blocks; 2 = double buffering
    granularity: str = "block"  # (h2d_only) transfer packed blocks or individual frozen Linear layers
    trainable_ring: bool = False  # dense FFT: coalesced bidirectional ring with optimizer writeback
    debug: bool = False
    pin_pool_blocks: int = 1  # CPU masters per pinned allocation
    split_trainable_ring: bool = False

    @classmethod
    def from_args(cls, args, device: torch.device, supports_backward: bool) -> BlockSwapConfig:
        """Build from a parsed-args namespace, tolerating scripts whose parser lacks the optional knobs."""
        h2d_only = getattr(args, "block_swap_h2d_only", False)

        # H2D-only streams frozen weights into a reused GPU ring buffer and loads them with an in-place copy_,
        # which bumps the autograd version of the saved weight view. Gradient checkpointing re-reads the weight
        # at recompute time (a short, safe window), so the version stays consistent; without it the backward
        # pass fails with an opaque "modified by an inplace operation ... version N expected M" error that does
        # not point at the offloader. Fail early with an actionable message instead. (Inference / forward-only
        # has no backward, so it is unaffected.)
        if h2d_only and supports_backward and not getattr(args, "gradient_checkpointing", False):
            raise ValueError(
                "--block_swap_h2d_only requires --gradient_checkpointing for training. H2D-only block swap streams"
                " frozen weights through a reused GPU ring buffer, which advances the autograd version of weights"
                " saved for backward; gradient checkpointing re-reads them at recompute time and avoids this."
                " / --block_swap_h2d_only は学習時に --gradient_checkpointing が必須です（リングバッファの上書きで"
                "backward 用に保存された重みの version が進むため。gradient checkpointing は再計算時に読み直すので回避できます）。"
            )

        ring_size = getattr(args, "block_swap_ring_size", 2)
        if ring_size < 1:
            raise ValueError("--block_swap_ring_size must be >= 1")
        granularity = getattr(args, "block_swap_granularity", "block")
        if granularity not in ("block", "layer"):
            raise ValueError("--block_swap_granularity must be 'block' or 'layer'")
        if granularity == "layer" and not h2d_only:
            raise ValueError("--block_swap_granularity layer requires --block_swap_h2d_only")
        trainable_ring = bool(getattr(args, "block_swap_trainable_ring", False))
        pin_pool_blocks = getattr(args, "block_swap_pin_pool_blocks", 1)
        split_trainable_ring = bool(getattr(args, "h3_split_trainable_ring", False))
        if split_trainable_ring and (not trainable_ring or ring_size != 3):
            raise ValueError("--h3_split_trainable_ring requires the trainable ring with exactly three slots")
        if pin_pool_blocks < 1:
            raise ValueError("--block_swap_pin_pool_blocks must be >= 1")
        if pin_pool_blocks > 1 and not trainable_ring:
            if not (h2d_only and granularity == "block" and getattr(args, "use_pinned_memory_for_block_swap", False)):
                raise ValueError(
                    "--block_swap_pin_pool_blocks requires --block_swap_trainable_ring or pinned block-level --block_swap_h2d_only"
                )
        if trainable_ring:
            if h2d_only:
                raise ValueError("--block_swap_trainable_ring cannot be combined with --block_swap_h2d_only")
            if not supports_backward:
                raise ValueError("--block_swap_trainable_ring requires backward-capable block swap")
            if not getattr(args, "use_pinned_memory_for_block_swap", False):
                raise ValueError("--block_swap_trainable_ring requires --use_pinned_memory_for_block_swap")
            if not getattr(args, "gradient_checkpointing", False):
                raise ValueError("--block_swap_trainable_ring requires --gradient_checkpointing")
            if not getattr(args, "fused_backward_pass", False):
                raise ValueError("--block_swap_trainable_ring requires --fused_backward_pass")

        return cls(
            device=device,
            supports_backward=supports_backward,
            use_pinned_memory=getattr(args, "use_pinned_memory_for_block_swap", False),
            h2d_only=h2d_only,
            ring_size=ring_size,
            granularity=granularity,
            trainable_ring=trainable_ring,
            pin_pool_blocks=pin_pool_blocks,
            split_trainable_ring=split_trainable_ring,
        )


def create_offloader(block_type: str, blocks: list[nn.Module], num_blocks: int, blocks_to_swap: int, config: BlockSwapConfig):
    """
    Create the block-swap offloader for one block list. This is the single place that selects the offloader
    implementation from ``config``; ``enable_block_swap`` only supplies the per-block-list arguments, so a new
    offloader type plugs in here without touching any architecture.
    """
    if config.trainable_ring:
        if config.split_trainable_ring:
            from musubi_tuner.modules.displaced_trainable_ring import DisplacedRing

            ring_class = DisplacedRing
        else:
            ring_class = TrainableBlockRingOffloader
        return ring_class(
            block_type,
            blocks,
            num_blocks,
            blocks_to_swap,
            config.supports_backward,
            config.device,
            ring_size=config.ring_size,
            use_pinned_memory=config.use_pinned_memory,
            debug=config.debug,
            pin_pool_blocks=config.pin_pool_blocks,
        )
    if config.h2d_only:
        if config.granularity == "layer":
            return LoRALinearStreamOffloader(
                block_type,
                blocks,
                num_blocks,
                blocks_to_swap,
                config.supports_backward,
                config.device,
                ring_size=config.ring_size,
                use_pinned_memory=config.use_pinned_memory,
                debug=config.debug,
            )
        # H2D-only streaming for frozen-base (LoRA) training: keep a CPU master, copy Host->Device only.
        return LoRAStreamOffloader(
            block_type,
            blocks,
            num_blocks,
            blocks_to_swap,
            config.supports_backward,
            config.device,
            ring_size=config.ring_size,
            use_pinned_memory=config.use_pinned_memory,
            pin_pool_blocks=config.pin_pool_blocks,
            debug=config.debug,
        )
    return ModelOffloader(
        block_type,
        blocks,
        num_blocks,
        blocks_to_swap,
        config.supports_backward,
        config.device,
        config.use_pinned_memory,
        debug=config.debug,
    )


class FusedArmBackwardGate:
    """Retire a swapped block only after its LAST grad-carrying arm has run.

    Every hook-driven offloader treats one backward-hook firing as "this block is
    finished": it frees the block's ring slot, repoints the block's weights back
    at their CPU master (or schedules the D2H) and pulls the next block into that
    slot. ``register_full_backward_hook`` fires once per invocation that built a
    graph node, so that reading of a firing is correct exactly while each block is
    invoked once per pass.

    A FUSED forward invokes each block once per arm. With one trainable arm --
    every fused pass that existed before the depth-0 teacher-gap term -- the count
    is still one and the hook is still right. With TWO trainable arms the first
    firing retires a block whose other arm has not run its backward yet and,
    under gradient checkpointing, has not yet RE-RUN its forward: the arm then
    recomputes the block against a weight that is back on the CPU, which surfaces
    as ``mat2 is on cpu`` at the block's first matmul.

    The gate counts the graph-carrying invocations a fused forward announces
    through :meth:`note_backward_arm` and lets the hook body run on the last
    firing only. A pass that announces nothing -- every non-fused forward in the
    codebase -- leaves the hook exactly as it was, so this is inert for every
    architecture that never fuses.

    The count is kept PER PASS, not as a running total, because a training step
    may traverse the blocks several times before a single backward: an active
    rollout step runs one fused pass per supervised sub-step, and a step can also
    follow a fused pass with an ordinary trainable forward. Autograd unwinds
    those passes newest-first, so a running total would let the newest pass's
    firings consume the announcements of an older one -- suppressing the hook
    body wholesale, including the part that makes the NEXT block resident, which
    is what surfaced as ``mat2 is on cpu``. Announcements are therefore grouped
    by :meth:`begin_backward_arms` and consumed from the newest group, which is
    exactly the order the backward visits them in.
    """

    def reset_backward_arms(self) -> None:
        """Drop the announcements of a step, at the start of the next one.

        Recovery, not bookkeeping: a graph that is built and then abandoned (a
        step that raised between forward and backward) would otherwise leave a
        count no hook will ever consume, and suppress the next pass's retirement.
        Called from ``prepare_block_devices_before_forward`` and, because an
        H2D-only ring never re-prepares mid-training, once per training step.
        """
        self._backward_arms: dict[int, list[int]] = {}
        self._backward_pass: int = 0
        self._backward_arm_pass: dict[int, int] = {}

    def begin_backward_arms(self) -> None:
        """Open a new pass over the blocks: what follows announces into its own group."""
        if getattr(self, "_backward_arms", None) is None:
            self.reset_backward_arms()
        self._backward_pass = getattr(self, "_backward_pass", 0) + 1

    def note_backward_arm(self, block_index: int) -> None:
        """Announce one graph-carrying invocation of ``block_index`` in this pass."""
        if getattr(self, "_backward_arms", None) is None:
            self.reset_backward_arms()
        groups = self._backward_arms.setdefault(block_index, [])
        if not groups or self._backward_arm_pass.get(block_index) != self._backward_pass:
            groups.append(0)
            self._backward_arm_pass[block_index] = self._backward_pass
        groups[-1] += 1

    def retire_backward_arm(self, block_index: int) -> bool:
        """Whether this firing is the block's last one in the pass being unwound.

        An unannounced block returns ``True`` on every firing, which is the
        behaviour of every caller that does not fuse.
        """
        arms = getattr(self, "_backward_arms", None)
        if not arms:
            return True
        groups = arms.get(block_index)
        if not groups:
            return True
        groups[-1] -= 1
        if groups[-1] > 0:
            return False
        groups.pop()
        if not groups:
            del arms[block_index]
            self._backward_arm_pass.pop(block_index, None)
        return True


class Offloader:
    """
    common offloading class
    """

    def __init__(
        self,
        block_type: str,
        num_blocks: int,
        blocks_to_swap: int,
        device: torch.device,
        use_pinned_memory: bool = False,
        debug: bool = False,
    ):
        self.block_type = block_type
        self.num_blocks = num_blocks
        self.blocks_to_swap = blocks_to_swap
        self.device = device
        self.use_pinned_memory = use_pinned_memory

        # check if debug is enabled from os environment variable
        if not debug:
            import os

            debug = os.getenv("MUSUBI_TUNER_OFFLOADER_DEBUG", "0") == "1"

        self.debug = debug
        self.debug_block_count = 0

        self.thread_pool = ThreadPoolExecutor(max_workers=1)
        self.futures = {}
        self.cuda_available = device.type == "cuda"
        self.stream = torch.cuda.Stream(device=device) if self.cuda_available else None

        # Staging buffers for cuda offloading without large pinned memory. These are pinned memory buffers to speed up the transfer between CPU and GPU
        # We create one staging buffer per transfer direction (A: GPU to CPU, B: CPU to GPU)
        self.staging_buffer_a = None
        self.staging_buffer_b = None

        # Pinned buffer for cuda offloading with pinned memory. We need only one pinned buffer per layer transfer
        self.pinned_buffer = None

    def swap_weight_devices_cuda(self, device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module):
        assert layer_to_cpu.__class__ == layer_to_cuda.__class__

        debug_print = False
        if self.debug:
            debug_print = self.debug_block_count % 10 == 0
            self.debug_block_count += 1

        class Timer:
            def __init__(self, enabled=False):
                self.enabled = enabled
                self.totals = defaultdict(float)
                self.start_time = time.perf_counter()

            @contextmanager
            def section(self, name):
                if not self.enabled:
                    yield
                    return
                t0 = time.perf_counter()
                try:
                    yield
                finally:
                    self.totals[name] += time.perf_counter() - t0

        T = Timer(enabled=debug_print)

        weight_swap_jobs = []

        # This is not working for all cases (e.g. SD3), so we need to find the corresponding modules. kept here for reference:
        # for module_to_cpu, module_to_cuda in zip(layer_to_cpu.modules(), layer_to_cuda.modules()):
        #     print(module_to_cpu.__class__, module_to_cuda.__class__)
        #     if hasattr(module_to_cpu, "weight") and module_to_cpu.weight is not None:
        #         weight_swap_jobs.append((module_to_cpu, module_to_cuda, module_to_cpu.weight.data, module_to_cuda.weight.data))

        with T.section("find modules"):
            modules_to_cpu = {k: v for k, v in layer_to_cpu.named_modules()}
            for module_to_cuda_name, module_to_cuda in layer_to_cuda.named_modules():
                if (
                    hasattr(module_to_cuda, "weight")
                    and module_to_cuda.weight is not None
                    and module_to_cuda.__class__.__name__.endswith("Linear")
                ):
                    module_to_cpu = modules_to_cpu.get(module_to_cuda_name, None)
                    if module_to_cpu is not None and module_to_cpu.weight.shape == module_to_cuda.weight.shape:
                        weight_swap_jobs.append(
                            (module_to_cpu, module_to_cuda, module_to_cpu.weight.data, module_to_cuda.weight.data)
                        )
                    else:
                        if module_to_cuda.weight.data.device.type != device.type:
                            module_to_cuda.weight.data = module_to_cuda.weight.data.to(device)

        with T.section("synchronize before swap"):
            torch.cuda.current_stream().synchronize()  # this prevents the illegal loss value by ensuring offloading layer's calculation is done

        if not self.use_pinned_memory:
            # Minimize using pinned memory for lower shared GPU RAM usage
            stream = self.stream
            with torch.cuda.stream(stream):
                if self.staging_buffer_a is None:
                    # Create staging buffer as pinned memory (as shared GPU ram). We specify device for correct pinning on multi-GPU systems
                    self.staging_buffer_a = [
                        torch.empty_like(cuda_data_view, device="cpu").pin_memory(device=device)
                        for _, _, cuda_data_view, _ in weight_swap_jobs
                    ]
                    self.staging_buffer_b = [
                        torch.empty_like(cuda_data_view, device="cpu").pin_memory(device=device)
                        for _, _, cuda_data_view, _ in weight_swap_jobs
                    ]

                # Copy weights to staging buffers and record events
                event_b = None
                for sbuf_a, sbuf_b, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(
                    self.staging_buffer_a, self.staging_buffer_b, weight_swap_jobs
                ):
                    # CUDA to staging buffer A, non-blocking copy
                    event_a = torch.cuda.Event()
                    with T.section("cuda to staging A"):
                        sbuf_a.copy_(cuda_data_view.data, non_blocking=True)
                        event_a.record(stream)

                    # Wait for staging buffer B to be ready
                    if event_b is not None:
                        with T.section("wait staging B"):
                            event_b.synchronize()  # synchronize is needed to wait CPU process. wait_event does not work here because it waits on GPU side only

                    # CPU to staging buffer B, CPU to pinned CPU, synchronous copy. Can overlap with CUDA to staging buffer A
                    with T.section("cpu to staging B"):
                        # Making this multithreaded does not help, and 'non_blocking=True' does not help either.
                        sbuf_b.copy_(module_to_cuda.weight.data)  # BOTTLENECK

                    # Wait for staging buffer A to be ready, and CUDA data view can be reused
                    with T.section("wait staging A"):
                        event_a.synchronize()

                    # Staging buffer B to CUDA, non-blocking copy.
                    event_b = torch.cuda.Event()
                    with T.section("staging B to CUDA"):
                        cuda_data_view.copy_(sbuf_b, non_blocking=True)
                        event_b.record(stream)

                    # Staging buffer A to CPU, synchronous copy. Can overlap with staging buffer B to CUDA
                    with T.section("staging A to CPU"):
                        cpu_data_view.copy_(sbuf_a)  # BOTTLENECK

            for sbuf_a, sbuf_b, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(
                self.staging_buffer_a, self.staging_buffer_b, weight_swap_jobs
            ):
                # Update references
                module_to_cuda.weight.data = cuda_data_view
                module_to_cpu.weight.data = cpu_data_view

            sync_event = event_b  # final sync event for CPU to CUDA copy

        else:
            # Use pinned memory for faster transfer between CPU and GPU, but it requires more memory
            if self.pinned_buffer is None:
                with torch.cuda.stream(self.stream):
                    # Create pinned buffer as pinned memory (as shared GPU ram). We specify device for correct pinning on multi-GPU systems
                    self.pinned_buffer = [
                        torch.empty_like(cuda_data_view, device="cpu").pin_memory(device=device)
                        for _, _, cuda_data_view, _ in weight_swap_jobs
                    ]
                self.stream.synchronize()
            released_pinned_buffer = []

            events = [torch.cuda.Event() for _ in weight_swap_jobs]  # Waiting events for GPU to CPU non-blocking copy

            # Copy weights to CPU
            for event, module_pin_buf, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(
                events, self.pinned_buffer, weight_swap_jobs
            ):
                # CUDA to CPU, non-blocking copy
                with torch.cuda.stream(self.stream), T.section("cuda to cpu"):
                    module_pin_buf.copy_(cuda_data_view, non_blocking=True)
                    event.record(self.stream)

            # CPU to CUDA
            for event, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(events, weight_swap_jobs):
                with torch.cuda.stream(self.stream):
                    # Wait for cuda_data_view to be ready
                    with T.section("wait cpu"):
                        self.stream.wait_event(event)

                    # CPU to CUDA, non-blocking copy
                    with T.section("cpu to cuda"):
                        cuda_data_view.copy_(cpu_data_view, non_blocking=True)

            # Update references
            for module_pin_buf, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(
                self.pinned_buffer, weight_swap_jobs
            ):
                module_to_cuda.weight.data = cuda_data_view
                module_to_cpu.weight.data = module_pin_buf
                released_pinned_buffer.append(cpu_data_view)  # CPU data view can be reused as pinned buffer

            # Reuse released pinned buffers
            if not released_pinned_buffer[0].is_pinned():
                # In first time, we need to create pinned buffers because offloaded weights are not pinned yet
                with torch.cuda.stream(self.stream):
                    released_pinned_buffer = [
                        torch.empty_like(cuda_data_view, device="cpu").pin_memory(device=device)
                        for _, _, cuda_data_view, _ in weight_swap_jobs
                    ]
            self.pinned_buffer = released_pinned_buffer

            sync_event = self.stream.record_event()

        if debug_print:
            print(f"[{self.block_type}] Weight swap timing at {self.debug_block_count - 1}:")
            for name, total in T.totals.items():
                print(f"  {name}: {total * 1000:.2f}ms")
            print(
                f"Overall time: {(time.perf_counter() - T.start_time) * 1000:.2f}ms, total time in sections: {sum(T.totals.values()) * 1000:.2f}ms"
            )
        # print(
        #     f"[{self.block_type}] Swapped weights in {time.perf_counter() - start_time:.2f}s. Count of modules swapped: {len(weight_swap_jobs)}"
        # )

        return sync_event

    def swap_weight_devices(self, block_to_cpu: nn.Module, block_to_cuda: nn.Module):
        if self.cuda_available:
            sync_event = self.swap_weight_devices_cuda(self.device, block_to_cpu, block_to_cuda)
        else:
            swap_weight_devices_no_cuda(self.device, block_to_cpu, block_to_cuda)
            sync_event = None
        return sync_event

    def _submit_move_blocks(self, blocks, block_idx_to_cpu, block_idx_to_cuda):
        def move_blocks(bidx_to_cpu, block_to_cpu, bidx_to_cuda, block_to_cuda):
            if self.debug:
                start_time = time.perf_counter()
                print(
                    f"[{self.block_type}] Move block {bidx_to_cpu} to CPU and block {bidx_to_cuda} to {'CUDA' if self.cuda_available else 'device'}"
                )

            dev = self.device.index if self.device.index is not None else torch.cuda.current_device()
            torch.cuda.set_device(dev)

            sync_event = self.swap_weight_devices(block_to_cpu, block_to_cuda)

            if self.debug:
                print(
                    f"[{self.block_type}] Moved blocks {bidx_to_cpu} to CPU and {bidx_to_cuda} to {'CUDA' if self.cuda_available else 'device'} in {time.perf_counter() - start_time:.2f}s"
                )
            return bidx_to_cpu, bidx_to_cuda, sync_event

        block_to_cpu = blocks[block_idx_to_cpu]
        block_to_cuda = blocks[block_idx_to_cuda]

        self.futures[block_idx_to_cuda] = self.thread_pool.submit(
            move_blocks, block_idx_to_cpu, block_to_cpu, block_idx_to_cuda, block_to_cuda
        )

    def _wait_blocks_move(self, block_idx):
        if block_idx not in self.futures:
            return

        if self.debug:
            print(f"[{self.block_type}] Wait for block {block_idx}")
            start_time = time.perf_counter()

        future = self.futures.pop(block_idx)
        _, bidx_to_cuda, sync_event = future.result()

        assert block_idx == bidx_to_cuda, f"Block index mismatch: {block_idx} != {bidx_to_cuda}"

        if self.cuda_available and sync_event is not None:
            # this does not wait CPU side, so the log below should be immediate when pinned memory is used
            torch.cuda.current_stream().wait_event(sync_event)

        if self.debug:
            print(f"[{self.block_type}] Waited for block {block_idx}: {time.perf_counter() - start_time:.2f}s")


class TrainableBlockRingOffloader:
    """Coalesced bidirectional block ring for fused-backward dense training.

    Each streamed block has a pinned CPU master. A small number of equally laid
    out blocks share preallocated GPU byte buffers, so a whole block transfers
    with one copy instead of moving each parameter separately. Fused optimizer
    hooks update a block while it owns a ring slot; eviction writes the updated
    payload back to its CPU master before the slot is reused.
    """

    _backward_writeback_enabled = True

    def __init__(
        self,
        block_type: str,
        blocks: list[nn.Module],
        num_blocks: int,
        blocks_to_swap: int,
        supports_backward: bool,
        device: torch.device,
        *,
        ring_size: int = 2,
        use_pinned_memory: bool = True,
        debug: bool = False,
        pin_pool_blocks: int = 1,
    ) -> None:
        if pin_pool_blocks < 1:
            raise ValueError("pin_pool_blocks must be >= 1")
        if device.type != "cuda":
            raise ValueError("trainable block ring requires CUDA")
        if not supports_backward:
            raise ValueError("trainable block ring requires backward block swapping")
        if not use_pinned_memory:
            raise ValueError("trainable block ring requires pinned host memory")
        if not 0 < blocks_to_swap < num_blocks:
            raise ValueError("trainable block ring requires at least one swapped and one resident block")

        self.block_type = block_type
        self._blocks = blocks
        self.num_blocks = num_blocks
        self.blocks_to_swap = blocks_to_swap
        self.device = device
        self.supports_backward = True
        self.forward_only = False
        self.recompute_requires_wait = True
        self.debug = debug
        self.pin_pool_blocks = pin_pool_blocks
        self.B = min(max(1, ring_size), num_blocks - blocks_to_swap)
        stream_count = min(num_blocks, blocks_to_swap + self.B)
        self.stream_idx = list(range(num_blocks - stream_count, num_blocks))
        self.rank = {block_idx: rank for rank, block_idx in enumerate(self.stream_idx)}
        self.S = len(self.stream_idx)
        self.B = min(self.B, self.S)

        self.copy_stream = torch.cuda.Stream(device=device)
        self.cpu_flat: dict[int, torch.Tensor] = {}
        self.ring_flat: list[torch.Tensor] = []
        self.in_slot: list[int | None] = [None] * self.B
        self.free_event: list[torch.cuda.Event | None] = [None] * self.B
        self.load_event: dict[int, torch.cuda.Event] = {}
        self._entries: dict[int, list[tuple[nn.Module, str, nn.Parameter | None]]] = {}
        self._layout: list[tuple[int, int, torch.dtype, torch.Size]] | None = None
        self._total_bytes = 0
        self._prepared = False
        self._reuse_offloaded_masters = False
        self._promoted_flats: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._phase = "forward"
        self._last_wait_rank: int | None = None

    @staticmethod
    def _block_tensors(block: nn.Module) -> list[tuple[nn.Module, str, nn.Parameter | None, torch.Tensor]]:
        entries = []
        seen = set()
        for module in block.modules():
            for name, parameter in module._parameters.items():
                if parameter is None or id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                entries.append((module, name, parameter, parameter.data))
            for name, buffer in module._buffers.items():
                if buffer is None or id(buffer) in seen:
                    continue
                seen.add(id(buffer))
                entries.append((module, name, None, buffer))
        return entries

    @staticmethod
    def _make_layout(tensors: list[torch.Tensor]) -> tuple[list[tuple[int, int, torch.dtype, torch.Size]], int]:
        layout = []
        total = 0
        for tensor in tensors:
            total = (total + 255) // 256 * 256
            size = tensor.numel() * tensor.element_size()
            layout.append((total, size, tensor.dtype, tensor.shape))
            total += size
        return layout, total

    def _views(self, flat: torch.Tensor) -> list[torch.Tensor]:
        if self._layout is None:
            raise RuntimeError("trainable block ring layout is not initialized")
        return [flat[offset : offset + size].view(dtype).view(shape) for offset, size, dtype, shape in self._layout]

    def _bind(self, block_idx: int, flat: torch.Tensor) -> None:
        for (module, name, parameter), view in zip(self._entries[block_idx], self._views(flat)):
            if parameter is not None:
                parameter.data = view
            else:
                module._buffers[name] = view

    def _masters_still_bound(self, blocks: list[nn.Module]) -> bool:
        if self._layout is None or len(blocks) != self.num_blocks:
            return False
        if set(self.cpu_flat) != set(self.stream_idx) or set(self._entries) != set(self.stream_idx):
            return False
        for block_idx in self.stream_idx:
            flat = self.cpu_flat[block_idx]
            if (
                flat.device.type != "cpu"
                or flat.layout != torch.strided
                or flat.dtype != torch.uint8
                or flat.ndim != 1
                or not flat.is_contiguous()
                or flat.numel() != self._total_bytes
            ):
                return False
            current = self._block_tensors(blocks[block_idx])
            recorded = self._entries[block_idx]
            views = self._views(flat)
            if len(current) != len(recorded) or len(current) != len(views):
                return False
            for (module, name, parameter, tensor), (old_module, old_name, old_parameter), view in zip(current, recorded, views):
                if module is not old_module or name != old_name or parameter is not old_parameter:
                    return False
                if (
                    tensor.device.type != "cpu"
                    or tensor.layout != torch.strided
                    or tensor.dtype != view.dtype
                    or tensor.shape != view.shape
                    or tensor.stride() != view.stride()
                    or tensor.storage_offset() != view.storage_offset()
                    or tensor.is_conj() != view.is_conj()
                    or tensor.is_neg() != view.is_neg()
                    or tensor.untyped_storage()._cdata != view.untyped_storage()._cdata
                ):
                    return False
        return True

    @property
    def _pending_backward_rank(self) -> int | None:
        # Reverse traversal retires the previous rank before starting another,
        # so only the most recent backward wait can still own dirty weights.
        return self._last_wait_rank if self._phase == "backward" else None

    def set_backward_writeback_enabled(self, enabled: bool) -> None:
        """Set the fused update policy at the start of an accumulation microstep."""
        # A truncated replay still belongs to the preceding microstep.
        self.finish_truncated_backward()
        self._backward_writeback_enabled = enabled

    def _evict(self, slot: int, *, writeback: bool = False, retain_owner: bool = False, backward: bool = False) -> None:
        block_idx = self.in_slot[slot]
        if block_idx is None:
            return
        pending = self._pending_backward_rank
        pending_owner = pending is not None and block_idx == self.stream_idx[pending]
        if backward or (pending_owner and not writeback):
            # Both scheduled retirement and unscheduled reuse must fence dX,
            # even when accumulation leaves the CPU master current.
            self.free_event[slot] = torch.cuda.current_stream(self.device).record_event()
            writeback = self._backward_writeback_enabled
            if retain_owner and not writeback:
                self.load_event[block_idx] = self.free_event[slot]
        self._evict_owner(slot, block_idx, writeback=writeback, retain_owner=retain_owner)
        if pending_owner:
            self._last_wait_rank = None

    def _evict_owner(self, slot: int, block_idx: int, *, writeback: bool, retain_owner: bool) -> None:
        with torch.cuda.stream(self.copy_stream):
            free_event = self.free_event[slot]
            if free_event is not None:
                self.copy_stream.wait_event(free_event)
            if writeback:
                self.cpu_flat[block_idx].copy_(self.ring_flat[slot], non_blocking=True)
                if retain_owner:
                    # The next use must not modify the slot while D2H is reading it.
                    event = torch.cuda.Event()
                    event.record(self.copy_stream)
                    self.load_event[block_idx] = event
        if retain_owner:
            return
        self._bind(block_idx, self.cpu_flat[block_idx])
        self.in_slot[slot] = None
        self.free_event[slot] = None
        self.load_event.pop(block_idx, None)

    def _load(self, rank: int, slot: int, *, writeback_owner: bool = False) -> None:
        block_idx = self.stream_idx[rank]
        if self.in_slot[slot] == block_idx:
            self._bind(block_idx, self.ring_flat[slot])
            return
        self._evict(slot, writeback=writeback_owner)
        with torch.cuda.stream(self.copy_stream):
            self.ring_flat[slot].copy_(self.cpu_flat[block_idx], non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.copy_stream)
        self._bind(block_idx, self.ring_flat[slot])
        self.in_slot[slot] = block_idx
        self.load_event[block_idx] = event

    def prepare_block_devices_before_forward(self, blocks: list[nn.Module]) -> None:
        if self._prepared:
            self.finish_truncated_backward(blocks)
            self.copy_stream.synchronize()
            for rank in range(min(self.B, self.S)):
                self._load(rank, rank)
            return

        stream_set = set(self.stream_idx)
        try_reuse = self.pin_pool_blocks > 1 and self._reuse_offloaded_masters and len(blocks) == self.num_blocks
        if try_reuse:
            # Match the regular prepare's CPU conversion before checking bindings.
            for block_idx in self.stream_idx:
                blocks[block_idx].to("cpu")
        reuse = try_reuse and self._masters_still_bound(blocks)
        self._reuse_offloaded_masters = False
        if not reuse:
            self.cpu_flat.clear()
            self._entries.clear()
            self._layout = None
        pool = None
        stride = 0
        for block_idx, block in enumerate(blocks):
            if block_idx not in stream_set:
                block.to(self.device)
                continue

            if reuse:
                self._bind(block_idx, self.cpu_flat[block_idx])
                continue
            if not try_reuse:
                block.to("cpu")
            entries = self._block_tensors(block)
            tensors = [entry[3] for entry in entries]
            layout, total_bytes = self._make_layout(tensors)
            if self._layout is None:
                self._layout = layout
                self._total_bytes = total_bytes
            elif [(size, dtype, shape) for _, size, dtype, shape in layout] != [
                (size, dtype, shape) for _, size, dtype, shape in self._layout
            ]:
                raise ValueError(f"{self.block_type} block {block_idx} is incompatible with the trainable ring layout")

            if self.pin_pool_blocks == 1:
                flat = torch.empty(self._total_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            else:
                rank = self.rank[block_idx]
                pool_offset = rank % self.pin_pool_blocks
                if pool_offset == 0:
                    stride = (self._total_bytes + 255) // 256 * 256
                    count = min(self.pin_pool_blocks, self.S - rank)
                    pool = torch.empty((count - 1) * stride + self._total_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                start = pool_offset * stride
                flat = pool[start : start + self._total_bytes]
            for source, target in zip(tensors, self._views(flat)):
                target.copy_(source)
            self._entries[block_idx] = [(module, name, parameter) for module, name, parameter, _ in entries]
            self.cpu_flat[block_idx] = flat
            self._bind(block_idx, flat)
            if tensors:
                del source, target

        self.ring_flat = [torch.empty(self._total_bytes, dtype=torch.uint8, device=self.device) for _ in range(self.B)]
        self.in_slot = [None] * self.B
        self.free_event = [None] * self.B
        self.load_event.clear()
        for rank in range(self.B):
            self._load(rank, rank)
        self._prepared = True
        torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        _clean_memory_on_device(self.device)

    def finish_truncated_backward(self, blocks: list[nn.Module] | None = None) -> None:
        """Schedule the final fused update even if no earlier rank will replay."""
        del blocks  # Same interface as ModelOffloader. Ring bindings are persistent.
        pending = self._pending_backward_rank
        if pending is not None:
            self._finish_backward_rank(pending, prefetch=False)
        self._phase = "forward"
        self._last_wait_rank = None

    def wait_for_checkpoint(self, block_idx: int) -> None:
        # Multiple arms replay this same resident rank before AccumulateGrad.
        # Only the outer forward wait may interpret repeated rank zero as a
        # new traversal and flush its pending writeback.
        if self._pending_backward_rank is not None and self.rank.get(block_idx) == self._pending_backward_rank:
            return
        self.wait_for_block(block_idx)

    def wait_for_block(self, block_idx: int) -> None:
        rank = self.rank.get(block_idx)
        if rank is None:
            if self._phase != "forward":
                self.finish_truncated_backward()
            return

        previous = self._last_wait_rank
        if self._phase == "forward_done":
            # Only a wait AFTER submission is a replay. Any wait before the next
            # forward submit (including a single nonterminal rank replay) must
            # enter backward so finish_truncated_backward() flushes its update.
            self._phase = "backward"
            self._last_wait_rank = None
        elif self._phase == "backward" and (previous is None or rank > previous or rank == previous == 0):
            self.finish_truncated_backward()
        elif not self.forward_only and previous is not None and rank < previous:
            self._phase = "backward"
            self._finish_backward_rank(previous)

        slot = rank % self.B
        if self.in_slot[slot] != block_idx:
            self._load(rank, slot)
        event = self.load_event.get(block_idx)
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)
        self._last_wait_rank = rank

    def submit_move_blocks_forward(self, blocks: list[nn.Module], block_idx: int) -> None:
        del blocks
        rank = self.rank.get(block_idx)
        if rank is None:
            return
        slot = rank % self.B
        self.free_event[slot] = torch.cuda.current_stream(self.device).record_event()
        if rank + self.B < self.S:
            self._phase = "forward"
            self._load(rank + self.B, slot)
        elif rank == self.S - 1 and not self.forward_only:
            self._phase = "forward_done"
        else:
            self._phase = "forward"

    def _finish_backward_rank(self, rank: int, *, prefetch: bool = True) -> None:
        slot = rank % self.B
        retain = rank < self.B and self.in_slot[slot] == self.stream_idx[rank]
        self._evict(slot, backward=True, retain_owner=retain)
        if prefetch and rank >= self.B:
            self._load(rank - self.B, slot)
        elif prefetch and not retain:
            self._load(rank, slot)

    def set_forward_only(self, forward_only: bool) -> None:
        self.finish_truncated_backward()
        self.synchronize()
        self.forward_only = forward_only

    def synchronize(self) -> None:
        self.copy_stream.synchronize()

    def _reset_events(self) -> None:
        self.free_event = [None] * self.B
        self.load_event.clear()

    def checkpoint_to_cpu(self) -> list[int | None]:
        """Drain work and retire every owner before checkpoint reads/writes.

        Keep ring allocations and Parameter objects intact. In particular, a
        subsequent load must not see an old owner and skip the master-to-slot copy.
        """
        torch.cuda.synchronize(self.device)
        self.copy_stream.synchronize()
        owners = list(self.in_slot)
        for slot in range(self.B):
            self._evict(slot, writeback=True)
        self.copy_stream.synchronize()
        return owners

    def checkpoint_restore_devices(self, owners: list[int | None] | None = None) -> None:
        """Refill retired slots from masters, restoring save layout or fresh load layout."""
        if owners is None:
            owners = [self.stream_idx[rank] for rank in range(self.B)]
            self._phase = "forward"
            self._last_wait_rank = None
        for slot, block_idx in enumerate(owners):
            if block_idx is not None:
                self._load(self.rank[block_idx], slot)
        self.copy_stream.synchronize()
        torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)

    @torch.no_grad()
    def set_trainable_residency(self, blocks_to_swap: int) -> None:
        """Change the streamed suffix at a quiescent optimizer boundary."""
        if blocks_to_swap == self.blocks_to_swap:
            return
        if not self._prepared:
            raise RuntimeError("trainable residency requires a prepared ring")
        if not 0 < blocks_to_swap <= self.num_blocks - self.B:
            raise ValueError("trainable residency must leave room for the existing ring")
        stream_idx = list(range(self.num_blocks - blocks_to_swap - self.B, self.num_blocks))
        old_indices, new_indices = set(self.stream_idx), set(stream_idx)
        promote = sorted(old_indices - new_indices)
        demote = sorted(new_indices - old_indices)
        if any(index not in self._promoted_flats for index in demote):
            raise ValueError("trainable residency can only restore previously streamed blocks")

        # Retire the only possible outstanding update, keeping its allocation
        # available even if a truncated replay ended beyond the first B ranks.
        pending = self._pending_backward_rank
        if pending is not None:
            self._evict(pending % self.B, backward=True, retain_owner=True)
        self.synchronize()

        # Reindex physical buffers by block, not old rank % B. A promoted
        # owner can keep its slot as resident storage, and a demoted resident
        # can become a slot directly after refreshing its pinned master.
        window = stream_idx[: self.B]
        wanted = set(promote) | set(window)
        devices = {index: self._promoted_flats[index][1] for index in demote}
        spare = []
        for owner, flat in zip(self.in_slot, self.ring_flat):
            if owner in wanted:
                devices[owner] = flat
            else:
                spare.append(flat)

        # Allocate before overwriting any old slot so OOM leaves it usable.
        missing = sorted(wanted - devices.keys())
        for index in missing:
            devices[index] = spare.pop() if spare else torch.empty_like(self.ring_flat[0])

        boundary = torch.cuda.current_stream(self.device)
        for slot, owner in enumerate(self.in_slot):
            if self.free_event[slot] is not None:
                boundary.wait_event(self.free_event[slot])
            if owner is not None and owner not in wanted:
                # Its master is current. Invalidate the binding before reuse
                # so a failed copy cannot leave a stale owner on retry.
                self._bind(owner, self.cpu_flat[owner])
                self.in_slot[slot] = None
                self.load_event.pop(owner, None)
        try:
            for index in demote:
                host, device = self._promoted_flats[index]
                host.copy_(device, non_blocking=True)
            for index in missing:
                devices[index].copy_(self.cpu_flat[index], non_blocking=True)
        finally:
            # All old copy streams have drained. Complete only the boundary
            # stream before releasing storage and discarding old slot fences.
            boundary.synchronize()

        for index in missing:
            self._bind(index, devices[index])
        for index in promote:
            self._promoted_flats[index] = (self.cpu_flat.pop(index), devices[index])
        for index in demote:
            host, _ = self._promoted_flats.pop(index)
            self.cpu_flat[index] = host
            if index not in wanted:
                self._bind(index, host)
        self.blocks_to_swap = blocks_to_swap
        self.stream_idx = stream_idx
        self.rank = {index: rank for rank, index in enumerate(stream_idx)}
        self.S = len(stream_idx)
        self.ring_flat = [devices[index] for index in window]
        self.in_slot = window
        self._reset_events()
        self._phase = "forward"
        self._last_wait_rank = None

    def offload_to_cpu(self, blocks: list[nn.Module]) -> None:
        if self._promoted_flats:
            self.set_trainable_residency(self.blocks_to_swap + len(self._promoted_flats))
        if self._pending_backward_rank is not None:
            slot = self._pending_backward_rank % self.B
            self.free_event[slot] = torch.cuda.current_stream(self.device).record_event()
        self.copy_stream.synchronize()
        for slot in range(self.B):
            self._evict(slot, writeback=True)
        self.copy_stream.synchronize()
        for block in blocks:
            block.to("cpu")
        self.ring_flat.clear()
        self.load_event.clear()
        self._reuse_offloaded_masters = self.pin_pool_blocks > 1 and (self._prepared or self._reuse_offloaded_masters)
        self._prepared = False
        self._phase = "forward"
        self._last_wait_rank = None
        _clean_memory_on_device(self.device)


class ModelOffloader(Offloader, FusedArmBackwardGate):
    """
    supports forward offloading
    """

    def __init__(
        self,
        block_type: str,
        blocks: list[nn.Module],
        num_blocks: int,
        blocks_to_swap: int,
        supports_backward: bool,
        device: torch.device,
        use_pinned_memory: bool = False,
        debug: bool = False,
    ):
        super().__init__(block_type, num_blocks, blocks_to_swap, device, use_pinned_memory, debug)

        self.supports_backward = supports_backward
        self.forward_only = not supports_backward  # forward only offloading: can be changed to True for inference
        # Backward-hook moves, kept so a backward that stops early can be completed (finish_truncated_backward).
        self._backward_actions: dict[int, tuple[bool, int, int, bool, int]] = {}
        self._backward_fired: set[int] = set()
        self._training_pass = False

        if self.supports_backward:
            # register backward hooks
            self.remove_handles = []
            for i, block in enumerate(blocks):
                hook = self.create_backward_hook(blocks, i)
                if hook is not None:
                    handle = block.register_full_backward_hook(hook)
                    self.remove_handles.append(handle)

    def set_forward_only(self, forward_only: bool):
        # switching must wait for all pending transfers
        for block_idx in list(self.futures.keys()):
            self._wait_blocks_move(block_idx)

        self.forward_only = forward_only

    def offload_to_cpu(self, blocks: list[nn.Module]):
        """Finish pending swaps and evacuate every block before another large module uses the device."""
        self.set_forward_only(self.forward_only)
        _synchronize_device(self.device)
        for block in blocks:
            block.to("cpu")
        _clean_memory_on_device(self.device)

    def __del__(self):
        if self.supports_backward:
            for handle in self.remove_handles:
                handle.remove()

    def create_backward_hook(self, blocks: list[nn.Module], block_index: int) -> Callable | None:
        # -1 for 0-based index
        num_blocks_propagated = self.num_blocks - block_index - 1
        swapping = num_blocks_propagated > 0 and num_blocks_propagated <= self.blocks_to_swap
        waiting = block_index > 0 and block_index <= self.blocks_to_swap

        if not swapping and not waiting:
            return None

        # create  hook
        block_idx_to_cpu = self.num_blocks - num_blocks_propagated
        block_idx_to_cuda = self.blocks_to_swap - num_blocks_propagated
        block_idx_to_wait = block_index - 1
        self._backward_actions[block_index] = (swapping, block_idx_to_cpu, block_idx_to_cuda, waiting, block_idx_to_wait)

        def backward_hook(module, grad_input, grad_output):
            # A fused pass invokes this block once per arm, so the hook fires once
            # per TRAINABLE arm. Retiring the block on the first firing would move
            # it to the CPU while the remaining arms' backward is still to come.
            if not self.retire_backward_arm(block_index):
                return
            if self.debug:
                print(f"Backward hook for block {block_index}")
            self._backward_fired.add(block_index)

            if swapping:
                self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)
            if waiting:
                self._wait_blocks_move(block_idx_to_wait)

        return backward_hook

    def finish_truncated_backward(self, blocks: list[nn.Module]) -> None:
        """Make the block moves that a backward ending early never triggered.

        The swapped blocks return to the GPU from backward hooks, deepest block
        first. When nothing upstream of block k needs a gradient (frozen leading
        blocks and embeddings in a full fine-tune), autograd never reaches blocks
        below k, their hooks never fire, and the next forward finds the leading
        blocks on the CPU (``mat2 is on cpu``). Call this once per training step,
        after the previous backward has finished: it replays the missing hooks in
        the order backward would have fired them. A complete backward leaves
        nothing to replay, so the call is then a no-op.
        """
        if not self._training_pass:
            return
        lowest_fired = min(self._backward_fired, default=self.num_blocks)
        for block_index in sorted(self._backward_actions, reverse=True):
            if block_index >= lowest_fired:
                continue
            swapping, block_idx_to_cpu, block_idx_to_cuda, waiting, block_idx_to_wait = self._backward_actions[block_index]
            if swapping:
                self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)
            if waiting:
                self._wait_blocks_move(block_idx_to_wait)
        self._backward_fired.clear()
        self._training_pass = False

    def prepare_block_devices_before_forward(self, blocks: list[nn.Module]):
        self.reset_backward_arms()
        self._backward_fired.clear()
        self._training_pass = False
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return

        # Join pending transfers before changing block placement.
        for block_idx in list(self.futures):
            self._wait_blocks_move(block_idx)

        if self.debug:
            print(f"[{self.block_type}] Prepare block devices before forward")

        for b in blocks[0 : self.num_blocks - self.blocks_to_swap]:
            b.to(self.device)
            weighs_to_device(b, self.device)  # make sure weights are on device

        cpu_device = torch.device("cpu")
        for b in blocks[self.num_blocks - self.blocks_to_swap :]:
            weighted_modules = [
                module
                for module in b.modules()
                if hasattr(module, "weight") and module.weight is not None and module.__class__.__name__.endswith("Linear")
            ]
            parameters = [module.weight for module in weighted_modules]
            if parameters and all(parameter.device.type == "cpu" for parameter in parameters):
                for module in weighted_modules:
                    module.weight = None
                try:
                    b.to(self.device)  # move buffers, norms, and biases without round-tripping streamed weights
                finally:
                    for module, parameter in zip(weighted_modules, parameters):
                        module.weight = parameter
            else:
                b.to(self.device)
                weighs_to_device(b, cpu_device)

        _synchronize_device(self.device)
        _clean_memory_on_device(self.device)

    def wait_for_block(self, block_idx: int):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        self._wait_blocks_move(block_idx)

    def submit_move_blocks_forward(self, blocks: list[nn.Module], block_idx: int):
        # check if blocks_to_swap is enabled
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return

        if not self.forward_only:
            # if backward is enabled, we do not swap blocks in forward pass more than blocks_to_swap, because it should be on GPU
            if block_idx >= self.blocks_to_swap:
                return
            self._training_pass = True
            block_idx_to_cpu = block_idx
            block_idx_to_cuda = self.num_blocks - self.blocks_to_swap + block_idx
            block_idx_to_cuda = block_idx_to_cuda % self.num_blocks  # this does nothing for backward offloading
            self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)
            return

        # We use two strategies here for forward-only offloading:
        # 1. If blocks_to_swap is less than half of num_blocks, we swap the num_blocks blocks without wrapping around.
        #   This reduces the number of swaps, so it is especially useful for small blocks_to_swap or lightweight models like Qwen-Image
        # 2. If blocks_to_swap is more than half of num_blocks, we swap the blocks with wrapping around.
        #   This is the common strategy used in most offloading implementations. It transfers all blocks in a wrapping manner.
        #   This is useful for large blocks_to_swap or heavyweight models like Wan/HunyuanVideo, where the transfer time is less significant compared to computation time.

        # current block to swap out (to CPU)
        block_idx_to_cpu = block_idx

        if self.blocks_to_swap < (self.num_blocks // 2):
            # strategy 1: no wrap around
            # If the current block is in the middle blocks that are not swapped, do nothing
            if self.blocks_to_swap <= block_idx < self.num_blocks - self.blocks_to_swap:
                return
            if block_idx < self.blocks_to_swap:
                # move the next block to cuda
                block_idx_to_cuda = (self.num_blocks - self.blocks_to_swap + block_idx) % self.num_blocks
            else:
                # move the previous block to cuda
                block_idx_to_cuda = block_idx - (self.num_blocks - self.blocks_to_swap)
        else:
            # strategy 2: with wrap around
            block_idx_to_cuda = self.num_blocks - self.blocks_to_swap + block_idx
            block_idx_to_cuda = block_idx_to_cuda % self.num_blocks  # this works for forward-only offloading

        self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)


class _DirectCopier:
    """
    Transfer engine for ``LoRAStreamOffloader`` when the masters are *pinned*: copies a flat pinned host
    buffer straight into a flat device buffer on a private copy stream (async Host->Device only).

    This is the seam that isolates all CUDA stream/event primitives from the residency logic. The residency
    side only ever calls ``submit`` / ``wait``; ``_StagedCopier`` (pageable master + worker thread) and a
    future non-CUDA device shim plug in behind the same interface without the residency code changing. Keep
    every ``torch.cuda.*`` transfer primitive inside copiers like this one.
    """

    def __init__(self, device: torch.device, debug: bool = False):
        self.device = device
        self.debug = debug
        self.copy_stream = torch.cuda.Stream(device=device)
        self._events = {}  # key -> cuda.Event recording H2D completion
        self._xfer = {}  # key -> (ev_a, ev_b) transfer-timing events (debug only)

    def submit(self, key, dst_flat: torch.Tensor, src_flat: torch.Tensor | tuple[torch.Tensor, torch.Tensor], gate_event=None):
        """Begin the H2D copy of ``src_flat`` into ``dst_flat``, gated behind ``gate_event`` (compute done with dst)."""
        ev_a = ev_b = None
        with torch.cuda.stream(self.copy_stream):
            if gate_event is not None:
                self.copy_stream.wait_event(gate_event)  # do not overwrite a buffer still used by compute
            if self.debug:
                ev_a = torch.cuda.Event(enable_timing=True)
                ev_b = torch.cuda.Event(enable_timing=True)
                ev_a.record(self.copy_stream)
            if isinstance(src_flat, tuple):
                # Both transfers share the slot fence and completion event.
                first, second = src_flat
                dst_flat[: first.numel()].copy_(first, non_blocking=True)
                dst_flat[first.numel() :].copy_(second, non_blocking=True)
            else:
                dst_flat.copy_(src_flat, non_blocking=True)  # src is pinned -> async H2D
            if self.debug:
                ev_b.record(self.copy_stream)
                self._xfer[key] = (ev_a, ev_b)
        self._events[key] = self.copy_stream.record_event()

    def reserve(self, nbytes: int):
        del nbytes

    def wait(self, key):
        """Return the H2D-completion event for ``key`` (None if nothing is in flight for it)."""
        return self._events.get(key)

    def pop_xfer_timing(self, key):
        """Pop the (start, end) transfer-timing events recorded for ``key`` (debug only)."""
        return self._xfer.pop(key, None)

    def sync(self):
        self.copy_stream.synchronize()

    def reset(self):
        self._events.clear()
        self._xfer.clear()

    def close(self):
        self.sync()


class _StagedCopier:
    """
    Transfer engine for ``LoRAStreamOffloader`` when the masters are kept in *pageable* host memory: each
    H2D is staged through a small pool of pinned buffers filled by a background worker thread. Same
    ``submit`` / ``wait`` interface as ``_DirectCopier``, so the residency code is identical.

    Why: pinning every streaming master (what ``_DirectCopier`` needs) can cost tens of GB of non-pageable
    "shared GPU memory" (notably on Windows). Here the masters stay pageable and only ``num_staging`` pinned
    buffers exist. A pageable->device copy is, inside the CUDA driver, already a synchronous serial
    pageable->pinned->device transfer; doing it ourselves on a worker thread lets the pageable->pinned
    memcpy overlap the previous block's pinned->device DMA and -- crucially -- keeps it off the main thread
    so compute kernel launches are never blocked. That is the whole speed difference versus the old
    synchronous pageable path this replaces.

    Hazards handled:
      - a staging buffer is reused only after the H2D that consumed it has completed (one consume-event per
        buffer; the worker waits on it before overwriting);
      - ``wait`` blocks the caller until the worker has actually enqueued the H2D and recorded its
        completion event, so the residency layer can ``current_stream().wait_event`` it as usual.
    """

    def __init__(self, device: torch.device, num_staging: int = 2, debug: bool = False):
        self.device = device
        self.num_staging = max(1, num_staging)
        self.debug = debug
        self.copy_stream = torch.cuda.Stream(device=device)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._futures = {}  # key -> Future -> (load_event, (ev_a, ev_b))
        self._xfer = {}  # key -> (ev_a, ev_b) transfer-timing events (debug only)
        self._staging = None  # list[pinned uint8 tensor] (lazily sized to the flat block)
        self._staging_free = None  # list[cuda.Event | None]: the H2D that last consumed each buffer
        self._rr = 0  # round-robin staging index (touched only on the worker thread)

    def _ensure_staging(self, nbytes: int):
        if self._staging is None:
            self._staging = [torch.empty(nbytes, dtype=torch.uint8).pin_memory(device=self.device) for _ in range(self.num_staging)]
            self._staging_free = [None] * self.num_staging

    def reserve(self, nbytes: int):
        self._ensure_staging(nbytes)

    def _run(self, dst_flat: torch.Tensor, src_flat: torch.Tensor, gate_event):
        # runs on the worker thread: pageable->pinned memcpy, then enqueue the async pinned->device H2D
        idx = self._rr
        self._rr = (idx + 1) % self.num_staging
        staging = self._staging[idx]

        free_ev = self._staging_free[idx]
        if free_ev is not None:
            free_ev.synchronize()  # CPU(worker) waits until the prior H2D released this buffer -- off main thread

        staging = staging[: src_flat.numel()]
        staging.copy_(src_flat)  # pageable -> pinned, plain CPU memcpy

        ev_a = ev_b = None
        with torch.cuda.stream(self.copy_stream):
            if gate_event is not None:
                self.copy_stream.wait_event(gate_event)  # do not overwrite a dst still used by compute
            if self.debug:
                ev_a = torch.cuda.Event(enable_timing=True)
                ev_b = torch.cuda.Event(enable_timing=True)
                ev_a.record(self.copy_stream)
            dst_flat.copy_(staging, non_blocking=True)  # pinned -> device, async
            if self.debug:
                ev_b.record(self.copy_stream)
            done = self.copy_stream.record_event()  # H2D complete == this staging buffer is free again
        self._staging_free[idx] = done
        return done, (ev_a, ev_b)

    def submit(self, key, dst_flat: torch.Tensor, src_flat: torch.Tensor, gate_event=None):
        self._ensure_staging(src_flat.numel())  # flat uint8 -> numel == byte size
        self._futures[key] = self._pool.submit(self._run, dst_flat, src_flat, gate_event)

    def wait(self, key):
        fut = self._futures.get(key)
        if fut is None:
            return None
        load_event, xfer = fut.result()  # block until the worker enqueued the H2D (tiny if it ran ahead)
        if self.debug and xfer[0] is not None:
            self._xfer[key] = xfer
        return load_event

    def pop_xfer_timing(self, key):
        return self._xfer.pop(key, None)

    def _flush(self):
        for fut in list(self._futures.values()):
            fut.result()

    def sync(self):
        self._flush()
        self.copy_stream.synchronize()

    def close(self):
        self.sync()
        self._pool.shutdown(wait=True)

    def reset(self):
        self._flush()
        self.copy_stream.synchronize()  # ensure all in-flight H2D are done before clearing staging state
        self._futures.clear()
        self._xfer.clear()
        if self._staging is not None:
            self._staging_free = [None] * self.num_staging

    def __del__(self):
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)


def _linear_with_streamed_weight(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Apply a frozen Linear weight using Musubi's scaled-FP8 storage contract."""
    if scale_weight is None:
        compute_weight = weight
    elif scale_weight.ndim < 3:
        compute_weight = weight.to(scale_weight.dtype) * scale_weight
    else:
        out_features, num_blocks, _ = scale_weight.shape
        compute_weight = weight.to(scale_weight.dtype).contiguous().view(out_features, num_blocks, -1)
        compute_weight = (compute_weight * scale_weight).view(weight.shape)
    return torch.nn.functional.linear(inputs, compute_weight, bias)


class _FrozenLinearStreamFunction(torch.autograd.Function):
    """Autograd boundary that reloads an immutable base weight for grad-input."""

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, offloader, layer_rank: int):
        ctx.offloader = offloader
        ctx.layer_rank = layer_rank
        weight, bias, scale_weight = offloader.acquire(layer_rank)
        output = _linear_with_streamed_weight(inputs, weight, bias, scale_weight)
        offloader.release_and_prefetch(layer_rank)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        offloader = ctx.offloader
        layer_rank = ctx.layer_rank
        weight, _, scale_weight = offloader.acquire(layer_rank, backward=True)
        if scale_weight is None:
            compute_weight = weight
        elif scale_weight.ndim < 3:
            compute_weight = weight.to(scale_weight.dtype) * scale_weight
        else:
            out_features, num_blocks, _ = scale_weight.shape
            compute_weight = weight.to(scale_weight.dtype).contiguous().view(out_features, num_blocks, -1)
            compute_weight = (compute_weight * scale_weight).view(weight.shape)
        grad_input = torch.matmul(grad_output, compute_weight)
        offloader.release_and_prefetch(layer_rank, backward=True)
        return grad_input, None, None


@dataclass(frozen=True)
class _ForwardStreamBinding:
    owner: nn.Module
    name: str
    parameter: bool


class ForwardOnlyBlockStreamer:
    """Stream immutable forward-only blocks through a fixed GPU payload ring.

    Unlike the training offloaders, this owns no backward schedule. Every selected
    parameter and buffer in a streamed block has a persistent CPU master; a pre-hook
    binds GPU-ring views before the block runs and a post-hook releases the slot and
    starts the next H2D copy. This also handles quantized modules whose payload lives
    in buffers rather than in a conventional ``weight`` parameter.
    """

    def __init__(
        self,
        block_type: str,
        blocks: list[nn.Module],
        blocks_to_stream: int,
        device: torch.device,
        *,
        ring_size: int = 2,
        use_pinned_memory: bool = False,
    ) -> None:
        if device.type != "cuda":
            raise ValueError("forward-only block streaming requires CUDA")
        if not 1 <= blocks_to_stream <= len(blocks):
            raise ValueError(f"blocks_to_stream must be between 1 and {len(blocks)}")
        if ring_size < 1:
            raise ValueError("forward-only block streaming ring_size must be positive")
        self.block_type = block_type
        self.blocks = blocks
        self.device = device
        self.stream_indices = list(compute_offload_block_indices(len(blocks), blocks_to_stream, h2d_only=True))
        self.rank_by_block = {block: rank for rank, block in enumerate(self.stream_indices)}
        self.ring_size = min(ring_size, len(self.stream_indices))
        self.use_pinned_memory = use_pinned_memory
        self.copier = _DirectCopier(device) if use_pinned_memory else _StagedCopier(device, num_staging=self.ring_size)
        self.bindings: dict[int, list[_ForwardStreamBinding]] = {}
        self.layouts: dict[int, list[tuple[int, torch.dtype, torch.Size]]] = {}
        self.cpu_flat: dict[int, torch.Tensor] = {}
        self.cpu_views: dict[int, list[torch.Tensor]] = {}
        self.ring_flat: list[torch.Tensor] = []
        self.ring_views: list[list[torch.Tensor]] = []
        self.in_slot: list[int | None] = [None] * self.ring_size
        self.free_events: list[torch.cuda.Event | None] = [None] * self.ring_size
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self._prepared = False

    @staticmethod
    def _payload(block: nn.Module) -> tuple[list[_ForwardStreamBinding], list[torch.Tensor]]:
        bindings: list[_ForwardStreamBinding] = []
        tensors: list[torch.Tensor] = []
        for module in block.modules():
            for name, parameter in module.named_parameters(recurse=False):
                if parameter is None:
                    continue
                if parameter.requires_grad:
                    raise ValueError("forward-only block streaming requires frozen parameters")
                bindings.append(_ForwardStreamBinding(module, name, True))
                tensors.append(parameter.detach())
            for name, buffer in module.named_buffers(recurse=False):
                if buffer is None:
                    continue
                bindings.append(_ForwardStreamBinding(module, name, False))
                tensors.append(buffer.detach())
        if not tensors:
            raise ValueError("forward-only block streaming found an empty block payload")
        return bindings, tensors

    @staticmethod
    def _layout(tensors: list[torch.Tensor]) -> tuple[list[tuple[int, torch.dtype, torch.Size]], int]:
        align = 256
        entries = []
        total = 0
        for tensor in tensors:
            total = (total + align - 1) // align * align
            entries.append((total, tensor.dtype, tensor.shape))
            total += tensor.numel() * tensor.element_size()
        return entries, total

    @staticmethod
    def _views(flat: torch.Tensor, layout: list[tuple[int, torch.dtype, torch.Size]]) -> list[torch.Tensor]:
        return [flat[offset : offset + shape.numel() * dtype.itemsize].view(dtype).view(shape) for offset, dtype, shape in layout]

    def _bind(self, block_index: int, views: list[torch.Tensor]) -> None:
        for binding, view in zip(self.bindings[block_index], views):
            if binding.parameter:
                binding.owner._parameters[binding.name] = nn.Parameter(view, requires_grad=False)
            else:
                binding.owner._buffers[binding.name] = view

    def _load(self, rank: int, slot: int) -> None:
        block_index = self.stream_indices[rank]
        if self.in_slot[slot] == block_index:
            self._bind(block_index, self.ring_views[slot])
            return
        previous = self.in_slot[slot]
        if previous is not None:
            self._bind(previous, self.cpu_views[previous])
        source = self.cpu_flat[block_index]
        destination = self.ring_flat[slot][: source.numel()]
        self.copier.submit(block_index, destination, source, self.free_events[slot])
        self._bind(block_index, self.ring_views[slot])
        self.in_slot[slot] = block_index

    def _before(self, block_index: int) -> None:
        rank = self.rank_by_block[block_index]
        slot = rank % self.ring_size
        if self.in_slot[slot] != block_index:
            self._load(rank, slot)
        else:
            self._bind(block_index, self.ring_views[slot])
        event = self.copier.wait(block_index)
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)

    def _after(self, block_index: int) -> None:
        rank = self.rank_by_block[block_index]
        slot = rank % self.ring_size
        self.free_events[slot] = torch.cuda.current_stream(self.device).record_event()
        self._bind(block_index, self.cpu_views[block_index])
        next_rank = rank + self.ring_size
        if next_rank < len(self.stream_indices):
            self._load(next_rank, slot)
        elif rank == len(self.stream_indices) - 1:
            for first_rank in range(self.ring_size):
                self._load(first_rank, first_rank)

    def prepare(self) -> None:
        if self._prepared:
            return
        stream_set = set(self.stream_indices)
        maximum_bytes = 0
        template_signature = None
        for block_index, block in enumerate(self.blocks):
            if block_index not in stream_set:
                block.to(self.device)
                continue
            bindings, tensors = self._payload(block)
            layout, total = self._layout(tensors)
            signature = tuple((tensor.dtype, tensor.shape) for tensor in tensors)
            if template_signature is None:
                template_signature = signature
            elif signature != template_signature:
                raise ValueError("forward-only streamed blocks must have homogeneous payloads")
            flat = torch.empty(total, dtype=torch.uint8, device="cpu")
            if self.use_pinned_memory:
                flat = flat.pin_memory(device=self.device)
            views = self._views(flat, layout)
            for destination, source in zip(views, tensors):
                destination.copy_(source)
            self.bindings[block_index] = bindings
            self.layouts[block_index] = layout
            self.cpu_flat[block_index] = flat
            self.cpu_views[block_index] = views
            self._bind(block_index, views)
            maximum_bytes = max(maximum_bytes, total)

        self.copier.reserve(maximum_bytes)
        template_layout = self.layouts[self.stream_indices[0]]
        self.ring_flat = [torch.empty(maximum_bytes, dtype=torch.uint8, device=self.device) for _ in range(self.ring_size)]
        self.ring_views = [self._views(flat, template_layout) for flat in self.ring_flat]
        for block_index in self.stream_indices:
            block = self.blocks[block_index]
            self.handles.append(block.register_forward_pre_hook(lambda _module, _inputs, index=block_index: self._before(index)))
            self.handles.append(
                block.register_forward_hook(lambda _module, _inputs, _output, index=block_index: self._after(index))
            )
        for rank in range(self.ring_size):
            self._load(rank, rank)
        _synchronize_device(self.device)
        self._prepared = True
        _clean_memory_on_device(self.device)
        print(
            f"ForwardOnlyBlockStreamer[{self.block_type}]: {len(self.stream_indices)} / {len(self.blocks)} blocks, "
            f"ring={self.ring_size}, pinned={self.use_pinned_memory}."
        )

    def close(self) -> None:
        self.copier.close()
        for block_index in self.stream_indices:
            self._bind(block_index, self.cpu_views[block_index])
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


_CONVROT_INT8_MARKERS = ("_convrot_groupsize", "int8_convrot_groupsize")


def _reject_convrot_int8_linear(module: nn.Module, layer_name: str) -> None:
    if any(hasattr(module, marker) for marker in _CONVROT_INT8_MARKERS):
        raise ValueError(
            "layer-granular H2D streaming replaces the ConvRot INT8 forward and corrupts the base output; "
            f"found ConvRot INT8 weights in {layer_name}. Use block-granular swap or disable ConvRot INT8."
        )


class LoRALinearStreamOffloader:
    """H2D-only streaming of individual frozen Linear layers through a GPU ring.

    This is the low-residency counterpart to :class:`LoRAStreamOffloader`.
    Whole-block streaming remains preferable when its ring fits: packing each
    block into one transfer minimizes launch and scheduling overhead. Layer
    streaming instead keeps only ``ring_size`` Linear payloads resident and
    reloads the immutable base weight in its custom backward, allowing every
    transformer block to be offloaded safely during LoRA training.
    """

    def __init__(
        self,
        block_type: str,
        blocks: list[nn.Module],
        num_blocks: int,
        blocks_to_swap: int,
        supports_backward: bool,
        device: torch.device,
        ring_size: int = 2,
        use_pinned_memory: bool = True,
        debug: bool = False,
    ):
        if device.type != "cuda":
            raise ValueError("LoRALinearStreamOffloader currently supports CUDA only")
        self.block_type = block_type
        self._blocks = blocks
        self.num_blocks = num_blocks
        self.blocks_to_swap = blocks_to_swap
        self.supports_backward = supports_backward
        self.forward_only = not supports_backward
        self.device = device
        self.use_pinned_memory = use_pinned_memory
        self.debug = debug

        stream_blocks = list(compute_offload_block_indices(num_blocks, blocks_to_swap, h2d_only=True))
        self.stream_blocks = set(stream_blocks)
        self.layers: list[nn.Linear] = []
        self.layer_names: list[str] = []
        for block_index in stream_blocks:
            block = blocks[block_index]
            for name, module in block.named_modules():
                if not isinstance(module, nn.Linear) or module.weight is None:
                    continue
                if module.weight.requires_grad or (module.bias is not None and module.bias.requires_grad):
                    raise ValueError(
                        "layer-granular H2D streaming requires frozen base Linear parameters; "
                        f"found a trainable parameter in block {block_index}.{name}"
                    )
                _reject_convrot_int8_linear(module, f"block {block_index}.{name}")
                self.layers.append(module)
                self.layer_names.append(f"{block_index}.{name}")

        if not self.layers:
            raise ValueError("layer-granular H2D streaming found no frozen Linear layers")
        self.B = min(ring_size, len(self.layers))
        self.copier = _DirectCopier(device, debug=debug) if use_pinned_memory else _StagedCopier(device, self.B, debug=debug)
        self.cpu_flat: list[torch.Tensor] = []
        self.layouts: list[list[tuple[str, int, torch.dtype, torch.Size]]] = []
        self.ring_flat: list[torch.Tensor] | None = None
        self.in_slot: list[int | None] = [None] * self.B
        self.free_event = [None] * self.B
        self._prepared = False

        for rank, module in enumerate(self.layers):
            module.forward = types.MethodType(self._make_forward(rank), module)

        print(
            f"LoRALinearStreamOffloader[{block_type}]: H2D-only layer streaming. "
            f"{len(self.layers)} Linear layers across {len(stream_blocks)} / {num_blocks} blocks, "
            f"ring={self.B}, pinned={use_pinned_memory}."
        )

    def _make_forward(self, layer_rank: int):
        def forward(module, inputs):
            del module
            return _FrozenLinearStreamFunction.apply(inputs, self, layer_rank)

        return forward

    @staticmethod
    def _tensor_layout(module: nn.Linear) -> tuple[list[tuple[str, int, torch.dtype, torch.Size]], int]:
        tensors = [("weight", module.weight)]
        if module.bias is not None:
            tensors.append(("bias", module.bias))
        scale_weight = getattr(module, "scale_weight", None)
        if scale_weight is not None:
            tensors.append(("scale_weight", scale_weight))
        align = 256
        layout = []
        total = 0
        for name, tensor in tensors:
            total = (total + align - 1) // align * align
            layout.append((name, total, tensor.dtype, tensor.shape))
            total += tensor.numel() * tensor.element_size()
        return layout, total

    @staticmethod
    def _view(flat: torch.Tensor, entry: tuple[str, int, torch.dtype, torch.Size]) -> torch.Tensor:
        _, offset, dtype, shape = entry
        nbytes = shape.numel() * dtype.itemsize
        return flat[offset : offset + nbytes].view(dtype).view(shape)

    def _bind_cpu_views(self, rank: int, flat: torch.Tensor, layout) -> None:
        module = self.layers[rank]
        for entry in layout:
            name = entry[0]
            view = self._view(flat, entry)
            if name == "weight":
                module.weight.data = view
            elif name == "bias":
                module.bias.data = view
            else:
                module._buffers[name] = view

    def _gpu_payload(self, rank: int, slot: int):
        flat = self.ring_flat[slot]
        payload = {entry[0]: self._view(flat, entry) for entry in self.layouts[rank]}
        return payload["weight"], payload.get("bias"), payload.get("scale_weight")

    def _load(self, rank: int, slot: int):
        if self.in_slot[slot] == rank:
            return
        src = self.cpu_flat[rank]
        dst = self.ring_flat[slot][: src.numel()]
        self.copier.submit(rank, dst, src, self.free_event[slot])
        self.in_slot[slot] = rank

    def acquire(self, rank: int, backward: bool = False):
        del backward
        if not self._prepared:
            raise RuntimeError("layer-granular H2D streaming was not prepared before forward")
        slot = rank % self.B
        if self.in_slot[slot] != rank:
            self._load(rank, slot)
        event = self.copier.wait(rank)
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)
        return self._gpu_payload(rank, slot)

    def release_and_prefetch(self, rank: int, backward: bool = False):
        slot = rank % self.B
        self.free_event[slot] = torch.cuda.current_stream(self.device).record_event()
        next_rank = rank - self.B if backward else rank + self.B
        if 0 <= next_rank < len(self.layers):
            self._load(next_rank, slot)
        elif self.forward_only and not backward and rank == len(self.layers) - 1 and len(self.layers) > self.B:
            for first_rank in range(self.B):
                self._load(first_rank, first_rank)

    def set_forward_only(self, forward_only: bool):
        self.copier.sync()
        self.forward_only = forward_only

    def offload_to_cpu(self, blocks: list[nn.Module]):
        """Release the layer ring and evacuate non-streamed block state to CPU."""
        self.copier.sync()
        _synchronize_device(self.device)
        for block in blocks:
            block.to("cpu")
        self.ring_flat = None
        self.in_slot = [None] * self.B
        self.free_event = [None] * self.B
        self.copier.reset()
        self._suspended = True
        _clean_memory_on_device(self.device)

    def _restore_blocks_after_suspend(self, blocks: list[nn.Module]) -> None:
        saved_payloads = []
        for layer in self.layers:
            scale_weight = getattr(layer, "scale_weight", None)
            saved_payloads.append((layer, layer.weight, layer.bias, scale_weight))
            layer.weight = None
            layer.bias = None
            if "scale_weight" in layer._buffers:
                layer._buffers["scale_weight"] = None
        try:
            for block in blocks:
                block.to(self.device)
        finally:
            for layer, weight, bias, scale_weight in saved_payloads:
                layer.weight = weight
                layer.bias = bias
                if "scale_weight" in layer._buffers:
                    layer._buffers["scale_weight"] = scale_weight
        self._suspended = False

    def prepare_block_devices_before_forward(self, blocks: list[nn.Module]):
        if getattr(self, "_suspended", False):
            self._restore_blocks_after_suspend(blocks)
        if not self._prepared:
            cpu_device = torch.device("cpu")
            max_bytes = 0
            layer_rank = 0
            for block_index, block in enumerate(blocks):
                if layer_rank == len(self.layers):
                    break
                streamed_modules = [module for module in block.modules() if module in self.layers]
                payloads = []
                all_streamed_payloads_cpu = bool(streamed_modules)
                for module in streamed_modules:
                    scale_weight = getattr(module, "scale_weight", None)
                    tensors = (module.weight, module.bias, scale_weight)
                    all_streamed_payloads_cpu &= all(tensor is None or tensor.device.type == "cpu" for tensor in tensors)
                    payloads.append((module, *tensors))
                if all_streamed_payloads_cpu:
                    for module, _, _, _ in payloads:
                        module.weight = None
                        module.bias = None
                        if "scale_weight" in module._buffers:
                            module._buffers["scale_weight"] = None
                    try:
                        block.to(self.device)
                    finally:
                        for module, weight, bias, scale_weight in payloads:
                            module.weight = weight
                            module.bias = bias
                            if "scale_weight" in module._buffers:
                                module._buffers["scale_weight"] = scale_weight
                else:
                    block.to(self.device)
                if block_index not in self.stream_blocks:
                    continue
                for module in block.modules():
                    if not isinstance(module, nn.Linear) or module is not self.layers[layer_rank]:
                        continue
                    layout, total = self._tensor_layout(module)
                    flat = torch.empty(total, dtype=torch.uint8, device=cpu_device)
                    if self.use_pinned_memory:
                        flat = flat.pin_memory()
                    for entry in layout:
                        source = getattr(module, entry[0])
                        self._view(flat, entry).copy_(source.detach())
                    self.layouts.append(layout)
                    self.cpu_flat.append(flat)
                    self._bind_cpu_views(layer_rank, flat, layout)
                    max_bytes = max(max_bytes, total)
                    layer_rank += 1
                    if layer_rank == len(self.layers):
                        break
            if layer_rank != len(self.layers):
                raise RuntimeError(f"prepared {layer_rank} streamed Linear layers, expected {len(self.layers)}")
            self.copier.reserve(max_bytes)
            self._prepared = True
        if self.ring_flat is None:
            max_bytes = max(flat.numel() for flat in self.cpu_flat)
            self.ring_flat = [torch.empty(max_bytes, dtype=torch.uint8, device=self.device) for _ in range(self.B)]
        self.free_event = [None] * self.B
        self.copier.reset()
        for rank in range(self.B):
            self._load(rank, rank)
        _synchronize_device(self.device)
        _clean_memory_on_device(self.device)

    def wait_for_block(self, block_idx: int):
        del block_idx

    def submit_move_blocks_forward(self, blocks: list[nn.Module], block_idx: int):
        del blocks, block_idx


class LoRAStreamOffloader(FusedArmBackwardGate):
    """
    H2D-only offloader for training where the base weights are frozen (e.g. LoRA / LoHa / LoKr).

    The classic block swap (``ModelOffloader``) *exchanges* a block: it copies one block back to the
    CPU (Device->Host) while copying the next one in (Host->Device). When the base weights never change,
    the CPU already holds an identical copy, so the D2H half is pure overhead. This offloader keeps a
    permanent (pinned) master copy of every streamed weight on the CPU and only ever copies Host->Device,
    removing the D2H transfer and the CPU-side staging memcpy entirely.

    Layout (N = num_blocks, S = blocks_to_swap, B = ring_size):
      - ``N - S`` blocks stay resident on the GPU permanently.
      - ``S`` "streaming" blocks are placed at even intervals; their ``Linear`` weights live on the CPU
        (pinned) as masters and are streamed into a small ring of ``B`` GPU buffers (default 2: one being
        computed on, one being prefetched). Non-Linear params / buffers of streaming blocks stay resident.

    Mechanics:
      - Because the streamed weights are frozen (no ``.grad`` to preserve), we swap the whole ``module.weight``
        *reference* between its CPU master Parameter and a preallocated GPU ring Parameter, instead of the
        ``.data`` storage trick used by ``ModelOffloader``. No per-step ``cudaMalloc``.
      - All swap weights of a block are packed into a single contiguous (byte) buffer -- one pinned CPU
        buffer per streaming block and one GPU buffer per ring slot -- and the individual weights are
        dtype/shape views into it. Loading a block is therefore a single H2D ``copy_`` instead of one
        per Linear, which removes the per-tensor launch/driver overhead on PCIe/CPU-bound systems.
      - Eviction is free: repoint ``module.weight`` back to the CPU master (no transfer). A ring slot is
        overwritten only when its block is consumed, so the last ``B`` streamed blocks of a pass stay
        resident. On the reverse pass they are exactly the first blocks needed, so the forward<->backward
        turn-around needs no reload.
      - Direction is implicit in the callback: ``submit_move_blocks_forward`` prefetches the block ``B``
        streaming-slots *ahead* (larger index); the backward hook prefetches ``B`` slots *behind* (smaller
        index). No explicit scheduler / no ``prepare_*_before_backward``.
      - ``wait_for_block`` self-heals: if a needed streaming block is not resident in its slot (cold start,
        or an inference pass boundary), it is loaded on demand.
    """

    def __init__(
        self,
        block_type: str,
        blocks: list[nn.Module],
        num_blocks: int,
        blocks_to_swap: int,
        supports_backward: bool,
        device: torch.device,
        ring_size: int = 2,
        use_pinned_memory: bool = True,
        debug: bool = False,
        pin_pool_blocks: int = 1,
    ):
        self._split_offset = None
        if pin_pool_blocks < 1 or (pin_pool_blocks > 1 and not use_pinned_memory):
            raise ValueError("pin_pool_blocks must be positive and pooling requires pinned memory")
        self.pin_pool_blocks = pin_pool_blocks
        self.block_type = block_type
        self._blocks = blocks
        self.num_blocks = num_blocks  # N
        self.blocks_to_swap = blocks_to_swap  # requested S
        self.device = device
        self.use_pinned_memory = use_pinned_memory
        self.supports_backward = supports_backward
        self.forward_only = not supports_backward

        import os

        if not debug:
            debug = os.getenv("MUSUBI_TUNER_OFFLOADER_DEBUG", "0") == "1"
        self.debug = debug
        self.debug_interval = int(os.getenv("MUSUBI_TUNER_OFFLOADER_DEBUG_INTERVAL", "10"))  # steps between prints

        assert device.type == "cuda", "LoRAStreamOffloader currently supports CUDA only"

        # ---- streaming placement: S evenly spaced block indices (midpoint formula -> distinct for S <= N) ----
        stream_idx = list(compute_offload_block_indices(num_blocks, blocks_to_swap, h2d_only=True))
        self.stream_idx = stream_idx
        self.S = len(stream_idx)  # actual streaming count (>=1; dedup is a no-op unless S is close to N)
        self.rank = {b: k for k, b in enumerate(stream_idx)}  # block_idx -> position in stream_idx
        self.is_stream = [b in self.rank for b in range(num_blocks)]
        self.B = min(ring_size, self.S)  # clamp ring to number of streaming blocks

        # ---- finetuning guard: H2D-only must never lose weight updates ----
        for b in stream_idx:
            for m in self._swap_modules(blocks[b]):
                assert not m.weight.requires_grad, (
                    "LoRAStreamOffloader requires frozen base weights (LoRA / no full fine-tune). "
                    f"Found a trainable Linear weight in block {b}."
                )
                # A custom autograd function must re-read this ring-backed weight
                # after checkpoint recomputation instead of retaining its reused view.
                m._musubi_h2d_streamed_weight = True

        # ---- transfer engine: owns the copy stream and all H2D primitives ----
        # pinned masters -> direct async H2D; pageable masters -> stage through a worker thread + pinned pool
        # (low "shared GPU memory" footprint, e.g. on Windows). Both expose the same submit/wait interface.
        if use_pinned_memory:
            self.copier = _DirectCopier(device, debug=self.debug)
        else:
            self.copier = _StagedCopier(device, num_staging=self.B, debug=self.debug)

        # ---- runtime state (GPU buffers allocated lazily in prepare_block_devices_before_forward) ----
        self.cpu_master = {}  # block_idx -> [CPU (pinned) Parameter per swap weight] (views into cpu_flat)
        self.cpu_flat = {}  # block_idx -> one or two uint8 CPU tensors backing the masters
        self.ring_param = None  # [slot] -> [GPU nn.Parameter per swap weight] (views into ring_flat)
        self.ring_flat = None  # [slot] -> flat uint8 GPU tensor backing the ring params
        self._layout = None  # ([byte offset per swap weight], total bytes) shared by all streaming blocks
        self.in_slot = [None] * self.B  # slot -> block_idx currently bound to this slot (or None)
        self.free_event = [None] * self.B  # slot -> cuda.Event recording when compute finished using the slot
        self._module_cache = {}  # block_idx -> [modules with swap weights]

        self._wait_ctx = "fwd"  # context tag for wait/load timing ("fwd" while in the forward loop, "bwd" in hooks)
        if self.debug:
            self._dbg_reset()

        # ---- backward hooks: only where there is work (prefetch this block, or wait the previous one) ----
        if supports_backward:
            self.remove_handles = []
            for i, block in enumerate(blocks):
                if self.is_stream[i]:
                    self.remove_handles.append(block.register_full_backward_pre_hook(self._create_backward_pre_hook(i)))
                hook = self._create_backward_hook(i)
                if hook is not None:
                    self.remove_handles.append(block.register_full_backward_hook(hook))

        print(
            f"LoRAStreamOffloader[{block_type}]: H2D-only block swap. "
            f"{self.S} streaming / {num_blocks} blocks, ring={self.B}, pinned={use_pinned_memory}. "
            f"streaming indices: {stream_idx}"
        )

    # ------------------------------------------------------------------ helpers

    def _swap_modules(self, block: nn.Module) -> list[nn.Module]:
        # same selection rule as ModelOffloader.swap_weight_devices_cuda: Linear layers with a weight
        mods = []
        for _, m in block.named_modules():
            if hasattr(m, "weight") and m.weight is not None and m.__class__.__name__.endswith("Linear"):
                mods.append(m)
        return mods

    def _modules(self, block_idx: int) -> list[nn.Module]:
        cached = self._module_cache.get(block_idx)
        if cached is None:
            cached = self._swap_modules(self._blocks[block_idx])
            self._module_cache[block_idx] = cached
        return cached

    def _bind(self, block_idx: int, params: list[nn.Parameter]):
        for m, p in zip(self._modules(block_idx), params):
            m.weight = p

    @staticmethod
    def _compute_layout(weights: list[torch.Tensor]) -> tuple[list[int], int]:
        """Byte offsets (aligned so ``view(dtype)`` is valid for any element size) and total size of the flat buffer."""
        align = 256
        offsets = []
        total = 0
        for w in weights:
            total = (total + align - 1) // align * align
            offsets.append(total)
            total += w.numel() * w.element_size()
        return offsets, total

    @staticmethod
    def _pinned_split_offset(offsets: list[int], size: int) -> int | None:
        """Split only between weights, and only if power-of-two rounding would waste less RAM."""

        import os

        # PyTorch CUDA checks the CUDA-specific configuration first. Large
        # requests above either threshold are already allocated at exact size.
        config = os.getenv("PYTORCH_CUDA_ALLOC_CONF") or os.getenv("PYTORCH_ALLOC_CONF", "")
        for option in config.split(","):
            key, _, value = option.partition(":")
            if key.strip() in ("pinned_max_cached_size_mb", "pinned_max_round_threshold_mb"):
                if value.strip().isdigit() and size > int(value) * 2**20:
                    return None

        def rounded(n):
            return 1 << (n - 1).bit_length()

        best, cost = None, rounded(size)
        for offset in offsets:
            if 0 < offset < size:
                candidate = rounded(offset) + rounded(size - offset)
                if candidate < cost:
                    best, cost = offset, candidate
        return best

    def _flat_views(
        self, flat: torch.Tensor | tuple[torch.Tensor, torch.Tensor], weights: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        offsets, _ = self._layout
        views = []
        for off, w in zip(offsets, weights):
            if isinstance(flat, tuple):
                first, second = flat
                if off < first.numel():
                    storage = first
                else:
                    storage = second
                    off -= first.numel()
            else:
                storage = flat
            views.append(storage.narrow(0, off, w.numel() * w.element_size()).view(w.dtype).view(w.shape))
        return views

    def _load(self, rank: int, slot: int, ctx: str = "fwd"):
        """Stream the streaming block at ``rank`` into ring ``slot`` (H2D only), repointing weights."""
        blk = self.stream_idx[rank]

        # already resident (e.g. ring survived a re-prepare): the slot content is still identical to the
        # immutable CPU master, so just rebind the weights to the ring -- no transfer needed
        if self.in_slot[slot] == blk:
            self._bind(blk, self.ring_param[slot])
            return

        # evict the slot's current owner: repoint its weights back to the CPU master (no transfer)
        prev = self.in_slot[slot]
        if prev is not None:
            self._bind(prev, self.cpu_master[prev])

        # Coalesced H2D transfer of the whole block, gated behind the slot's free_event (compute done
        # with it). The ring params are views into ring_flat, so the copy bumps their autograd version
        # counter. Checkpointing recomputes ordinary operations before backward; custom autograd functions
        # that retain a weight for grad_input must snapshot marked ring views themselves.
        self.copier.submit(blk, self.ring_flat[slot], self.cpu_flat[blk], self.free_event[slot])

        self._bind(blk, self.ring_param[slot])  # reference swap (no .data trick, no cudaMalloc)
        self.in_slot[slot] = blk

        if self.debug:
            c = self._cur[ctx]
            c["loads"] += 1
            xfer = self.copier.pop_xfer_timing(blk)
            if xfer is not None:
                c["xfer_ev"].append(xfer)

    # ------------------------------------------------------------------ public interface (mirrors ModelOffloader)

    def set_forward_only(self, forward_only: bool):
        self.copier.sync()
        self.forward_only = forward_only

    def offload_to_cpu(self, blocks: list[nn.Module]):
        """Release the block ring and evacuate resident block state to CPU."""
        self.copier.sync()
        _synchronize_device(self.device)
        for block_index in self.stream_idx:
            self._bind(block_index, self.cpu_master[block_index])
        for block in blocks:
            block.to("cpu")
        self.ring_param = None
        self.ring_flat = None
        self.in_slot = [None] * self.B
        self.free_event = [None] * self.B
        self.copier.reset()
        self._suspended = True
        _clean_memory_on_device(self.device)

    def _restore_blocks_after_suspend(self, blocks: list[nn.Module]) -> None:
        for block_index, block in enumerate(blocks):
            if not self.is_stream[block_index]:
                block.to(self.device)
                weighs_to_device(block, self.device)
                continue
            modules = self._modules(block_index)
            weights = [module.weight for module in modules]
            for module in modules:
                module.weight = None
            try:
                block.to(self.device)
            finally:
                for module, weight in zip(modules, weights):
                    module.weight = weight
        self._suspended = False

    def __del__(self):
        if getattr(self, "supports_backward", False):
            for handle in getattr(self, "remove_handles", []):
                handle.remove()

    def prepare_block_devices_before_forward(self, blocks: list[nn.Module]):
        self.reset_backward_arms()
        if self.S == 0:
            return

        if getattr(self, "_suspended", False):
            self._restore_blocks_after_suspend(blocks)

        if self.debug:
            print(f"[{self.block_type}] Prepare block devices before forward (H2D-only)")

        first_time = not self.cpu_master  # device placement is only needed on the very first call
        cpu_device = torch.device("cpu")
        pool = None
        for i, b in enumerate(blocks):
            if not self.is_stream[i]:
                if first_time:
                    b.to(self.device)  # resident block: buffers + Linear weights on GPU permanently
                    weighs_to_device(b, self.device)
                continue

            if first_time:
                mods = self._modules(i)
                parameters = [m.weight for m in mods]
                weights = [parameter.data for parameter in parameters]
                if all(weight.device.type == "cpu" for weight in weights):
                    # A low-RAM loader can place streamed Linear weights directly
                    # on CPU and everything else on the target device. Preserve
                    # those weights while moving norms/biases/buffers, avoiding a
                    # pointless full-block H2D followed immediately by D2H.
                    for module in mods:
                        module.weight = None
                    try:
                        b.to(self.device)
                    finally:
                        for module, parameter in zip(mods, parameters):
                            module.weight = parameter
                else:
                    b.to(self.device)
                    weights = [m.weight.data for m in mods]
                if self._layout is None:
                    self._layout = self._compute_layout(weights)  # first streaming block defines the shared layout
                    if self.block_type == "minimax-h3-block" and self.use_pinned_memory and self.pin_pool_blocks == 1:
                        self._split_offset = self._pinned_split_offset(*self._layout)
                size = self._layout[1]
                if self._split_offset is not None:
                    with torch.cuda.device(self.device):
                        flat = (
                            torch.empty(self._split_offset, dtype=torch.uint8, device=cpu_device, pin_memory=True),
                            torch.empty(size - self._split_offset, dtype=torch.uint8, device=cpu_device, pin_memory=True),
                        )
                elif self.pin_pool_blocks > 1:
                    # Amortize pinned allocator rounding without changing the per-block H2D copy.
                    rank = self.rank[i]
                    offset = rank % self.pin_pool_blocks
                    stride = (size + 255) // 256 * 256
                    if offset == 0:
                        count = min(self.pin_pool_blocks, self.S - rank)
                        with torch.cuda.device(self.device):
                            pool = torch.empty((count - 1) * stride + size, dtype=torch.uint8, device=cpu_device, pin_memory=True)
                    flat = pool.narrow(0, offset * stride, size)
                elif self.use_pinned_memory:
                    # Allocate directly instead of copying an empty pageable block into pinned memory.
                    with torch.cuda.device(self.device):
                        flat = torch.empty(size, dtype=torch.uint8, device=cpu_device, pin_memory=True)
                else:
                    flat = torch.empty(size, dtype=torch.uint8, device=cpu_device)
                master = []
                for m, view in zip(mods, self._flat_views(flat, weights)):
                    view.copy_(m.weight.data)  # one-time D2H into the flat master
                    m.weight.data = view
                    master.append(m.weight)  # keep the original Parameter object as the persistent master
                self.cpu_flat[i] = flat
                self.cpu_master[i] = master
            else:
                # re-prepare (e.g. around in-training sampling): the non-swap parts are already on the device
                # and the CPU masters have stayed on the CPU throughout, so just repoint weights to the masters.
                # IMPORTANT: do NOT call b.to(device) here -- it would drag the CPU masters onto the GPU and
                # they would never be released (every swap block would end up resident).
                self._bind(i, self.cpu_master[i])

        # validate homogeneous streaming blocks (shared ring template)
        template = self.cpu_master[self.stream_idx[0]]
        for b in self.stream_idx[1:]:
            assert len(self.cpu_master[b]) == len(template), f"block {b} has a different number of swap weights"
            for p, t in zip(self.cpu_master[b], template):
                assert p.data.shape == t.data.shape and p.data.dtype == t.data.dtype, (
                    f"block {b} swap-weight shape/dtype differs from the streaming template"
                )

        # preallocate the GPU ring (once); copies happen into these flat buffers, never reallocated
        if self.ring_param is None:
            template_weights = [p.data for p in template]
            self.ring_flat = [torch.empty(self._layout[1], dtype=torch.uint8, device=self.device) for _ in range(self.B)]
            self.ring_param = [
                [nn.Parameter(view, requires_grad=False) for view in self._flat_views(flat, template_weights)]
                for flat in self.ring_flat
            ]

        # reset transfer state and preload the first B streaming blocks. in_slot deliberately survives:
        # after a completed backward pass the ring already holds ranks 0..B-1, so these loads become
        # no-op rebinds (see _load) instead of redundant cold-start transfers.
        self.free_event = [None] * self.B
        self.copier.reset()
        for k in range(self.B):
            self._load(k, k)

        _synchronize_device(self.device)
        _clean_memory_on_device(self.device)

    def wait_for_block(self, block_idx: int):
        if self.S == 0 or not self.is_stream[block_idx]:
            return
        ctx = self._wait_ctx
        if self.debug and ctx == "fwd" and block_idx == self.stream_idx[0]:
            self._dbg_boundary()  # a forward pass is starting -> finalize the previous step's stats
        j = self.rank[block_idx]
        slot = j % self.B
        if self.in_slot[slot] != block_idx:
            # self-healing: not resident (cold start / inference pass boundary / same-direction restart)
            if self.debug:
                self._cur[ctx]["self_heal"] += 1
            self._load(j, slot, ctx)
        ev = self.copier.wait(block_idx)
        if ev is None:
            return
        if not self.debug:
            torch.cuda.current_stream().wait_event(ev)  # compute waits for H2D (GPU-side, does not block CPU)
            return
        # debug: measure the actual GPU stall (idle time the compute stream spends on wait_event)
        s = torch.cuda.current_stream()
        c = self._cur[ctx]
        c["waits"] += 1
        if not ev.query():
            c["not_ready"] += 1  # H2D not finished when compute reached it -> a real stall (cheap, no sync)
        ev_a = torch.cuda.Event(enable_timing=True)
        ev_b = torch.cuda.Event(enable_timing=True)
        ev_a.record(s)
        s.wait_event(ev)
        ev_b.record(s)
        c["stall_ev"].append((ev_a, ev_b))
        # staged copier records its transfer-timing events on the worker thread, so they only become
        # available once wait() has joined it; the direct copier already popped them in _load (returns None)
        xfer = self.copier.pop_xfer_timing(block_idx)
        if xfer is not None:
            c["xfer_ev"].append(xfer)

    def submit_move_blocks_forward(self, blocks: list[nn.Module], block_idx: int):
        # consumed block_idx in the forward pass: free its slot and prefetch the block B streaming-slots ahead
        if self.S == 0 or not self.is_stream[block_idx]:
            return
        j = self.rank[block_idx]
        self.free_event[j % self.B] = torch.cuda.current_stream().record_event()
        if j + self.B < self.S:
            self._load(j + self.B, (j + self.B) % self.B, "fwd")  # same slot as rank j; evicts rank j
        elif self.forward_only and j == self.S - 1 and self.S > self.B:
            # inference: no backward pass will consume the retained tail, and the next forward pass starts
            # from rank 0 again. Wrap around: all tail slots are free once the last streaming block is
            # consumed, so preload the first B ranks now. The H2D overlaps with the remaining (resident)
            # blocks and the output layers, instead of stalling at the start of the next pass (self-heal).
            for k in range(self.B):
                self._load(k, k, "fwd")

    def _create_backward_pre_hook(self, block_index: int):
        """Residency for THIS invocation, whatever the ring scheduling did.

        The post-hook chain below is a schedule: it assumes the backward walks
        the blocks once, downwards, so waiting for ``block_index - 1`` when
        ``block_index`` finishes is enough. A training step that traverses the
        blocks more than once before its single backward breaks that assumption
        at every pass boundary -- the newest pass ends at block 0 and the next
        one starts again at the last block, which the ring no longer holds -- and
        under gradient checkpointing the block's forward is re-run right there,
        against weights that are back on their CPU master.

        This fires before any of the module's own backward nodes, hence before
        the checkpoint recomputation they trigger, and ``wait_for_block`` is a
        no-op for a block the schedule already made resident. So it costs a
        dictionary lookup on the healthy path and reloads the block on the one
        the schedule does not cover.
        """

        def backward_pre_hook(module, grad_output):
            self._wait_ctx = "bwd"
            try:
                self.wait_for_block(block_index)
            finally:
                self._wait_ctx = "fwd"

        return backward_pre_hook

    def _create_backward_hook(self, block_index: int):
        prefetch = self.is_stream[block_index]
        wait_prev = block_index - 1 >= 0 and self.is_stream[block_index - 1]
        if not prefetch and not wait_prev:
            return None

        def retire():
            if prefetch:
                # consumed block_index in backward: free its slot and prefetch B streaming-slots behind
                j = self.rank[block_index]
                self.free_event[j % self.B] = torch.cuda.current_stream().record_event()
                if j - self.B >= 0:
                    self._load(j - self.B, (j - self.B) % self.B, "bwd")  # same slot as rank j; evicts rank j
            if wait_prev:
                self._wait_ctx = "bwd"
                try:
                    self.wait_for_block(block_index - 1)
                finally:
                    self._wait_ctx = "fwd"

        def backward_hook(module, grad_input, grad_output):
            # A fused pass invokes this block once per arm, so the hook fires once
            # per TRAINABLE arm. Retiring the block on the first firing would
            # rebind its weights to the CPU master while the remaining arms have
            # yet to recompute it under gradient checkpointing.
            if not self.retire_backward_arm(block_index):
                return
            if all(grad is None for grad in grad_input):
                # With frozen inputs PyTorch fires both hooks at the output,
                # before checkpoint replay or even eager adapter backward.
                # There is no input edge to wait on. Retire at graph completion
                # without manufacturing gradients for a frozen prefix.
                torch.autograd.Variable._execution_engine.queue_callback(retire)
            else:
                retire()

        return backward_hook

    # ------------------------------------------------------------------ debug timing

    def _dbg_reset(self):
        self._dbg_empty = lambda: {"stall_ev": [], "xfer_ev": [], "waits": 0, "not_ready": 0, "self_heal": 0, "loads": 0}
        self._cur = {"fwd": self._dbg_empty(), "bwd": self._dbg_empty()}
        self._roll = {"fwd": defaultdict(float), "bwd": defaultdict(float)}
        self._step = 0

    def _dbg_boundary(self):
        # finalize the events accumulated for the step that just ended, then print every debug_interval steps
        if not any(self._cur[c]["waits"] or self._cur[c]["loads"] for c in ("fwd", "bwd")):
            return  # very first forward: nothing finished yet
        torch.cuda.synchronize()  # ensure timing events are complete (debug only)
        for ctx in ("fwd", "bwd"):
            c, r = self._cur[ctx], self._roll[ctx]
            r["stall_ms"] += sum(a.elapsed_time(b) for a, b in c["stall_ev"])
            r["xfer_ms"] += sum(a.elapsed_time(b) for a, b in c["xfer_ev"])
            for k in ("waits", "not_ready", "self_heal", "loads"):
                r[k] += c[k]
            self._cur[ctx] = self._dbg_empty()
        self._step += 1
        if self._step % self.debug_interval == 0:
            self._dbg_print()

    def _dbg_print(self):
        n = self.debug_interval
        print(f"[{self.block_type}] H2D-only timing (avg over {n} steps):")
        for ctx in ("fwd", "bwd"):
            r = self._roll[ctx]
            print(
                f"  {ctx}: stall {r['stall_ms'] / n:6.2f} ms/step, H2D {r['xfer_ms'] / n:6.2f} ms/step"
                f" | waits {r['waits'] / n:.1f}, not-ready {r['not_ready'] / n:.1f},"
                f" self-heal {r['self_heal'] / n:.1f}, loads {r['loads'] / n:.1f}"
            )
            self._roll[ctx] = defaultdict(float)
