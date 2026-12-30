"""Training-only Quartet-II integration. Importing this file does not import Quartet-II."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import importlib
import inspect
import json
import os
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


_RNG_LOCK = threading.RLock()
_SCOPE = contextvars.ContextVar("h3_quartet2_block_scope", default=None)
_ACTIVE_PROJECTION = contextvars.ContextVar("h3_quartet2_active_projection", default=None)
_REPLAY_PROJ_NAMES = {"fc1": 0, "fc2": 1, "qkv": 2, "out": 3}
_STATE_FILE = "h3_quartet2_rng.json"
_LIMIT = 1 << 64


def parse_quartet2_replay_cache(spec: str | None) -> dict[int, int]:
    """Parse a replay output cache spec such as 'fc2:46,out:46' or 'fc2:46,out:46,qkv:10'."""
    if spec is None:
        return {}
    if not isinstance(spec, str):
        raise ValueError("--h3_quartet2_replay_cache must be a string")
    raw = spec.strip()
    if not raw:
        return {}
    limits: dict[int, int] = {}
    for item in raw.split(","):
        token = item.strip().lower()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(
                f"Invalid --h3_quartet2_replay_cache entry {token!r}; expected NAME:BLOCKS (for example 'fc2:46,out:46')"
            )
        name, count_s = token.split(":", 1)
        name = name.strip()
        if name not in _REPLAY_PROJ_NAMES:
            raise ValueError(f"Unknown Quartet-II replay cache projection {name!r}; expected one of {tuple(_REPLAY_PROJ_NAMES)}")
        try:
            count = int(count_s.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid --h3_quartet2_replay_cache block count in {token!r}") from exc
        if count < 0 or count > 50:
            raise ValueError(f"--h3_quartet2_replay_cache block count for {name!r} must be between 0 and 50")
        proj_id = _REPLAY_PROJ_NAMES[name]
        if proj_id in limits:
            raise ValueError(f"Duplicate --h3_quartet2_replay_cache projection {name!r}")
        if count > 0:
            limits[proj_id] = count
    return limits


def _env_replay_cache_limits() -> dict[int, int]:
    raw_projs = os.environ.get("H3_QUARTET2_REPLAY_CACHE_PROJS", "").strip()
    if not raw_projs:
        return {}
    default_blocks = int(os.environ.get("H3_QUARTET2_REPLAY_CACHE_BLOCKS", "0") or "0")
    limits: dict[int, int] = {}
    for item in raw_projs.split(","):
        token = item.strip().lower()
        if not token:
            continue
        if ":" in token:
            name, count_s = token.split(":", 1)
            count = int(count_s.strip())
        else:
            name = token
            count = default_blocks
        if name not in _REPLAY_PROJ_NAMES:
            raise ValueError(f"Unknown Quartet-II replay cache projection {name!r}; expected one of {tuple(_REPLAY_PROJ_NAMES)}")
        if count > 0:
            limits[_REPLAY_PROJ_NAMES[name]] = count
    return limits


def validate_quartet2_bf16_tail(tail: int, main_blocks: int | None = None, mx_tail: int = 0) -> None:
    if type(tail) is not int or tail < 0:
        raise ValueError("--h3_quartet2_bf16_tail must be a non-negative integer")
    if type(mx_tail) is not int or mx_tail < 0:
        raise ValueError("--h3_quartet2_mxfp8_tail must be a non-negative integer")
    if main_blocks is not None and (type(main_blocks) is not int or main_blocks <= 0 or tail >= main_blocks):
        raise ValueError("--h3_quartet2_bf16_tail must leave at least one main block using Quartet-II")
    if mx_tail and main_blocks is not None and tail + mx_tail >= main_blocks:
        raise ValueError("Combined BF16 and MXFP8 tails must leave at least one main block using Quartet-II")


def validate_quartet2_training_args(args) -> None:
    backward = getattr(args, "h3_quartet2_backward", "nvfp4")
    tail = getattr(args, "h3_quartet2_bf16_tail", 0)
    mx_tail = getattr(args, "h3_quartet2_mxfp8_tail", 0)
    validate_quartet2_bf16_tail(tail, 50, mx_tail)
    attention = getattr(args, "h3_quartet2_attention", False)
    replay_cache = parse_quartet2_replay_cache(getattr(args, "h3_quartet2_replay_cache", ""))
    if replay_cache:
        if not getattr(args, "h3_quartet2_ffn", False):
            raise ValueError("--h3_quartet2_replay_cache requires --h3_quartet2_ffn")
        if (2 in replay_cache or 3 in replay_cache) and not attention:
            raise ValueError("--h3_quartet2_replay_cache qkv/out requires --h3_quartet2_attention")
    if attention:
        if not getattr(args, "h3_quartet2_ffn", False):
            raise ValueError("--h3_quartet2_attention requires --h3_quartet2_ffn")
        if getattr(args, "h3_checkpoint_keep", "none") not in {"none", "attention"}:
            raise ValueError("--h3_quartet2_attention cannot use --h3_checkpoint_keep qkv/adaln/mlp")
        if getattr(args, "h3_bf16_tma_dw", False):
            raise ValueError("--h3_quartet2_attention cannot use --h3_bf16_tma_dw")
        if getattr(args, "h3_attention_mxfp8", "off") != "off" and not mx_tail:
            raise ValueError("--h3_quartet2_attention with --h3_attention_mxfp8 requires --h3_quartet2_mxfp8_tail > 0")
    if mx_tail and not getattr(args, "h3_quartet2_ffn", False):
        raise ValueError("--h3_quartet2_mxfp8_tail requires --h3_quartet2_ffn")
    if backward != "nvfp4":
        raise ValueError("--h3_quartet2_backward must be nvfp4")
    if not getattr(args, "h3_quartet2_ffn", False):
        if tail:
            raise ValueError("--h3_quartet2_bf16_tail requires --h3_quartet2_ffn")
        return
    if getattr(args, "mixed_precision", None) != "bf16" or not getattr(args, "full_bf16", False):
        raise ValueError("--h3_quartet2_ffn requires BF16 full fine-tuning")
    if getattr(args, "full_fp16", False):
        raise ValueError("--h3_quartet2_ffn does not support FP16")
    if (
        any(getattr(args, name, False) for name in ("fp8_base", "h3_fp8_scaled_mm", "int8_convrot_base", "h3_convrot_int8"))
        or (getattr(args, "h3_int8_attention", "off") or "off") != "off"
    ):
        raise ValueError("--h3_quartet2_ffn cannot be combined with FP8 or INT8")
    if (
        any(
            getattr(args, name, None)
            for name in (
                "network_module",
                "base_weights",
                "network_weights",
                "dim_from_weights",
                "network_args",
                "h3_overlay_weights",
                "h3_lora_token_refiner",
                "h3_convrot_int8_lora_fused",
            )
        )
        or getattr(args, "network_dropout", None) is not None
    ):
        raise ValueError("--h3_quartet2_ffn does not support LoRA or adapter weights")
    if getattr(args, "compile_fullgraph", False):
        raise ValueError("--h3_quartet2_ffn requires regional compile without fullgraph")
    if getattr(args, "h3_swiglu_chunk_rows", 0):
        raise ValueError("--h3_quartet2_ffn cannot use chunked FFNs")
    if getattr(args, "h3_checkpoint_keep", "none") == "mlp":
        raise ValueError("--h3_quartet2_ffn cannot use checkpoint keep=mlp")
    if getattr(args, "h3_freeze_blocks", None):
        raise ValueError("--h3_quartet2_ffn requires every main-block FFN weight to train")
    for expression in getattr(args, "h3_freeze_params", None) or ():
        try:
            pattern = re.compile(expression)
        except re.error as exc:
            raise ValueError(f"invalid --h3_freeze_params pattern {expression!r}: {exc}") from exc
        # The loaded model is checked again; this catches released H3 names before loading.
        for index in range(50):
            if attention and any(pattern.search(f"blocks.{index}.attn.{name}.weight") for name in ("qkv_proj", "out_proj")):
                raise ValueError("--h3_quartet2_attention cannot freeze a main-block attention weight via --h3_freeze_params")
            for projection in ("fc1", "fc2"):
                if pattern.search(f"blocks.{index}.mlp.{projection}.weight"):
                    raise ValueError("--h3_quartet2_ffn cannot freeze a main-block FFN weight")


def _device(device) -> torch.device:
    device = torch.device(device)
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Quartet-II native FFN requires a CUDA device")
    return torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)


@contextlib.contextmanager
def _isolated_rng(device, cpu_seed: int, cuda_seed: int):
    """Restore CPU and only the selected CUDA generator, including on exceptions."""
    device = _device(device)
    devices = [] if device.type == "cpu" else [device.index]
    # Initialization and backends without explicit seeds may use global randint.
    with _RNG_LOCK, torch.random.fork_rng(devices=devices, enabled=True):
        torch.default_generator.manual_seed(cpu_seed)
        if device.type == "cuda":
            torch.cuda.default_generators[device.index].manual_seed(cuda_seed)
        yield


@dataclass(frozen=True)
class Quartet2Backend:
    fn: Any
    mode: Any
    had: torch.Tensor
    device: torch.device
    native: bool = True
    backward: str = "nvfp4"


def _load_native_modules():
    try:
        linear = importlib.import_module("musubi_tuner.minimax_h3.nvfp4.linear")
        quant = importlib.import_module("musubi_tuner.minimax_h3.nvfp4.quant")
        native = importlib.import_module("musubi_tuner.minimax_h3.nvfp4._native")
        fn = linear.Quartet_II_fn
        if not isinstance(fn, type) or not issubclass(fn, torch.autograd.Function):
            raise TypeError("Quartet_II_fn is not an autograd Function")
        expected = ("ctx", "input", "weight", "had", "mode", "disable_backward_quant", "weight_amax", "input_amax", "scratch_amax")
        if tuple(inspect.signature(fn.forward).parameters) != expected:
            raise TypeError("unsupported Quartet_II_fn.forward signature")
        if tuple(inspect.signature(fn.backward).parameters) != ("ctx", "grad_output"):
            raise TypeError("unsupported Quartet_II_fn.backward signature")
        if not callable(linear.get_hadamard_matrix) or not callable(linear._fp4_mm):
            raise TypeError("missing native linear API")
        if not callable(native.native_call):
            raise TypeError("missing native stream binding")
        for name in ("quant_fp4", "rht128_quant_eden", "rht128_requant", "_four_six_fp4_op"):
            if not callable(getattr(quant, name)):
                raise TypeError(f"missing native quant API: {name}")
        mode = quant.NVFP4QuantMode.FOUR_SIX
        return linear, mode
    except Exception as exc:
        raise RuntimeError(
            "the self-contained Quartet-II NVFP4 runtime was not available with the "
            "expected FOUR_SIX/RHT API; the package or its lazy nvcc build may be broken"
        ) from exc


def _checkpoint_maxima(cache, seeds, x, weight):
    from .nvfp4.linear import abs_max

    # A checkpoint closure replays each projection with the same operands.
    # Ring storage can move. Keep only scalar maxima, never a view of a slot.
    key = (seeds, id(weight), weight._version, x.shape, x.device)
    pair = cache.pop(key, None)
    if pair is None:
        pair = cache[key] = (abs_max(weight), abs_max(x))
    return pair


class _NativeProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, backend, seeds, out_rows):
        padded_rows = x.shape[0] + (-x.shape[0] % 128)
        resolved_out_rows = padded_rows if out_rows is None else int(out_rows)
        if not (max(1, padded_rows - 127) <= resolved_out_rows <= padded_rows):
            raise ValueError(f"Quartet-II output_rows ({resolved_out_rows}) must pad to {padded_rows}")
        ctx._h3_backend = backend
        ctx._h3_device = x.device
        ctx._h3_backward_seeds = seeds[2:]
        ctx._h3_valid_rows = x.shape[0]
        ctx._h3_out_rows = resolved_out_rows
        ctx._h3_x_shape = (padded_rows, x.shape[1])
        ctx._h3_w_shape = tuple(weight.shape)
        # The native method saves its own quantized X/W and Hadamard using this
        # actual autograd context. No raw weight or ring view is stored on ctx.
        ctx._h3_explicit_rng = backend.mode is not None and backend.mode is getattr(backend.fn, "explicit_rng_mode", None)
        with contextlib.nullcontext() if ctx._h3_explicit_rng else _isolated_rng(x.device, seeds[0], seeds[1]):
            scope = _SCOPE.get()
            projection = _ACTIVE_PROJECTION.get()
            maxima = (None, None)
            replay_outputs = None
            replay_key = None
            cached_out = None
            if backend.native and scope is not None and scope[2] is not None:
                maxima = _checkpoint_maxima(scope[2], seeds, x, weight)
                if projection is not None:
                    limits = scope[0]._replay_cache_limits or _env_replay_cache_limits()
                    block_limit = limits.get(projection, 0)
                    if block_limit > 0 and scope[1][1] < block_limit:
                        replay_outputs = scope[2].setdefault("_h3_replay_outputs", {})
                        replay_key = (seeds, id(weight), weight._version, x.shape, x.device)
                        entry = replay_outputs.pop(replay_key, None)
                        if entry is not None:
                            tensor, saved_ver = entry
                            if (
                                tensor._version == saved_ver
                                and tensor.device == x.device
                                and tensor.shape == (ctx._h3_x_shape[0], weight.shape[0])
                            ):
                                cached_out = tensor
            ctx._h3_cached_output = cached_out
            try:
                result = backend.fn.forward(ctx, x, weight, backend.had, backend.mode, False, *maxima, None)
            finally:
                ctx._h3_cached_output = None
            if replay_outputs is not None and cached_out is None:
                detached = result.detach()
                replay_outputs[replay_key] = (detached, detached._version)
        if not isinstance(result, torch.Tensor) or result.shape != (ctx._h3_x_shape[0], weight.shape[0]):
            raise RuntimeError("Quartet-II native forward returned an incompatible shape")
        if result.device != x.device or result.dtype != torch.bfloat16:
            raise RuntimeError("Quartet-II native forward returned an incompatible device or dtype")
        return result[:resolved_out_rows] if resolved_out_rows < padded_rows else result

    @staticmethod
    def backward(ctx, grad_output):
        if torch.is_grad_enabled():
            raise RuntimeError("Quartet-II native backward does not support higher-order gradients")
        if grad_output.device != ctx._h3_device or grad_output.dtype != torch.bfloat16:
            raise RuntimeError("Quartet-II native backward requires BF16 gradient output on the projection device")
        if tuple(grad_output.shape) != (ctx._h3_out_rows, ctx._h3_w_shape[0]):
            raise RuntimeError("Quartet-II native backward received an incompatible gradient shape")
        # Slice/expand backward may produce a non-contiguous gradient. This
        # explicit activation copy is required by the native RHT kernels.
        grad_output = grad_output.contiguous()
        if not ctx._h3_backend.native and ctx._h3_out_rows < ctx._h3_x_shape[0]:
            grad_output = torch.nn.functional.pad(grad_output, (0, 0, 0, ctx._h3_x_shape[0] - ctx._h3_out_rows))
        with contextlib.nullcontext() if ctx._h3_explicit_rng else _isolated_rng(ctx._h3_device, *ctx._h3_backward_seeds):
            result = ctx._h3_backend.fn.backward(ctx, grad_output)
        if not isinstance(result, (tuple, list)) or len(result) != 8:
            raise RuntimeError("unsupported Quartet-II native backward return signature")
        dx, dw = result[:2]
        for name, grad, shape in (("dX", dx, ctx._h3_x_shape), ("dW", dw, ctx._h3_w_shape)):
            if not isinstance(grad, torch.Tensor) or tuple(grad.shape) != shape:
                raise RuntimeError(f"Quartet-II native {name} has an incompatible shape")
            if grad.device != ctx._h3_device or grad.dtype != torch.bfloat16:
                raise RuntimeError(f"Quartet-II native {name} has an incompatible device or dtype")
        return dx[: ctx._h3_valid_rows], dw, None, None, None


def _probe_once(backend, x, weight, grad):
    seeds = (0x12345678, 0x23456789, 0x3456789A, 0x456789AB)
    with torch.enable_grad():
        y = _NativeProjection.apply(x, weight, backend, seeds, None)
        dx, dw = torch.autograd.grad(y, (x, weight), grad_outputs=grad)
    return y.detach(), dx.detach(), dw.detach()


def _probe_native_stream(backend):
    """Snapshot forward and backward on a non-default stream while default is busy."""
    if not callable(getattr(torch.cuda, "_sleep", None)):
        raise RuntimeError("cannot verify Quartet-II stream compatibility: torch.cuda._sleep is unavailable")
    device = backend.device
    default = torch.cuda.default_stream(device)
    other = torch.cuda.Stream(device=device)
    with torch.cuda.stream(default):
        a = torch.arange(128 * 128, device=device, dtype=torch.float32).reshape(128, 128)
        x = ((a.remainder(31) - 15) / 16).to(torch.bfloat16).requires_grad_(True)
        w = ((a.t().contiguous().remainder(29) - 14) / 16).to(torch.bfloat16).requires_grad_(True)
        g = ((a.remainder(23) - 11) / 16).to(torch.bfloat16)
        reference = _probe_once(backend, x, w, g)
    # Finish any native work before making an independent reference snapshot.
    torch.cuda.synchronize(device)  # perf-lint-ok: startup preflight stream-isolation probe
    with torch.cuda.stream(default):
        reference = tuple(value.clone() for value in reference)
    default.synchronize()  # perf-lint-ok: startup preflight stream-isolation probe

    # Warm both the backend and the verification allocations on the stream that
    # will run the experiment. Also drain any wrongly dispatched warmup work.
    with torch.cuda.stream(other):
        warm = _probe_once(backend, x, w, g)
        warm_snapshots = tuple(value.clone() for value in warm)
    torch.cuda.synchronize(device)  # perf-lint-ok: startup preflight stream-isolation probe
    del warm, warm_snapshots

    gate = torch.cuda.Event()
    done = torch.cuda.Event()
    try:
        with torch.cuda.stream(default):
            torch.cuda._sleep(200_000_000)
            gate.record()
        with torch.cuda.stream(other):
            candidate = _probe_once(backend, x, w, g)
            # Keep candidate alive through cleanup; compare only these snapshots.
            snapshots = tuple(value.clone() for value in candidate)
            done.record()
        done.synchronize()  # perf-lint-ok: startup preflight stream-isolation probe
        overlapped = not gate.query()
    finally:
        default.synchronize()  # perf-lint-ok: startup preflight stream-isolation probe
    if not overlapped:
        raise RuntimeError("Quartet-II stream probe was inconclusive: default stream finished before the probe")
    for expected, actual in zip(reference, snapshots):
        if not bool(torch.isfinite(actual).all()) or not torch.equal(expected, actual):
            raise RuntimeError("Quartet-II native forward/backward did not respect the current CUDA stream")


def load_quartet2_backend(device, backward="nvfp4") -> Quartet2Backend:
    """Fail before model loading on unsupported hardware, API, or stream behavior."""
    if backward != "nvfp4":
        raise ValueError("Quartet-II backward must be nvfp4")
    device = _device(device)
    if device.type != "cuda":
        raise RuntimeError("Quartet-II native FFN requires CUDA; no pseudoquant fallback is provided")
    capability = torch.cuda.get_device_capability(device)
    if capability not in {(10, 0), (10, 3), (12, 0)}:
        raise RuntimeError(f"Quartet-II native FFN has not been enabled for SM{capability[0]}{capability[1]}")
    try:
        with torch.cuda.device(device):
            with _isolated_rng(device, 0x48335132, 0x48335133):
                linear, mode = _load_native_modules()
                # The native constructor performs one small CPU-to-GPU Hadamard copy;
                # it is shared, never persistent model state, and never a weight copy.
                had = linear.get_hadamard_matrix(128, torch.bfloat16, device)
                if (
                    not isinstance(had, torch.Tensor)
                    or tuple(had.shape) != (128, 128)
                    or had.dtype != torch.bfloat16
                    or had.device != device
                    or not had.is_contiguous()
                ):
                    raise RuntimeError("unsupported Quartet-II Hadamard API")
                backend = Quartet2Backend(linear.Quartet_II_fn, mode, had, device, True, backward)
            # CUDA autograd may run backward on another thread. Do not hold the
            # initialization RNG lock while waiting for the probe to finish.
            _probe_native_stream(backend)
            return backend
    except Exception as exc:
        raise RuntimeError(
            f"Quartet-II native preflight failed on {device} SM{capability[0]}{capability[1]} "
            f"(backward={backward}); a compatible native FOUR_SIX/RHT-EDEN and current-stream build "
            "is required"
        ) from exc


def _transition_root(seed):
    return hashlib.sha256(struct.pack("<Q", seed)).digest()


class Quartet2Engine:
    def __init__(self, backend: Quartet2Backend, *, replay_cache: dict[int, int] | None = None):
        self.backend = backend
        self.backward = getattr(backend, "backward", "nvfp4")
        if self.backward != "nvfp4":
            raise ValueError("Quartet-II backward must be nvfp4")
        device = _device(backend.device)
        if device != backend.device or backend.had.device != device or backend.had.dtype != torch.bfloat16:
            raise ValueError("Quartet-II backend device or Hadamard dtype mismatch")
        if tuple(backend.had.shape) != (128, 128) or not backend.had.is_contiguous():
            raise ValueError("Quartet-II backend requires a contiguous 128x128 Hadamard")
        if backend.native and device.type != "cuda":
            raise ValueError("native Quartet-II requires CUDA")
        root = hashlib.blake2b(digest_size=32, person=b"h3-q2-root-v1")
        root.update(bytes(torch.get_rng_state().tolist()))
        if device.type == "cuda":
            root.update(bytes(torch.cuda.get_rng_state(device).tolist()))
        self._root = root.digest()
        self._root_seed = None
        self._next = 0
        self._bf16_tail_blocks = 0
        self._mxfp8_tail_blocks = 0
        self._attention_enabled = False
        self._main_block_count = None
        self._replay_cache_limits: dict[int, int] = dict(replay_cache) if replay_cache else {}
        self._lock = threading.Lock()

    def next_invocation(self) -> int:
        # Called once by the outer transformer traversal, never by recomputation.
        with self._lock:
            if self._next >= _LIMIT - 1:
                raise RuntimeError("Quartet-II invocation counter exhausted")
            value = self._next
            self._next += 1
            return value

    @staticmethod
    def _validate_token(token):
        if (
            not isinstance(token, tuple)
            or len(token) != 3
            or any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < _LIMIT for v in token)
        ):
            raise ValueError("Quartet-II token must be (invocation, block, arm) unsigned integers")

    @contextlib.contextmanager
    def block_scope(self, token, maxima=None):
        self._validate_token(token)
        previous = _SCOPE.set((self, token, maxima))
        try:
            yield
        finally:
            _SCOPE.reset(previous)

    def seeds_for(self, token, projection: int):
        self._validate_token(token)
        if projection not in (0, 1, 2, 3):
            raise ValueError("Quartet-II projection must be FC1 (0), FC2 (1), QKV (2) or Out (3)")
        payload = struct.pack("<QQQQ", *token, projection)
        with self._lock:
            root = self._root

        def seed(label):
            h = hashlib.blake2b(key=root, digest_size=8, person=b"h3-q2-seed-v1")
            h.update(payload)
            h.update(label)
            return int.from_bytes(h.digest(), "little")

        return tuple(seed(label) for label in (b"forward-cpu", b"forward-cuda", b"backward-cpu", b"backward-cuda"))

    @torch.compiler.disable(recursive=True)
    def project(self, x: torch.Tensor, weight: torch.Tensor, projection: int, *, output_rows: int | None = None) -> torch.Tensor:
        scope = _SCOPE.get()
        if scope is None or scope[0] is not self:
            raise RuntimeError("Quartet-II projection requires its outer block invocation scope")
        if (
            x.ndim != 2
            or weight.ndim != 2
            or x.shape[1] != weight.shape[1]
            or min(x.shape[0], x.shape[1], weight.shape[0]) <= 0
            or x.shape[1] % 128
            or weight.shape[0] % 128
        ):
            raise ValueError("Quartet-II projection requires positive 2D operands with N/K divisible by 128")
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise RuntimeError("Quartet-II projection requires BF16 operands and BF16 master weights")
        if x.device != self.backend.device or weight.device != x.device:
            raise RuntimeError("Quartet-II projection operands must be on the preflight device")
        if not x.is_contiguous() or not weight.is_contiguous():
            raise RuntimeError("Quartet-II projection requires contiguous input and weight")
        if not isinstance(weight, nn.Parameter) or not weight.requires_grad:
            raise RuntimeError("Quartet-II projection requires a trainable original Linear weight")
        padded_rows = x.shape[0] + (-x.shape[0] % 128)
        if output_rows is not None:
            if isinstance(output_rows, bool) or not isinstance(output_rows, int):
                raise ValueError("Quartet-II output_rows must be an integer")
            if not (max(1, padded_rows - 127) <= output_rows <= padded_rows):
                raise ValueError(f"Quartet-II output_rows ({output_rows}) must pad to {padded_rows}")
        if self.backend.native:
            # Preflight the forward allocations and both orientations of dY
            # before saving quantized operands for an impossible backward.
            from .nvfp4.quant import _check_extent

            m, k = padded_rows, x.shape[1]
            n = weight.shape[0]
            _check_extent(m, k, "input")
            _check_extent(n, k, "weight")
            _check_extent(m, n, "gradient", transpose=False)
            _check_extent(m, n, "gradient", transpose=True)
            _check_extent(m, k, "requant", transpose=True)  # Both X and W transpose to K rows.
        elif x.shape[0] % 128:
            x = torch.nn.functional.pad(x, (0, 0, 0, -x.shape[0] % 128))
        seeds = self.seeds_for(scope[1], projection)
        proj_token = _ACTIVE_PROJECTION.set(projection)
        try:
            return _NativeProjection.apply(x, weight, self.backend, seeds, output_rows)
        finally:
            _ACTIVE_PROJECTION.reset(proj_token)

    def state_dict(self):
        with self._lock:
            state = {"version": 2, "backward": self.backward, "root": self._root.hex(), "next_invocation": self._next}
            if self._root_seed is not None:
                state["root_seed"] = self._root_seed
            if self._attention_enabled:
                state["attention"] = True
            if self._attention_enabled or self._mxfp8_tail_blocks:
                state.update(
                    version=5 if self._attention_enabled else 4,
                    bf16_tail_blocks=self._bf16_tail_blocks,
                    mxfp8_tail_blocks=self._mxfp8_tail_blocks,
                    main_block_count=self._main_block_count,
                )
            elif self._bf16_tail_blocks:
                state.update(version=3, bf16_tail_blocks=self._bf16_tail_blocks, main_block_count=self._main_block_count)
            return state

    @staticmethod
    def validate_saved_state(state):
        try:
            if not isinstance(state, dict):
                raise ValueError("expected RNG object")
            root = bytes.fromhex(state["root"])
            # Original states store the full root directly without a seed.
            if "root_seed" in state:
                seed = state["root_seed"]
                if type(seed) is not int or not 0 <= seed < _LIMIT or _transition_root(seed) != root:
                    raise ValueError("invalid RNG root seed")
            value = state["next_invocation"]
            version = state["version"]
            if type(version) is not int or version not in (1, 2, 3, 4, 5) or len(root) != 32:
                raise ValueError("unsupported RNG state version or root")
            saved_backward = "nvfp4" if version == 1 else state["backward"]
            if version == 1 and state.get("backward", "nvfp4") != "nvfp4":
                raise ValueError("invalid legacy backward precision")
            if saved_backward not in ("nvfp4", "mxfp8"):
                raise ValueError("invalid saved backward precision")
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < _LIMIT:
                raise ValueError("invalid invocation counter")
            saved_tail, saved_blocks = 0, None
            if (version == 5 and state.get("attention") is not True) or (version < 5 and "attention" in state):
                raise ValueError("invalid saved attention selection")
            saved_mx = state["mxfp8_tail_blocks"] if version >= 4 else 0
            if version < 4 and "mxfp8_tail_blocks" in state:
                raise ValueError("unexpected MXFP8 tail in legacy state")
            if version >= 3:
                saved_tail, saved_blocks = state["bf16_tail_blocks"], state["main_block_count"]
                if type(saved_mx) is not int or saved_mx < 0 or (version == 4 and not saved_mx):
                    raise ValueError("invalid saved MXFP8 tail selection")
                if (
                    type(saved_tail) is not int
                    or type(saved_blocks) is not int
                    or saved_tail < 0
                    or (version == 3 and not saved_tail)
                    or saved_tail + saved_mx >= saved_blocks
                ):
                    raise ValueError("invalid saved BF16 tail selection")
            elif "bf16_tail_blocks" in state or "main_block_count" in state:
                raise ValueError("unexpected BF16 tail selection in legacy state")
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("invalid Quartet-II training RNG state") from exc
        return root, value, saved_backward, saved_mx, saved_tail, saved_blocks

    def validate_state_dict(self, state):
        root, value, saved_backward, saved_mx, saved_tail, saved_blocks = self.validate_saved_state(state)
        if (state["version"] == 5) != self._attention_enabled:
            raise RuntimeError("Quartet-II resume attention mismatch: check --h3_quartet2_attention")
        if saved_backward != self.backward:
            raise RuntimeError(f"Quartet-II resume backward precision mismatch: state={saved_backward}, current={self.backward}")
        if saved_mx != self._mxfp8_tail_blocks:
            raise RuntimeError("Quartet-II resume MXFP8 tail selection mismatch")
        if saved_tail != self._bf16_tail_blocks or (saved_blocks is not None and saved_blocks != self._main_block_count):
            raise RuntimeError("Quartet-II resume BF16 tail selection mismatch")
        return root, value

    def load_state_dict(self, state):
        root, value = self.validate_state_dict(state)
        with self._lock:
            self._root, self._next = root, value
            self._root_seed = state.get("root_seed")


def _validate_linear(layer, backend, label):
    if (
        type(layer) is not nn.Linear
        or layer.bias is not None
        or getattr(layer.forward, "__self__", None) is not layer
        or getattr(layer.forward, "__func__", None) is not nn.Linear.forward
    ):
        raise ValueError(f"{label} requires unmodified bias-free nn.Linear modules")
    weight = layer.weight
    if (
        not isinstance(weight, nn.Parameter)
        or not weight.requires_grad
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError(f"{label} requires contiguous trainable BF16 master weights")
    if weight.device.type not in ("cpu", "cuda"):
        raise ValueError(f"{label} has an unsupported weight device")
    if weight.device.type == "cuda" and weight.device != backend.device:
        raise ValueError(f"{label} is on a different CUDA device")
    if weight.shape != (layer.out_features, layer.in_features) or min(weight.shape) <= 0 or any(dim % 128 for dim in weight.shape):
        raise ValueError(f"{label} weight dimensions must be divisible by 128")


def install_quartet2_ffns(
    ffns, backend: Quartet2Backend, *, attns=None, replay_cache: dict[int, int] | None = None
) -> Quartet2Engine:
    ffns = list(ffns)
    if not ffns:
        raise ValueError("Quartet-II FFN found no main blocks")
    for index, ffn in enumerate(ffns):
        if getattr(ffn, "_quartet2_engine", None) is not None:
            raise ValueError(f"Quartet-II FFN block {index} is already enabled")
        if ffn.chunk_rows or ffn.checkpoint_keep_mlp:
            raise ValueError(f"Quartet-II FFN block {index} has an incompatible checkpoint or chunk setting")
        for layer in (ffn.fc1, ffn.fc2):
            _validate_linear(layer, backend, f"Quartet-II FFN block {index}")
        if ffn.fc1.out_features != 2 * ffn.fc2.in_features or ffn.fc2.out_features != ffn.fc1.in_features:
            raise ValueError(f"Quartet-II FFN block {index} has incompatible SwiGLU dimensions")
    if attns is not None:
        attns = list(attns)
        if len(attns) != len(ffns):
            raise ValueError("Quartet-II requires one attention per main FFN")
        for index, attn in enumerate(attns):
            label = f"Quartet-II attention block {index}"
            if attn._quartet2_engine is not None:
                raise ValueError(f"{label} is already enabled")
            qkv, out = attn.qkv_proj, attn.out_proj
            for layer in (qkv, out):
                _validate_linear(layer, backend, label)
            if qkv.out_features != 3 * attn.inner_dim or out.in_features != attn.inner_dim or out.out_features != qkv.in_features:
                raise ValueError(f"{label} has incompatible projection dimensions")
    engine = Quartet2Engine(backend, replay_cache=replay_cache)
    if attns is not None:
        engine._attention_enabled = True
        engine._main_block_count = len(ffns)
        for attn in attns:
            attn._quartet2_engine = engine
    for ffn in ffns:
        ffn._quartet2_engine = engine
    return engine


def _wrap_mxfp8_linear(layer: nn.Linear, *, mxfp8_dw: bool = False) -> None:
    from musubi_tuner.minimax_h3.mxfp8_attention import project

    original = layer.forward

    def forward(x):
        if layer.training and torch.is_grad_enabled():
            return project(x, layer.weight, True, False, mxfp8_dw)
        return original(x)

    layer.forward = forward


def select_quartet2_bf16_tail(transformer, tail: int, mx_tail: int = 0, *, mxfp8_dw: bool = False, mx_mode: str = "off") -> None:
    """Assign the final FFNs and optional attention projections in order to MXFP8 and then BF16 before the first training step."""
    ffns = [block.mlp for block in transformer.blocks]
    validate_quartet2_bf16_tail(tail, len(ffns), mx_tail)
    if mx_tail:
        from musubi_tuner.minimax_h3.mxfp8_attention import mxfp8_weight_cache_enabled

        if mxfp8_weight_cache_enabled():
            raise ValueError("MXFP8 FFNs require MUSUBI_TUNER_H3_MXFP8_WEIGHT_CACHE_MIB=0")
    engine = getattr(transformer, "_quartet2_engine", None)
    if not isinstance(engine, Quartet2Engine) or any(getattr(ffn, "_quartet2_engine", None) is not engine for ffn in ffns):
        raise RuntimeError("Quartet-II BF16 tail requires the installed engine on every main FFN")
    attns = [block.attn for block in transformer.blocks] if engine._attention_enabled else []
    if any(attn._quartet2_engine is not engine for attn in attns):
        raise RuntimeError("Quartet-II tail requires the installed engine on every main attention")
    if attns and mx_tail:
        from musubi_tuner.minimax_h3.mxfp8_attention import VALID_MODES, wrap_projection

        if mx_mode == "off":
            mx_mode = "forward_dx_dw" if mxfp8_dw else "forward_dx"
        if mx_mode not in VALID_MODES:
            raise ValueError(f"unsupported MXFP8 attention mode: {mx_mode}")
    mxfp8_dw = mxfp8_dw or mx_mode == "forward_dx_dw"
    with engine._lock:
        if engine._next != 0 or engine._bf16_tail_blocks or engine._mxfp8_tail_blocks:
            raise RuntimeError("Quartet-II BF16 tail must be selected once before training")
        if tail or mx_tail:
            start = len(ffns) - tail - mx_tail
            for ffn in ffns[start : start + mx_tail]:
                _wrap_mxfp8_linear(ffn.fc1, mxfp8_dw=mxfp8_dw)
                _wrap_mxfp8_linear(ffn.fc2, mxfp8_dw=mxfp8_dw)
            for attn in attns[start : start + mx_tail]:
                for layer in (attn.qkv_proj, attn.out_proj):
                    layer.forward = wrap_projection(attn, layer, layer.forward, layer is attn.qkv_proj, mx_mode)
            for attn in attns[start:]:
                attn._quartet2_engine = None
            engine._mxfp8_tail_blocks = mx_tail
            for ffn in ffns[start:]:
                ffn._quartet2_engine = None
            engine._bf16_tail_blocks = tail
            engine._main_block_count = len(ffns)


def _read_resume_state(input_dir):
    path = Path(input_dir) / _STATE_FILE
    if not path.is_file():
        raise RuntimeError("Quartet-II resume requires h3_quartet2_rng.json in the training state")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("cannot read Quartet-II training RNG state") from exc


def _initial_transition_state(engine, directory, seed):
    """Use positive resume_metadata.json global_step, then scheduler last_epoch, then zero.

    The first eight SHA-256 bytes (little endian) depend only on seed and
    step. Expanding that seed to the native 32-byte root consumes no RNG.
    """
    from musubi_tuner.training.resume_utils import recover_global_step

    step = recover_global_step(str(directory))
    payload = f"h3-quartet2:{0 if seed is None else seed}:{step}".encode("ascii")
    root_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return dict(engine.state_dict(), root_seed=root_seed, root=_transition_root(root_seed).hex(), next_invocation=0)


class _ResumePrecheck:
    def __init__(self, engine, transition=None, seed=None, main_block_count=None):
        self.engine = engine
        self.transition = transition
        self.seed = seed
        self.main_block_count = main_block_count
        self.pending = None

    def check(self, _models, input_dir):
        self.pending = None
        if self.transition is not None:
            from musubi_tuner.training.h3_dense_state import verify_dense_source_precision

            directory = Path(input_dir)
            source_enabled = self.engine is None
            expected = "quartet2_to_bf16" if source_enabled else "bf16_to_quartet2"
            if self.transition != expected:
                raise ValueError("Quartet-II transition direction does not match target")
            verify_dense_source_precision(directory, directory / _STATE_FILE, quartet2=source_enabled)
            if source_enabled:
                state = _read_resume_state(directory)
                _, _, _, _, _, saved_blocks = Quartet2Engine.validate_saved_state(state)
                if saved_blocks is not None and self.main_block_count is not None and saved_blocks != self.main_block_count:
                    raise RuntimeError("Quartet-II resume BF16 tail selection mismatch")
            else:
                state = _initial_transition_state(self.engine, directory, self.seed)
                self.engine.validate_state_dict(state)
        elif self.engine is None:
            if (Path(input_dir) / _STATE_FILE).is_file():
                raise RuntimeError("Quartet-II training state requires --h3_quartet2_ffn on resume")
            return
        else:
            state = _read_resume_state(input_dir)
            self.engine.validate_state_dict(state)
        self.pending = (Path(input_dir).resolve(), state)

    def require_pending(self, engine, input_dir):
        if engine is not self.engine or self.pending is None or self.pending[0] != Path(input_dir).resolve():
            raise RuntimeError("Quartet-II resume precheck is missing or belongs to a different state")

    def consume(self, engine, input_dir):
        self.require_pending(engine, input_dir)
        _, state = self.pending
        self.pending = None
        return state


def register_quartet2_resume_precheck(accelerator, network, enabled, *, resume_precision_transition=None, seed=None):
    transformer = accelerator.unwrap_model(network).transformer
    blocks = getattr(transformer, "blocks", None)
    main_block_count = len(blocks) if blocks is not None else None
    engine = None
    if enabled:
        engine = getattr(transformer, "_quartet2_engine", None)
        if engine is None:
            raise RuntimeError("Quartet-II resume precheck requires the installed engine")
    guard = _ResumePrecheck(engine, resume_precision_transition, seed, main_block_count=main_block_count)
    guard.handle = accelerator.register_load_state_pre_hook(guard.check)
    return guard


def register_quartet2_state_hooks(accelerator, network, *, resume_precheck=None):
    transformer = accelerator.unwrap_model(network).transformer
    engine = getattr(transformer, "_quartet2_engine", None)
    if engine is None:
        raise RuntimeError("Quartet-II state hooks require the installed engine")

    def save_hook(_models, _weights, output_dir):
        if accelerator.is_main_process:
            (Path(output_dir) / _STATE_FILE).write_text(json.dumps(engine.state_dict()), encoding="utf-8")

    def load_hook(_models, input_dir):
        state = _read_resume_state(input_dir) if resume_precheck is None else resume_precheck.consume(engine, input_dir)
        engine.load_state_dict(state)

    return (accelerator.register_save_state_pre_hook(save_hook), accelerator.register_load_state_pre_hook(load_hook))


def register_quartet2_disabled_state_hooks(accelerator, network, *, resume_precheck=None):
    unwrapped_network = accelerator.unwrap_model(network)

    def save_hook(models, _weights, output_dir):
        if accelerator.is_main_process and any(accelerator.unwrap_model(model) is unwrapped_network for model in models):
            (Path(output_dir) / _STATE_FILE).unlink(missing_ok=True)

    def load_hook(_models, input_dir):
        if resume_precheck is not None and resume_precheck.transition == "quartet2_to_bf16":
            resume_precheck.consume(None, input_dir)
            return
        if (Path(input_dir) / _STATE_FILE).is_file():
            raise RuntimeError("Quartet-II training state requires --h3_quartet2_ffn on resume")

    return (accelerator.register_save_state_pre_hook(save_hook), accelerator.register_load_state_pre_hook(load_hook))
