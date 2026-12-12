from contextlib import nullcontext

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3.activation_offload import (
    COMPRESSION_MIN_BYTES,
    ReusableActivationOffloader,
    _fp8_payload_layout,
    _OffloadedTensor,
    _pinned_capacity,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="reusable activation offload requires CUDA")


class _FakeEvent:
    def __init__(self) -> None:
        self.synchronize_calls = 0

    def synchronize(self) -> None:
        self.synchronize_calls += 1

    def record(self, stream):
        pass


class _CPUStream:
    device = torch.device("cpu")

    def __init__(self):
        self.waits = []

    def wait_event(self, event):
        self.waits.append(event)

    def record_event(self):
        return _FakeEvent()


@pytest.fixture
def cpu_offloader(monkeypatch):
    """Keep the real saved-tensor hooks and copies, replacing only CUDA plumbing."""
    with monkeypatch.context() as init:
        init.setattr(torch.cuda, "is_available", lambda: True)
        init.setattr(torch.cuda, "Stream", _CPUStream)
        offloader = ReusableActivationOffloader()
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: _CPUStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    return offloader


def _checkpoint_square(offloader, x, block_index=0):
    with offloader.context(block_index):
        return checkpoint(lambda value: value**2, x, use_reentrant=False)


@pytest.mark.parametrize("separate_forwards", [False, True])
def test_live_checkpoint_inputs_are_independent(cpu_offloader, separate_forwards):
    first, second = (torch.tensor(x, requires_grad=True) for x in (2.0, 3.0))
    cpu_offloader.begin_forward()
    a = _checkpoint_square(cpu_offloader, first)
    if separate_forwards:
        cpu_offloader.begin_forward()
    b = _checkpoint_square(cpu_offloader, second)
    (a + b).backward()
    assert [first.grad.item(), second.grad.item()] == [4.0, 6.0]


def test_repeated_unpack_after_another_forward_keeps_the_original_input(cpu_offloader):
    x = torch.tensor(2.0, requires_grad=True)
    a = _checkpoint_square(cpu_offloader, x)
    assert torch.autograd.grad(a, x, retain_graph=True)[0].item() == 4.0
    cpu_offloader.begin_forward()
    b = _checkpoint_square(cpu_offloader, torch.tensor(3.0, requires_grad=True))
    (a + b).backward()
    assert x.grad.item() == 4.0


def test_fused_h3_checkpoint_gradients_match_without_offloading(cpu_offloader):
    from test_minimax_h3_model import _tiny_config, _tiny_inputs

    from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer

    torch.manual_seed(17)
    model = MiniMaxH3Transformer(_tiny_config())
    arms = [(_tiny_inputs(), None), (_tiny_inputs(), torch.no_grad), (_tiny_inputs(), None)]

    def gradients():
        model.zero_grad(set_to_none=True)
        first, frozen, second = model.forward_fused(arms)
        assert not frozen.video.requires_grad
        (first.video.square().mean() + second.audio.square().mean()).backward()
        return {name: p.grad for name, p in model.named_parameters() if p.grad is not None}

    model.enable_gradient_checkpointing(False)
    expected = gradients()
    model.enable_gradient_checkpointing(True)
    model.reusable_activation_offloader = cpu_offloader
    actual = gradients()
    assert cpu_offloader.pooled_bytes > 0
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, msg=name)


def test_single_branch_reuses_the_same_checkpoint_storage(cpu_offloader):
    pointers = []
    for value in (2.0, 3.0, 4.0):
        x = torch.tensor(value, requires_grad=True)
        cpu_offloader.begin_forward()
        y = _checkpoint_square(cpu_offloader, x)
        pointers.append(next(iter(cpu_offloader._handles.values())).cpu.data_ptr())
        y.backward()
        assert x.grad.item() == 2 * value
        assert cpu_offloader.pooled_bytes == x.element_size()
    assert len(set(pointers)) == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", ["zero", "max", "nonfinite"])
def test_fp8_activation_extremes(cpu_offloader, dtype, case):
    class SaveInput(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value)
            return value

    cpu_offloader.set_offload_dtype("fp8_e4m3")
    x = torch.zeros(COMPRESSION_MIN_BYTES // 2, dtype=dtype)
    if case == "max":
        x.fill_(torch.finfo(dtype).max)
        x[0].neg_()
    elif case == "nonfinite":
        x[:5] = torch.tensor([float("inf"), -float("inf"), float("nan"), 2.0, -1e-6], dtype=dtype)
    x.requires_grad_()
    with cpu_offloader.context(0):
        y = SaveInput.apply(x)
    handle = next(iter(cpu_offloader._handles.values()))
    assert handle.compressed
    if case == "zero":
        assert handle.cpu[-4:].view(torch.float32).item() == 1.0
    (restored,) = y.grad_fn.saved_tensors
    if case == "nonfinite":
        assert torch.isposinf(restored[0]) and torch.isneginf(restored[1]) and torch.isnan(restored[2])
        assert torch.isfinite(restored[3:]).all()
        assert restored[3].item() == 2.0
    else:
        assert torch.equal(restored, x)


def _offloader_without_cuda(offload_dtype: str = "none") -> ReusableActivationOffloader:
    offloader = object.__new__(ReusableActivationOffloader)
    offloader._handles = {}
    offloader._pool = {}
    offloader._offload_dtype = offload_dtype
    return offloader


def _handle(block_index: int, *, consumed: bool, gpu: torch.Tensor | None = None, h2d_event=None) -> _OffloadedTensor:
    return _OffloadedTensor(
        block_index=block_index,
        ordinal=0,
        cpu=torch.zeros(1),
        device=torch.device("cpu"),
        d2h_event=None,
        gpu=gpu,
        h2d_event=h2d_event,
        consumed=consumed,
    )


def test_reusable_activation_prefetch_skips_consumed_handle(monkeypatch) -> None:
    offloader = _offloader_without_cuda()
    current = _handle(2, consumed=True)
    previous = _handle(1, consumed=True)
    offloader._handles[(previous.invocation, 1, 0)] = previous
    scheduled = []
    monkeypatch.setattr(offloader, "_schedule", scheduled.append)

    offloader._prefetch_previous(current)

    assert scheduled == []


def test_reset_drops_prefetch_without_recycling_a_live_save(cpu_offloader):
    x = torch.tensor(2.0, requires_grad=True)
    a = _checkpoint_square(cpu_offloader, x)
    handle = next(iter(cpu_offloader._handles.values()))
    cpu_offloader._schedule(handle)
    cpu_offloader.begin_forward()
    assert handle.gpu is not None
    cpu_offloader.reset()
    assert handle.gpu is None
    del handle
    b = _checkpoint_square(cpu_offloader, torch.tensor(3.0, requires_grad=True))
    (a + b).backward()
    assert x.grad.item() == 4.0


def test_discarded_checkpoint_reuses_storage_after_pending_prefetch(cpu_offloader):
    x = torch.tensor(2.0, requires_grad=True)
    y = _checkpoint_square(cpu_offloader, x)
    handle = next(iter(cpu_offloader._handles.values()))
    cpu_offloader._schedule(handle)
    event = handle.slot.last_read
    del y, handle
    cpu_offloader.begin_forward()
    _checkpoint_square(cpu_offloader, x).backward()
    assert cpu_offloader.pooled_bytes == x.element_size()
    assert event in cpu_offloader._d2h_stream.waits
    assert event.synchronize_calls == 0


def test_reusable_activation_reset_is_callable_without_a_pending_forward(cpu_offloader) -> None:
    cpu_offloader.reset()
    assert not cpu_offloader._handles


def test_fp8_payload_layout_reserves_an_aligned_scale_slot() -> None:
    # One byte per element, then the float32 scale at a four-byte-aligned offset.
    assert _fp8_payload_layout(1024) == (1024, 1028)
    assert _fp8_payload_layout(1023) == (1024, 1028)
    assert _fp8_payload_layout(1) == (4, 8)


def test_pinned_capacity_keeps_the_scale_slot_out_of_the_power_of_two() -> None:
    numel = 1 << 20
    # Uncompressed sizing is unchanged: a pure power of two in element units.
    assert _pinned_capacity(numel, numel) == numel
    assert _pinned_capacity(numel - 1, numel - 1) == numel
    # Compressed sizing is one byte per element plus the scale, not a full
    # doubling of the pinned block.
    _, required = _fp8_payload_layout(numel)
    assert _pinned_capacity(numel, required) == numel + 4
    # Half the bf16 payload the same activation would otherwise pin.
    assert _pinned_capacity(numel, required) < numel * 2


@pytest.mark.parametrize(("growth_mib", "bf16_mib", "fp8_mib"), [(4, 20, 20), (8, 24, 24)])
def test_pinned_capacity_uses_byte_quanta_without_losing_fp8_scale(growth_mib, bf16_mib, fp8_mib) -> None:
    mib = 1 << 20
    bf16_numel = 9 * mib
    assert _pinned_capacity(bf16_numel, bf16_numel, 2, growth_mib) * 2 == bf16_mib * mib
    fp8_numel = 17 * mib
    _, required = _fp8_payload_layout(fp8_numel)
    assert _pinned_capacity(fp8_numel, required, 1, growth_mib) == fp8_mib * mib
    assert _pinned_capacity(fp8_numel, required, 1, growth_mib) >= required
    # Tiny saved tensors retain the smaller geometric capacity.
    assert _pinned_capacity(1000, 1000, 2, growth_mib) == 1024
    # A power-of-two payload with its scale remains representable.
    numel = 16 * mib
    _, required = _fp8_payload_layout(numel)
    assert _pinned_capacity(numel, required, 1, growth_mib) == required


def test_invalid_growth_is_rejected_before_cuda_initialization() -> None:
    with pytest.raises(ValueError, match="unsupported activation offload growth"):
        ReusableActivationOffloader(growth_mib=2)


def test_model_passes_growth_to_offloader(monkeypatch) -> None:
    from types import SimpleNamespace

    from musubi_tuner.minimax_h3 import model

    target = SimpleNamespace()
    monkeypatch.setattr(model, "ReusableActivationOffloader", lambda *, growth_mib: growth_mib)
    model.MiniMaxH3Transformer.enable_reusable_activation_offload(target, growth_mib=8)
    assert target.reusable_activation_offloader == 8


def test_offload_dtype_rejects_unknown_values() -> None:
    offloader = _offloader_without_cuda()
    with pytest.raises(ValueError, match="unsupported activation offload dtype"):
        offloader.set_offload_dtype("int8")


def test_offload_dtype_default_never_compresses() -> None:
    offloader = _offloader_without_cuda()
    assert offloader.offload_dtype == "none"
    assert not offloader._should_compress(torch.zeros(1 << 21, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("dtype", "numel", "expected"),
    [
        (torch.bfloat16, COMPRESSION_MIN_BYTES, True),
        (torch.float16, COMPRESSION_MIN_BYTES, True),
        # Below the byte threshold the payload contributes nothing to bandwidth,
        # so exactness is kept for free.
        (torch.bfloat16, 16, False),
        # fp32 is never silently squashed to three mantissa bits.
        (torch.float32, COMPRESSION_MIN_BYTES, False),
        (torch.int64, COMPRESSION_MIN_BYTES, False),
        (torch.bool, COMPRESSION_MIN_BYTES, False),
    ],
)
def test_fp8_compression_selects_only_large_half_precision_tensors(dtype, numel, expected) -> None:
    offloader = _offloader_without_cuda("fp8_e4m3")
    tensor = torch.zeros(numel, dtype=dtype)

    assert offloader._should_compress(tensor) is expected


def test_fp8_round_trip_stays_within_e4m3_resolution() -> None:
    torch.manual_seed(0)
    tensor = torch.randn(512, 768, dtype=torch.bfloat16)
    handle = _handle(0, consumed=False)
    handle.compressed = True
    handle.shape = tensor.shape
    handle.dtype = tensor.dtype
    handle.numel = tensor.numel()

    buffer = ReusableActivationOffloader._quantize(tensor)
    restored = ReusableActivationOffloader._dequantize(buffer, handle)

    assert buffer.dtype is torch.uint8
    assert buffer.numel() == _fp8_payload_layout(tensor.numel())[1]
    assert restored.dtype is tensor.dtype
    assert restored.shape == tensor.shape
    reference = tensor.float()
    error = (restored.float() - reference).abs()
    # e4m3 keeps three mantissa bits, so a well-scaled value carries at most a
    # 2^-4 relative error; the tail is measured against the per-tensor amax.
    assert (error <= 0.07 * reference.abs() + 1e-3 * reference.abs().amax()).all()
    assert error.max() < reference.abs().amax()


def test_fp8_round_trip_is_deterministic_and_preserves_zero_and_nan() -> None:
    tensor = torch.randn(64, 64, dtype=torch.bfloat16)
    first = ReusableActivationOffloader._quantize(tensor)
    second = ReusableActivationOffloader._quantize(tensor)
    assert torch.equal(first, second)

    handle = _handle(0, consumed=False)
    handle.compressed, handle.shape, handle.dtype, handle.numel = True, tensor.shape, tensor.dtype, tensor.numel()

    zeros = torch.zeros_like(tensor)
    assert not ReusableActivationOffloader._dequantize(ReusableActivationOffloader._quantize(zeros), handle).any()

    poisoned = tensor.clone()
    poisoned[0, 0] = float("nan")
    restored = ReusableActivationOffloader._dequantize(ReusableActivationOffloader._quantize(poisoned), handle)
    assert torch.isnan(restored[0, 0])
    assert torch.isfinite(restored[1:]).all()


def _simulated_offload_hooks(compress: bool, seen: list[torch.Tensor]):
    """Drive the real pack-side writer and unpack-side reader over a memcpy.

    This is the compressed path with the CUDA plumbing removed: ``_quantize``
    lays the bytes out, a plain copy stands in for the D2H/H2D round trip, and
    ``_dequantize`` reads them back through the same offset arithmetic. Any
    disagreement between the writer's and the reader's view of the buffer shows
    up here without a GPU.
    """
    offloader = _offloader_without_cuda("fp8_e4m3" if compress else "none")

    def pack(tensor: torch.Tensor):
        seen.append(tensor)
        if not offloader._should_compress(tensor):
            return tensor
        handle = _handle(0, consumed=False)
        handle.compressed = True
        handle.shape, handle.dtype, handle.numel = tensor.shape, tensor.dtype, tensor.numel()
        packed = ReusableActivationOffloader._quantize(tensor)
        staged = torch.empty(packed.shape, dtype=packed.dtype)
        staged.copy_(packed)
        return (staged, handle)

    def unpack(value):
        if isinstance(value, tuple):
            return ReusableActivationOffloader._dequantize(*value)
        return value

    return pack, unpack


def _checkpointed_block(hidden: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    def block(value: torch.Tensor) -> torch.Tensor:
        normed = value * torch.rsqrt(value.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(value.dtype)
        return value + torch.nn.functional.silu(normed @ w1) @ w2

    return checkpoint(block, hidden, use_reentrant=False)


def test_checkpoint_offloads_only_the_block_boundary_hidden_states() -> None:
    # The 1 MiB threshold is chosen for the population this hook actually sees.
    # Non-reentrant checkpoint installs its own inner saved-tensor hooks, so
    # every tensor saved inside the block goes to the recomputation and the only
    # thing reaching our pack hook is the block input that _NoopSaveInputs saves.
    # If a torch upgrade ever changes that, the threshold and the whole "one big
    # well-conditioned tensor per block" premise need revisiting.
    rows = COMPRESSION_MIN_BYTES // 2 // 256
    w1 = (torch.randn(256, 256, dtype=torch.bfloat16) / 16).requires_grad_(True)
    w2 = (torch.randn(256, 256, dtype=torch.bfloat16) / 16).requires_grad_(True)
    hidden = torch.randn(rows, 256, dtype=torch.bfloat16, requires_grad=True)
    seen: list[torch.Tensor] = []
    pack, unpack = _simulated_offload_hooks(False, seen)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        output = _checkpointed_block(hidden, w1, w2)
    output.float().pow(2).sum().backward()

    # Newer torch versions add zero-size bookkeeping saves alongside the block
    # input; only the boundary hidden states may be large enough to compress.
    large = [tensor for tensor in seen if tensor.numel() * tensor.element_size() >= COMPRESSION_MIN_BYTES]
    assert [tuple(tensor.shape) for tensor in large] == [tuple(hidden.shape)]
    assert all(tensor.numel() == 0 for tensor in seen if tensor.numel() * tensor.element_size() < COMPRESSION_MIN_BYTES)


def test_fp8_layout_survives_a_round_trip_through_a_flat_byte_buffer() -> None:
    # Writer and reader must agree on where the payload ends and the scale
    # begins. A disagreement reads a garbage scale and shows up as a gross
    # error here, distinguishing a layout bug from ordinary fp8 noise.
    for numel in (COMPRESSION_MIN_BYTES, COMPRESSION_MIN_BYTES + 2, COMPRESSION_MIN_BYTES + 3):
        tensor = torch.randn(numel, dtype=torch.bfloat16) * 7.5
        handle = _handle(0, consumed=False)
        handle.compressed = True
        handle.shape, handle.dtype, handle.numel = tensor.shape, tensor.dtype, tensor.numel()

        packed = ReusableActivationOffloader._quantize(tensor)
        staged = torch.empty(packed.shape, dtype=packed.dtype)
        staged.copy_(packed)
        restored = ReusableActivationOffloader._dequantize(staged, handle)

        scale_offset, total = _fp8_payload_layout(numel)
        assert packed.numel() == total
        # The recovered scale is the one the writer applied, so the magnitudes
        # match to fp8 resolution rather than being off by orders of magnitude.
        assert restored.float().abs().max().item() == pytest.approx(tensor.float().abs().max().item(), rel=0.05)
        error = (restored.float() - tensor.float()).abs().max()
        assert error < 0.05 * tensor.float().abs().max()
        assert staged[scale_offset : scale_offset + 4].view(torch.float32).item() > 0


def test_fp8_recompute_error_stays_at_fp8_noise_for_a_realistic_block() -> None:
    # Measured against the whole-tensor scale, not elementwise: gradient entries
    # near zero have no meaningful relative tolerance, and it is the size of the
    # perturbation relative to the gradient that matters for training.
    rows = COMPRESSION_MIN_BYTES // 2 // 256

    def run(compress: bool):
        torch.manual_seed(0)
        w1 = (torch.randn(256, 256, dtype=torch.bfloat16) / 16).requires_grad_(True)
        w2 = (torch.randn(256, 256, dtype=torch.bfloat16) / 16).requires_grad_(True)
        hidden = torch.randn(rows, 256, dtype=torch.bfloat16, requires_grad=True)
        pack, unpack = _simulated_offload_hooks(compress, [])
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            output = _checkpointed_block(hidden, w1, w2)
        output.float().pow(2).sum().backward()
        return hidden.grad.float(), w1.grad.float(), w2.grad.float()

    exact_grads, fp8_grads = run(False), run(True)
    # Guard against a vacuous pass: the quantization must really have happened.
    assert any(not torch.equal(exact, approximate) for exact, approximate in zip(exact_grads, fp8_grads))
    for exact, approximate in zip(exact_grads, fp8_grads):
        assert (approximate - exact).abs().max() < 0.05 * exact.abs().max()


@requires_cuda
def test_fp8_offload_halves_the_pinned_pool_and_matches_the_exact_recompute() -> None:
    # Same block as the CPU accuracy test, run through the real pinned buffers
    # and side streams, so this covers the plumbing rather than the numerics.
    device = torch.device("cuda")
    rows = COMPRESSION_MIN_BYTES // 2 // 256  # bf16 block input exactly at the threshold

    def run(offload_dtype: str):
        torch.manual_seed(0)
        w1 = (torch.randn(256, 256, device=device, dtype=torch.bfloat16) / 16).requires_grad_(True)
        w2 = (torch.randn(256, 256, device=device, dtype=torch.bfloat16) / 16).requires_grad_(True)
        hidden = torch.randn(rows, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
        offloader = ReusableActivationOffloader(offload_dtype)
        with offloader.context(0):
            output = _checkpointed_block(hidden, w1, w2)
        output.float().pow(2).sum().backward()
        return offloader.pooled_bytes, hidden.grad.float(), w1.grad.float(), w2.grad.float()

    exact_bytes, *exact_grads = run("none")
    fp8_bytes, *fp8_grads = run("fp8_e4m3")

    # The single offloaded tensor is a large bf16 activation, so the pinned
    # payload drops to one byte per element plus a four-byte scale.
    assert fp8_bytes < exact_bytes * 0.6
    for exact, approximate in zip(exact_grads, fp8_grads):
        assert (approximate - exact).abs().max() < 0.05 * exact.abs().max()


@requires_cuda
def test_fp8_offload_leaves_small_saved_tensors_bit_exact() -> None:
    offloader = ReusableActivationOffloader("fp8_e4m3")
    device = torch.device("cuda")
    weight = torch.randn(8, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
    inputs = torch.randn(4, 8, device=device, dtype=torch.bfloat16, requires_grad=True)

    with offloader.context(0):
        hidden = (inputs @ weight).tanh()
    assert offloader._handles
    assert all(not handle.compressed for handle in offloader._handles.values())
    assert all(slot.storage.dtype is not torch.uint8 for slots in offloader._pool.values() for slot in slots)
    hidden.sum().backward()


@requires_cuda
def test_reusable_activation_round_trips_saved_tensors_through_the_side_streams() -> None:
    # The pack path copies D2H on a dedicated stream; the saved activation must
    # still arrive intact for the recomputed backward.
    offloader = ReusableActivationOffloader()
    device = torch.device("cuda")
    weight = torch.randn(8, 8, device=device, dtype=torch.float32, requires_grad=True)
    inputs = torch.randn(4, 8, device=device, dtype=torch.float32, requires_grad=True)

    reference = (inputs @ weight).tanh().sum()
    reference.backward()
    expected_input_grad = inputs.grad.clone()
    expected_weight_grad = weight.grad.clone()
    inputs.grad = None
    weight.grad = None

    with offloader.context(0):
        hidden = (inputs @ weight).tanh()
    hidden.sum().backward()

    torch.testing.assert_close(inputs.grad, expected_input_grad)
    torch.testing.assert_close(weight.grad, expected_weight_grad)


@requires_cuda
def test_reusable_activation_d2h_and_h2d_use_distinct_side_streams() -> None:
    offloader = ReusableActivationOffloader()
    compute = torch.cuda.current_stream()

    assert offloader._d2h_stream != compute
    assert offloader._stream != compute
    assert offloader._d2h_stream != offloader._stream


def test_cpu_offload_dtype_defaults_to_none_and_parses_fp8() -> None:
    from musubi_tuner.minimax_h3_train_network import create_parser

    assert create_parser().parse_args(["--sdpa"]).gradient_checkpointing_cpu_offload_dtype == "none"
    parsed = create_parser().parse_args(["--sdpa", "--gradient_checkpointing_cpu_offload_dtype", "fp8_e4m3"])
    assert parsed.gradient_checkpointing_cpu_offload_dtype == "fp8_e4m3"


def test_cpu_offload_dtype_requires_the_reusable_cpu_offload_path() -> None:
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    base = ["--sdpa", "--gradient_checkpointing_cpu_offload_dtype", "fp8_e4m3"]
    valid = create_parser().parse_args(
        base + ["--gradient_checkpointing", "--gradient_checkpointing_cpu_offload", "--h3_reusable_activation_offload"]
    )
    MiniMaxH3NetworkTrainer().handle_model_specific_args(valid)

    without_offload = create_parser().parse_args(base)
    with pytest.raises(ValueError, match="requires --gradient_checkpointing"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(without_offload)

    without_reusable = create_parser().parse_args(base + ["--gradient_checkpointing", "--gradient_checkpointing_cpu_offload"])
    with pytest.raises(ValueError, match="requires --h3_reusable_activation_offload"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(without_reusable)


@pytest.mark.parametrize("growth", [0, 4, 8])
def test_activation_growth_flows_from_cli_to_transformer(growth) -> None:
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    args = create_parser().parse_args(
        [
            "--sdpa",
            "--gradient_checkpointing",
            "--gradient_checkpointing_cpu_offload",
            "--h3_reusable_activation_offload",
            "--h3_activation_offload_growth_mib",
            str(growth),
        ]
    )
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)

    class Captured(Exception):
        pass

    class FakeTransformer:
        def set_gradient_checkpointing_blocks(self, _):
            pass

        def set_activation_cpu_offload_pin_memory(self, _):
            pass

        def set_attention_cache_blocks(self, _):
            pass

        def enable_reusable_activation_offload(self, growth_mib=0):
            assert growth_mib == growth
            raise Captured

    with pytest.raises(Captured):
        trainer.on_transformer_loaded(args, None, FakeTransformer())


def test_activation_growth_toml_validation(tmp_path) -> None:
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser, read_config_from_file

    config_path = tmp_path / "activation.toml"
    config_path.write_text("[training]\nh3_activation_offload_growth_mib = 2\n", encoding="utf-8")
    argv = ["--sdpa", "--config_file", str(config_path)]
    parser = create_parser()
    args = read_config_from_file(parser.parse_args(argv), parser, argv)
    with pytest.raises(ValueError, match="must be 0, 4, or 8"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)

    config_path.write_text(
        "[training]\nh3_activation_offload_growth_mib = 8\n"
        "gradient_checkpointing = true\ngradient_checkpointing_cpu_offload = true\n"
        "h3_reusable_activation_offload = true\n",
        encoding="utf-8",
    )
    args = read_config_from_file(parser.parse_args(argv), parser, argv)
    MiniMaxH3NetworkTrainer().handle_model_specific_args(args)
    assert args.h3_activation_offload_growth_mib == 8

    args = parser.parse_args(["--sdpa", "--h3_activation_offload_growth_mib", "4"])
    with pytest.raises(ValueError, match="requires --h3_reusable_activation_offload"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


def test_concurrent_pack_reserves_distinct_pinned_slots_and_releases_on_error(cpu_offloader, monkeypatch) -> None:
    import threading

    barrier = threading.Barrier(2, timeout=5.0)
    original_event = torch.cuda.Event

    def slow_event(*args, **kwargs):
        # Force both pack() threads to overlap between slot selection and handle publish.
        barrier.wait()
        return original_event(*args, **kwargs)

    # Warm one free slot first so both threads contend for the same initially unowned slot.
    first = torch.tensor(2.0, requires_grad=True)
    _checkpoint_square(cpu_offloader, first).backward()
    assert len(cpu_offloader._pool[(0, 0, torch.float32, False)]) == 1

    monkeypatch.setattr(torch.cuda, "Event", slow_event)
    outputs: list[torch.Tensor] = []
    inputs = [torch.tensor(2.0, requires_grad=True), torch.tensor(3.0, requires_grad=True)]
    errors: list[BaseException] = []

    def run(idx: int) -> None:
        try:
            outputs.append((idx, _checkpoint_square(cpu_offloader, inputs[idx])))
        except BaseException as exc:  # pragma: no cover - diagnostic
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(cpu_offloader._pool[(0, 0, torch.float32, False)]) == 2
    monkeypatch.setattr(torch.cuda, "Event", original_event)
    sum(out for _, out in outputs).backward()
    assert [inp.grad.item() for inp in inputs] == [4.0, 6.0]

    # A failure during packing must release the slot reservation for reuse.
    def boom(*args, **kwargs):
        raise RuntimeError("injected pack failure")

    monkeypatch.setattr(torch.cuda, "Event", boom)
    with pytest.raises(RuntimeError, match="injected pack failure"):
        _checkpoint_square(cpu_offloader, torch.tensor(5.0, requires_grad=True))
    slots = cpu_offloader._pool[(0, 0, torch.float32, False)]
    assert all(not slot.reserved for slot in slots)
    monkeypatch.setattr(torch.cuda, "Event", original_event)
    check = torch.tensor(7.0, requires_grad=True)
    _checkpoint_square(cpu_offloader, check).backward()
    assert check.grad.item() == 14.0
    assert len(cpu_offloader._pool[(0, 0, torch.float32, False)]) == 2
