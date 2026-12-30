"""CPU coverage for frozen NVFP4 LoRA block weights."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from musubi_tuner.minimax_h3.comfy_quant import quantize_linear_nvfp4_weight_only
from musubi_tuner.minimax_h3.frozen_nvfp4 import FrozenNvfp4Quantizer, decode_weight, pack_weight, prepare_linear, validate_options
from musubi_tuner.modules.custom_offloading_utils import LoRAStreamOffloader
from musubi_tuner.utils.lora_utils import load_safetensors_with_lora_and_fp8


@pytest.mark.parametrize("rows,width", [(7, 32), (13, 48), (128, 256)])
@pytest.mark.parametrize("streamed", [False, True])
def test_frozen_payload_lifetime(monkeypatch, rows, width, streamed):
    torch.manual_seed(7)
    weight = torch.randn(rows, width, dtype=torch.bfloat16)
    source = nn.Linear(width, rows, bias=False, device="meta")
    oracle = quantize_linear_nvfp4_weight_only(source, weight, output_dtype=torch.bfloat16, quantize_device=torch.device("cpu"))
    packed = pack_weight(weight)
    decoded = decode_weight(packed, rows, width, torch.bfloat16)
    assert torch.equal(decoded, oracle.dequantize_weight(torch.bfloat16))
    layer = prepare_linear(source, packed.clone())
    assert type(layer) is nn.Linear and layer.weight.dtype == torch.uint8 and not layer.weight.requires_grad
    assert layer in LoRAStreamOffloader._swap_modules(None, layer)
    if streamed:
        # Exercise the actual module marker, flat views, rebind and slot overwrite.
        other = prepare_linear(nn.Linear(width, rows, bias=False), torch.full_like(packed, 255))
        copier = SimpleNamespace(reset=lambda: None, submit=lambda key, dst, src, event: dst.copy_(src))
        monkeypatch.setattr("musubi_tuner.modules.custom_offloading_utils._StagedCopier", lambda *args, **kwargs: copier)
        ring = LoRAStreamOffloader("test", [layer, other], 2, 2, False, torch.device("cuda"), ring_size=1, use_pinned_memory=False)
        ring.device = torch.device("cpu")
        ring.prepare_block_devices_before_forward([layer, other])
    inputs = torch.randn(4, width, dtype=torch.bfloat16, requires_grad=True)
    actual = layer(inputs)
    (saved,) = actual.grad_fn.saved_tensors
    assert (saved.data_ptr() != layer.weight.data_ptr()) == streamed
    assert torch.equal(actual, F.linear(inputs, decoded))
    grad = torch.randn_like(actual)
    if streamed:
        slot = layer.weight
        ring._load(1, 0)
        assert layer.weight is not slot and other.weight is slot
        assert torch.all(slot == 255)
    assert torch.equal(torch.autograd.grad(actual, inputs, grad)[0], grad @ decoded)


def test_rebinding_and_lora_gradients(monkeypatch):
    try:
        from musubi_tuner.networks.lora import LoRAModule
    except ImportError:
        # The local CPU environment may have an incompatible Transformers/HF Hub;
        # this test needs only the unused annotation CLIPTextModel.
        import sys
        import types

        stub = types.ModuleType("transformers")
        stub.CLIPTextModel = type("CLIPTextModel", (), {})
        monkeypatch.setitem(sys.modules, "transformers", stub)
        from musubi_tuner.networks.lora import LoRAModule
    torch.manual_seed(10)
    layer = nn.Linear(32, 7, bias=False)
    first = pack_weight(torch.randn(7, 32, dtype=torch.bfloat16))
    second = pack_weight(torch.randn(7, 32, dtype=torch.bfloat16))
    prepare_linear(layer, first)
    lora = LoRAModule("test", layer, lora_dim=4).to(torch.bfloat16)
    with torch.no_grad():
        lora.lora_up.weight.normal_()
    lora.apply_to()
    x = torch.randn(2, 32, dtype=torch.bfloat16, requires_grad=True)
    before = layer(x)
    layer.weight = nn.Parameter(second, requires_grad=False)
    after = layer(x)
    assert not torch.equal(before, after)
    before.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert lora.lora_down.weight.grad is not None and torch.isfinite(lora.lora_down.weight.grad).all()
    assert lora.lora_up.weight.grad is not None and torch.isfinite(lora.lora_up.weight.grad).all()
    assert layer.weight.grad is None


def test_fresh_lora_adapter_and_optimizer_resume_on_packed_base(tmp_path, monkeypatch):
    try:
        from musubi_tuner.networks.lora import LoRAModule
    except ImportError:
        import sys
        import types

        stub = types.ModuleType("transformers")
        stub.CLIPTextModel = type("CLIPTextModel", (), {})
        monkeypatch.setitem(sys.modules, "transformers", stub)
        from musubi_tuner.networks.lora import LoRAModule

    torch.manual_seed(2026)
    payload = pack_weight(torch.randn(7, 32))

    def make_adapter():
        base = prepare_linear(nn.Linear(32, 7, bias=False), payload.clone())
        adapter = LoRAModule("test", base, lora_dim=4)
        adapter.apply_to()
        return base, adapter, torch.optim.AdamW(adapter.parameters(), lr=1e-2)

    def step(base, adapter, optimizer, inputs):
        optimizer.zero_grad()
        x = inputs.clone().requires_grad_()
        loss = base(x).square().mean()
        loss.backward()
        grads = [parameter.grad.detach().clone() for parameter in adapter.parameters()]
        input_grad = x.grad.detach().clone()
        optimizer.step()
        return loss.detach(), input_grad, grads

    original_base, original, original_optimizer = make_adapter()
    inputs = torch.randn(3, 32)
    step(original_base, original, original_optimizer, inputs)
    save_file(original.state_dict(), str(tmp_path / "adapter.safetensors"))
    torch.save(original_optimizer.state_dict(), tmp_path / "optimizer.pt")

    restored_base, restored, restored_optimizer = make_adapter()
    restored.load_state_dict(load_file(str(tmp_path / "adapter.safetensors")), strict=True)
    restored_optimizer.load_state_dict(torch.load(tmp_path / "optimizer.pt", map_location="cpu", weights_only=True))
    assert torch.equal(original_base(inputs), restored_base(inputs))
    original_step = step(original_base, original, original_optimizer, inputs)
    restored_step = step(restored_base, restored, restored_optimizer, inputs)
    torch.testing.assert_close(original_step[0], restored_step[0], rtol=0, atol=0)
    torch.testing.assert_close(original_step[1], restored_step[1], rtol=0, atol=0)
    for actual, expected in zip(original_step[2], restored_step[2]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(original.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert original_base.weight.grad is None and restored_base.weight.grad is None


class MiniBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv_proj = nn.Linear(32, 48, bias=False)
        self.attn.out_proj = nn.Linear(32, 32, bias=False)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(32, 48, bias=False)
        self.mlp.fc2 = nn.Linear(48, 32, bias=False)
        self.adaln_proj = nn.Linear(32, 48, bias=False)


class MiniModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([MiniBlock()])


def test_base_lora_is_merged_before_packing(tmp_path):
    torch.manual_seed(8)
    source = MiniModel()
    model_path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), str(model_path))
    down, up = torch.randn(4, 32), torch.randn(48, 4)
    prefix = "lora_unet_blocks_0_attn_qkv_proj"
    lora = {f"{prefix}.lora_down.weight": down, f"{prefix}.lora_up.weight": up, f"{prefix}.alpha": torch.tensor(4.0)}
    state = load_safetensors_with_lora_and_fp8(
        str(model_path),
        [lora],
        [0.5],
        fp8_optimization=False,
        calc_device=torch.device("cpu"),
        quantizer=FrozenNvfp4Quantizer(MiniModel()),
    )
    expected = source.blocks[0].attn.qkv_proj.weight.detach() + 0.5 * (up @ down)
    assert torch.equal(state["blocks.0.attn.qkv_proj.weight"], pack_weight(expected))


def test_strict_streamed_load_and_scope(tmp_path):
    source = MiniModel().to(torch.bfloat16)
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), str(path))
    model = MiniModel().to(torch.bfloat16)
    quantizer = FrozenNvfp4Quantizer(model)
    state = quantizer.load_and_quantize([str(path)], torch.device("cpu"))
    assert len(quantizer.packed_keys) == 4
    assert state["blocks.0.adaln_proj.weight"].dtype == torch.bfloat16
    quantizer.prepare(state)
    model.requires_grad_(False)
    model.load_state_dict(state, strict=True, assign=True)
    assert model.blocks[0].attn.qkv_proj.weight.dtype == torch.uint8
    assert model.blocks[0].adaln_proj.weight.dtype == torch.bfloat16
    assert model.blocks[0].attn.qkv_proj(torch.randn(3, 32, dtype=torch.bfloat16)).shape == (3, 48)


def test_streamed_load_rejects_missing_and_invalid_shape(tmp_path):
    model = MiniModel().to(torch.bfloat16)
    state = model.state_dict()
    state.pop("blocks.0.attn.qkv_proj.weight")
    path = tmp_path / "missing.safetensors"
    save_file(state, str(path))
    with pytest.raises(ValueError, match="missing selected"):
        FrozenNvfp4Quantizer(model).load_and_quantize([str(path)], torch.device("cpu"))
    state["blocks.0.attn.qkv_proj.weight"] = torch.randn(48, 16, dtype=torch.bfloat16)
    path = tmp_path / "bad.safetensors"
    save_file(state, str(path))
    with pytest.raises(ValueError, match="invalid dense source"):
        FrozenNvfp4Quantizer(model).load_and_quantize([str(path)], torch.device("cpu"))


@pytest.mark.parametrize(
    "change",
    [
        {"blocks_to_swap": -1},
        {"h2d_only": False},
        {"granularity": "layer"},
        {"fp8_base": True},
        {"int8_base": True},
        {"convrot_int8": True},
    ],
)
def test_unsupported_streaming_and_precision_options(change):
    options = dict(blocks_to_swap=2, h2d_only=True, granularity="block", fp8_base=False, int8_base=False, convrot_int8=False)
    validate_options(**options)
    # Resident mode (blocks_to_swap=0) is valid regardless of h2d_only/granularity.
    validate_options(blocks_to_swap=0, h2d_only=False, granularity="block", fp8_base=False, int8_base=False, convrot_int8=False)
    options.update(change)
    with pytest.raises(ValueError):
        validate_options(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_frozen_nvfp4_cuda_decoder_bits():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Triton tl.float8e4nv decode requires SM89+")
    from musubi_tuner.minimax_h3.frozen_nvfp4 import _decode_weight_reference
    from musubi_tuner.minimax_h3.frozen_nvfp4_triton import can_decode

    finite_scales = torch.tensor([*range(127), *range(128, 255)], device="cuda", dtype=torch.uint8)
    codes = torch.tensor([1, 35, 69, 103, 137, 171, 205, 239], device="cuda", dtype=torch.uint8)
    global_scale = torch.tensor([0.137], device="cuda").view(torch.uint8)
    payload = torch.cat((global_scale, codes.repeat(finite_scales.numel()), finite_scales))
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        assert can_decode(payload, finite_scales.numel(), 16, dtype)
        actual = decode_weight(payload, finite_scales.numel(), 16, dtype)
        wanted = _decode_weight_reference(payload, finite_scales.numel(), 16, dtype)
        assert torch.equal(actual.view(torch.uint8), wanted.view(torch.uint8))


def test_frozen_nvfp4_decoder_handles_offset_and_strided_payload():
    weight = torch.randn(7, 32, dtype=torch.bfloat16)
    payload = pack_weight(weight)
    expected = decode_weight(payload, 7, 32, torch.bfloat16)
    offset = torch.empty(payload.numel() + 1, dtype=torch.uint8)[1:]
    strided = torch.empty(payload.numel() * 2, dtype=torch.uint8)[::2]
    for view in (offset, strided):
        view.copy_(payload)
        assert torch.equal(decode_weight(view, 7, 32, torch.bfloat16), expected)


def test_frozen_linear_fullgraph_compile_fwd_and_bwd():
    torch.manual_seed(17)
    ref_linear = nn.Linear(32, 8, bias=True, dtype=torch.bfloat16)
    compiled_linear = nn.Linear(32, 8, bias=True, dtype=torch.bfloat16)
    compiled_linear.load_state_dict(ref_linear.state_dict())

    payload = pack_weight(ref_linear.weight.detach())
    prepare_linear(ref_linear, payload.clone())
    prepare_linear(compiled_linear, payload.clone())

    x_ref = torch.randn(2, 32, dtype=torch.bfloat16, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref_linear(x_ref)
    y_ref.sum().backward()

    compiled = torch.compile(compiled_linear, fullgraph=True, backend="aot_eager")
    y_cmp = compiled(x_cmp)
    y_cmp.sum().backward()

    assert torch.equal(y_cmp, y_ref)
    assert torch.equal(x_cmp.grad, x_ref.grad)
    assert torch.equal(compiled_linear.bias.grad, ref_linear.bias.grad)


def test_frozen_nvfp4_compile_routes_to_custom_op_not_python_reference(monkeypatch):
    from musubi_tuner.minimax_h3 import frozen_nvfp4_triton, perf_telemetry

    weight = torch.randn(4, 32, dtype=torch.bfloat16)
    payload = pack_weight(weight)
    expected = decode_weight(payload, 4, 32, torch.bfloat16)

    # Simulate a trace-eligible CUDA payload so Dynamo routes through custom_op
    # instead of silently falling back to the Python reference decoder.
    monkeypatch.setattr(frozen_nvfp4_triton, "_can_decode_static", lambda p, r, w, d: True)
    seen_graph_ops: list[str] = []

    def _capture_backend(gm, example_inputs):
        seen_graph_ops.extend(str(node.target) for node in gm.graph.nodes if node.op == "call_function")
        return gm.forward

    def _forbid_reference(*_args):
        raise AssertionError("compiled path must route to h3_frozen_nvfp4::decode custom_op, not reference")

    def _fn(p):
        assert frozen_nvfp4_triton.can_decode(p, 4, 32, torch.bfloat16) is False
        return frozen_nvfp4_triton.decode_or_reference(p, 4, 32, torch.bfloat16, _forbid_reference)

    # At runtime on CPU (inside custom_op), _can_decode_static is restored/False for real
    # launch or falls back cleanly via _decode_weight_reference; test both the graph route
    # and the custom_op fallback safety by mocking _launch_decode_triton for the aligned path.
    launched = {"count": 0}

    def _fake_launch(p, r, w, d):
        launched["count"] += 1
        return expected

    monkeypatch.setattr(frozen_nvfp4_triton, "_launch_decode_triton", _fake_launch)
    perf_telemetry.reset_fallback_counts()

    compiled = torch.compile(_fn, fullgraph=True, backend=_capture_backend)
    out = compiled(payload)
    assert torch.equal(out, expected)
    assert any("h3_frozen_nvfp4.decode" in op for op in seen_graph_ops), seen_graph_ops
    assert launched["count"] == (1 if payload.data_ptr() % 16 == 0 else 0)

    # Unaligned runtime view inside custom_op must safely fall back to reference + record telemetry.
    offset = torch.empty(payload.numel() + 1, dtype=torch.uint8)[1:]
    offset.copy_(payload)
    if offset.data_ptr() % 16 != 0:
        perf_telemetry.reset_fallback_counts()
        out_unaligned = compiled(offset)
        assert torch.equal(out_unaligned, expected)
        counts = perf_telemetry.get_fallback_counts()
        assert any(op == "frozen_nvfp4_decode" for op, _reason in counts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_frozen_linear_cuda_fullgraph_compile_uses_triton():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Triton tl.float8e4nv decode requires SM89+")
    from musubi_tuner.minimax_h3 import perf_telemetry

    torch.manual_seed(19)
    lin = nn.Linear(32, 8, bias=True, device="cuda", dtype=torch.bfloat16)
    ref = nn.Linear(32, 8, bias=True, device="cuda", dtype=torch.bfloat16)
    ref.load_state_dict(lin.state_dict())
    payload = pack_weight(lin.weight.detach())
    prepare_linear(lin, payload.clone())
    prepare_linear(ref, payload.clone())

    x_ref = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    y_ref.sum().backward()

    perf_telemetry.reset_fallback_counts()
    compiled = torch.compile(lin, fullgraph=True, backend="aot_eager")
    y_cmp = compiled(x_cmp)
    y_cmp.sum().backward()

    assert torch.equal(y_cmp, y_ref)
    assert torch.equal(x_cmp.grad, x_ref.grad)
    assert perf_telemetry.get_fallback_counts() == {}


def test_resident_zero_swap_mode_skips_payload_clone(monkeypatch):
    """In resident mode (blocks_to_swap=0, streamed=False), _FrozenLinear reuses payload without cloning."""
    validate_options(blocks_to_swap=0, h2d_only=False, granularity="block", fp8_base=False, int8_base=False, convrot_int8=False)
    torch.manual_seed(41)
    lin = nn.Linear(32, 24, bias=True, dtype=torch.bfloat16)
    payload = pack_weight(lin.weight.detach())
    decoded_ref = decode_weight(payload, 24, 32, torch.bfloat16)
    bias_ref = lin.bias.detach().clone()
    prepare_linear(lin, payload)
    assert not getattr(lin, "_musubi_h2d_streamed_weight", False)

    clone_calls = 0
    orig_clone = torch.Tensor.clone

    def _counting_clone(self, *args, **kwargs):
        nonlocal clone_calls
        if self.data_ptr() == payload.data_ptr():
            clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", _counting_clone)
    x = torch.randn(3, 32, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    y = lin(x)
    y.float().square().mean().backward()

    y_ref = F.linear(x_ref, decoded_ref, bias_ref)
    y_ref.float().square().mean().backward()

    assert clone_calls == 0
    torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)


def test_frozen_nvfp4_triton_sm86_fallback(monkeypatch):
    from musubi_tuner.minimax_h3 import frozen_nvfp4_triton, perf_telemetry
    from musubi_tuner.minimax_h3.frozen_nvfp4 import _decode_weight_reference

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 6))
    assert not frozen_nvfp4_triton._supports_fp8_triton(torch.device("cuda:0"))
    assert not frozen_nvfp4_triton._supports_fp8_triton(torch.device("cpu"))

    if torch.cuda.is_available():
        pytest.importorskip("triton")
        torch.manual_seed(55)
        weight = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
        payload = pack_weight(weight)
        perf_telemetry.reset_fallback_counts()
        assert not frozen_nvfp4_triton.can_decode(payload, 16, 32, torch.bfloat16)
        decoded = decode_weight(payload, 16, 32, torch.bfloat16)
        wanted = _decode_weight_reference(payload, 16, 32, torch.bfloat16)
        assert torch.equal(decoded, wanted)
        counts = perf_telemetry.get_fallback_counts()
        assert counts.get(("frozen_nvfp4_decode", "unsupported_arch"), 0) >= 1


def test_pack_weight_modes_and_quantizer_validation(tmp_path):
    torch.manual_seed(123)
    weight = torch.randn(64, 128, dtype=torch.bfloat16)
    p_rtn = pack_weight(weight, pack_mode="rtn")
    p_46 = pack_weight(weight, pack_mode="four_over_six")
    p_pm1 = pack_weight(weight, pack_mode="fp8_pm1")

    err_rtn = (weight.float() - decode_weight(p_rtn, 64, 128, torch.float32)).norm().item()
    err_46 = (weight.float() - decode_weight(p_46, 64, 128, torch.float32)).norm().item()
    err_pm1 = (weight.float() - decode_weight(p_pm1, 64, 128, torch.float32)).norm().item()
    assert err_pm1 < err_46 < err_rtn

    with pytest.raises(ValueError, match="h3_frozen_nvfp4_pack_mode"):
        validate_options(
            blocks_to_swap=0,
            h2d_only=False,
            granularity="block",
            fp8_base=False,
            int8_base=False,
            convrot_int8=False,
            pack_mode="fp8_pm1",
            calibrated_file="packed.safetensors",
        )
    with pytest.raises(ValueError, match="h3_frozen_nvfp4_pack_mode"):
        FrozenNvfp4Quantizer(MiniModel(), calibrated_file="packed.safetensors", pack_mode="fp8_pm1")

    source = MiniModel().to(torch.bfloat16)
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), str(path))
    model = MiniModel().to(torch.bfloat16)
    quantizer = FrozenNvfp4Quantizer(model, pack_mode="fp8_pm1")
    state = quantizer.load_and_quantize([str(path)], torch.device("cpu"))
    assert torch.equal(
        state["blocks.0.attn.qkv_proj.weight"],
        pack_weight(source.blocks[0].attn.qkv_proj.weight.detach(), pack_mode="fp8_pm1"),
    )
