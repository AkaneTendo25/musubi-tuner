from contextlib import nullcontext
import io
from types import SimpleNamespace
import sys
from unittest.mock import mock_open, patch

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3 import mxfp8_attention as mx


def test_native_mx_pads_and_crops_noncontiguous_weight(monkeypatch):
    seen = []

    def pack(tensor, *, stochastic=False, seed=0):
        assert not stochastic and seed == 0
        seen.append(tensor)
        padded = tensor.new_zeros(128, 128)
        padded[: tensor.shape[0], : tensor.shape[1]] = tensor
        return padded

    def mm(a, b):
        return a.mm(b.t())

    fake = SimpleNamespace(_pack=pack, _mm=mm)
    monkeypatch.setitem(sys.modules, "musubi_tuner.minimax_h3.mxfp8_attention_quant", fake)
    a = torch.randn(3, 7, dtype=torch.bfloat16)
    weight = torch.randn(7, 5, dtype=torch.bfloat16).t()
    actual = mx._native_mx(a, weight)
    assert torch.equal(actual, a.mm(weight.t()))
    assert seen[0] is a and seen[1] is weight


@pytest.mark.parametrize("mx_dx", [False, True])
def test_padded_crop_and_noncontiguous_input_match_fake_metadata(monkeypatch, mx_dx):
    def padded_native(a, weight, *, cache_weight=True):
        value = a.mm(weight.t())
        return F.pad(value, (0, (-weight.shape[0]) % 128))[:, : weight.shape[0]]

    monkeypatch.setattr(mx, "_native_mx", padded_native)
    x = torch.randn(2, 3, 7, dtype=torch.bfloat16).transpose(0, 1).detach().requires_grad_()
    weight = torch.randn(7, 5, dtype=torch.bfloat16).t().detach().requires_grad_()
    assert not x.is_contiguous() and not weight.is_contiguous()
    assert padded_native(x.reshape(-1, 7), weight).stride() == (128, 1)
    result = mx.project(x, weight, mx_dx)
    assert result.shape == (3, 2, 5) and result.is_contiguous()
    grad = torch.randn_like(result)
    dx, dw = mx._backward(grad, x.detach(), weight.detach(), mx_dx)
    assert dx.is_contiguous() and dw.is_contiguous()
    assert torch.equal(dx, grad.reshape(-1, 5).mm(weight.detach()).reshape_as(x))
    assert torch.equal(dw, grad.reshape(-1, 5).t().mm(x.detach().reshape(-1, 7)))
    assert all(value == "SUCCESS" for value in torch.library.opcheck(mx.project, (x, weight, mx_dx)).values())
    assert all(
        value == "SUCCESS" for value in torch.library.opcheck(mx._backward, (grad, x.detach(), weight.detach(), mx_dx)).values()
    )


@pytest.mark.parametrize("mx_dx", [False, True])
def test_autocast_forward_and_gradients(monkeypatch, mx_dx):
    calls = []

    def fake_native(a, weight, *, cache_weight=True):
        assert cache_weight == (len(calls) == 0)
        calls.append((a.detach().clone(), weight.detach().clone()))
        return a.mm(weight.t()) + 0.125

    monkeypatch.setattr(mx, "_native_mx", fake_native)
    x = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3).div(10).requires_grad_()
    weight = torch.arange(15, dtype=torch.bfloat16).reshape(5, 3).div(10).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = mx.project(x, weight, mx_dx)
    dy = torch.arange(y.numel(), dtype=torch.bfloat16).reshape_as(y).div(20)
    y.backward(dy)

    xb = x.detach().to(torch.bfloat16)
    g = dy.reshape(-1, 5)
    assert torch.equal(y, (xb.reshape(-1, 3).mm(weight.detach().t()) + 0.125).reshape_as(y))
    expected_dx = g.mm(weight.detach())
    if mx_dx:
        expected_dx += 0.125
    assert x.grad.dtype == torch.float32
    assert torch.equal(x.grad, expected_dx.reshape_as(x).float())
    assert torch.equal(weight.grad, g.t().mm(xb.reshape(-1, 3)))
    assert len(calls) == (2 if mx_dx else 1)
    if mx_dx:
        assert torch.equal(calls[1][1], weight.detach().t())


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = torch.nn.Linear(3, 4, bias=False, dtype=torch.bfloat16)
        self.out_proj = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.out_proj(self.qkv_proj(x))


def model(blocks=1):
    transformer = torch.nn.Module()
    transformer.blocks = torch.nn.ModuleList()
    for _ in range(blocks):
        block = torch.nn.Module()
        block.attn = Attention()
        transformer.blocks.append(block)
    transformer.checkpoint_keep = "none"
    return transformer


@pytest.mark.parametrize("mode", ["forward", "forward_dx", mx.TMA_QKV_DW_MODE, mx.MXFP8_DW_MODE])
def test_training_replay_eval_and_no_grad(monkeypatch, mode):
    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    calls = []
    dw_calls = []
    tma_requests = []
    project = mx.project

    def observe_project(x, weight, mx_dx, tma_dw, mx_dw=False):
        if tma_dw:
            tma_requests.append(tuple(weight.shape))
        return project(x, weight, mx_dx, tma_dw, mx_dw)

    monkeypatch.setattr(mx, "project", observe_project)

    def fake_native(a, weight, *, cache_weight=True):
        calls.append(tuple(weight.shape))
        return a.mm(weight.t()) + 0.125

    def fake_native_dw(grad, activation, *, seed_g, seed_x):
        assert seed_g != seed_x and 0 <= seed_g < (1 << 31) and 0 <= seed_x < (1 << 31)
        dw_calls.append((grad.shape[1], activation.shape[1], seed_g, seed_x))
        return grad.t().mm(activation) + 0.0625

    monkeypatch.setattr(mx, "_native_mx", fake_native)
    monkeypatch.setattr(mx, "_native_mx_dw", fake_native_dw)
    transformer = model()
    block = transformer.blocks[0]
    weights = tuple(id(p) for p in transformer.parameters())
    keys = tuple(transformer.state_dict())
    mx.install(transformer, mode)
    assert tuple(id(p) for p in transformer.parameters()) == weights
    assert tuple(transformer.state_dict()) == keys

    x = torch.randn(1, 7, 3, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        teacher = block.attn(x)
    assert not calls
    transformer.eval()
    assert torch.equal(block.attn(x), teacher)
    assert not calls
    transformer.train()

    for generation in range(2):
        if generation:
            with torch.no_grad():
                for p in transformer.parameters():
                    p.add_(0.03125)
        calls.clear()
        x.grad = None
        for p in transformer.parameters():
            p.grad = None
        result = checkpoint(block.attn, x, use_reentrant=False)
        result.sum().backward()
        assert x.grad is not None
        assert all(p.grad is not None for p in transformer.parameters())
        assert len(calls) >= (4 if mode == "forward" else 6)
        assert (4, 3) in calls and (3, 4) in calls

    if mode == mx.TMA_QKV_DW_MODE:
        assert tma_requests and set(tma_requests) == {(4, 3)}
    else:
        assert not tma_requests
    if mode == mx.MXFP8_DW_MODE:
        assert len(dw_calls) == 4  # 2 generations x (qkv_proj + out_proj)
        assert {(r, c) for r, c, _, _ in dw_calls} == {(4, 3), (3, 4)}
        assert len({(sg, sx) for _, _, sg, sx in dw_calls}) == 4
    else:
        assert not dw_calls

    transformer.eval()
    calls.clear()
    block.attn(x)
    assert not calls


def test_compiled_forward_reuses_graph_after_warmup(monkeypatch):
    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    monkeypatch.setattr(mx, "_native_mx", lambda a, weight, **_: a.mm(weight.t()))
    transformer = model()
    mx.install(transformer, "forward_dx")
    graphs = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(transformer.blocks[0].attn, backend=backend, fullgraph=True)
    for _ in range(2):
        x = torch.randn(1, 7, 3, dtype=torch.bfloat16, requires_grad=True)
        compiled(x).sum().backward()
    assert len(graphs) == 1


@pytest.mark.parametrize("mode", ["forward", "forward_dx", mx.TMA_QKV_DW_MODE, mx.MXFP8_DW_MODE])
def test_four_block_save_resume_lifecycle(monkeypatch, mode):
    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    calls = []

    def fake_native(a, weight, *, cache_weight=True):
        calls.append(True)
        return a.mm(weight.t()) + 0.125

    def fake_native_dw(grad, activation, *, seed_g, seed_x):
        calls.append(True)
        return grad.t().mm(activation) + ((seed_g ^ seed_x) & 15) * 0.001

    monkeypatch.setattr(mx, "_native_mx", fake_native)
    monkeypatch.setattr(mx, "_native_mx_dw", fake_native_dw)
    mx.seed_mxfp8_dw_rng(42)

    def make():
        transformer = model(blocks=4)
        mx.install(transformer, mode)
        return transformer, torch.optim.SGD(transformer.parameters(), lr=0.01, momentum=0.1)

    def forward(transformer, x, replay=False):
        for block in transformer.blocks:
            x = checkpoint(block.attn, x, use_reentrant=False) if replay else block.attn(x)
        return x

    def step(transformer, optimizer, x):
        transformer.train()
        optimizer.zero_grad()
        forward(transformer, x.detach().requires_grad_(), replay=True).sum().backward()
        optimizer.step()

    first, first_opt = make()
    x = torch.randn(1, 7, 3, dtype=torch.bfloat16)
    step(first, first_opt, x)
    first.eval()
    calls.clear()
    with torch.no_grad():
        validation = forward(first, x)
    assert not calls
    stream = io.BytesIO()
    torch.save(
        {"model": first.state_dict(), "optimizer": first_opt.state_dict(), "dw_rng": mx.mxfp8_dw_rng_state_dict()},
        stream,
    )
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)
    resumed, resumed_opt = make()
    resumed.load_state_dict(saved["model"])
    resumed_opt.load_state_dict(saved["optimizer"])
    resumed.train()
    calls.clear()
    with torch.no_grad():
        sample = forward(resumed, x)
    assert not calls and torch.equal(sample, validation)
    step(first, first_opt, x)
    mx.load_mxfp8_dw_rng_state_dict(saved["dw_rng"])
    step(resumed, resumed_opt, x)
    for a, b in zip(first.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b)


def test_install_rejects_conflicts_before_mutating(monkeypatch):
    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    transformer = model()
    attention = transformer.blocks[0].attn
    original = attention.qkv_proj.forward
    attention.out_proj.forward = lambda x: x
    with pytest.raises(ValueError, match="unwrapped"):
        mx.install(transformer, "forward")
    assert attention.qkv_proj.forward == original

    transformer = model()
    transformer.checkpoint_keep = "qkv"
    with pytest.raises(ValueError, match="checkpoint"):
        mx.install(transformer, "forward")

    transformer = model()
    attention = transformer.blocks[0].attn
    transformer.extra = attention.qkv_proj
    original = attention.qkv_proj.forward
    with pytest.raises(ValueError, match="unaliased"):
        mx.install(transformer, "forward")
    assert attention.qkv_proj.forward == original


def test_cpu_preflight_rejects_before_importing_triton():
    with pytest.raises(RuntimeError, match="SM120"):
        mx.preflight(torch.device("cpu"))


def test_tma_preflight_builds_qkv_descriptors_only_for_tma_mode(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (12, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setitem(
        sys.modules,
        "musubi_tuner.minimax_h3.mxfp8_attention_quant",
        SimpleNamespace(validate_scaled_mm_api=lambda: None),
    )

    class ProbeTensor:
        def __init__(self, shape):
            self.shape = torch.Size(shape)
            self.dtype = torch.bfloat16

        def stride(self):
            return (self.shape[1], 1)

        def data_ptr(self):
            return 16

    probes = []

    def fake_empty(shape, **_kwargs):
        probes.append(tuple(shape))
        return ProbeTensor(shape)

    monkeypatch.setattr(torch, "empty", fake_empty)
    descriptors = []

    def observe_descriptor(tensor, block_shape):
        descriptors.append((tuple(tensor.shape), tuple(block_shape)))

    monkeypatch.setitem(
        sys.modules,
        "musubi_tuner.minimax_h3.tma_qkv_dw",
        SimpleNamespace(
            BLOCK_K=32,
            BLOCK_M=64,
            BLOCK_N=256,
            TensorDescriptor=SimpleNamespace(from_tensor=observe_descriptor),
        ),
    )
    device = torch.device("cuda")
    mx.preflight(device, mx.TMA_QKV_DW_MODE)
    assert probes == [(128, 21504), (128, 5376)]
    assert descriptors == [((128, 21504), (32, 64)), ((128, 5376), (32, 256))]

    probes.clear()
    descriptors.clear()
    mx.preflight(device, "forward_dx")
    assert not probes and not descriptors

    cause = ValueError("invalid test descriptor")

    def reject_descriptor(*_args):
        raise cause

    sys.modules["musubi_tuner.minimax_h3.tma_qkv_dw"].TensorDescriptor.from_tensor = reject_descriptor
    with pytest.raises(RuntimeError, match="TensorDescriptor.from_tensor") as error:
        mx.preflight(device, mx.TMA_QKV_DW_MODE)
    assert error.value.__cause__ is cause


def test_tma_qkv_backward_dispatches_on_sm120(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120 CUDA")
    from musubi_tuner.minimax_h3 import tma_qkv_dw

    calls = []
    weight_grad = tma_qkv_dw.weight_grad

    def observe(dy, x):
        calls.append((dy.shape, x.shape))
        return weight_grad(dy, x)

    monkeypatch.setattr(tma_qkv_dw, "weight_grad", observe)
    output, hidden = mx.PROJECTIONS["qkv_proj"]
    x = torch.ones((1808, hidden), device="cuda", dtype=torch.bfloat16)
    dy = torch.ones((1808, output), device=x.device, dtype=x.dtype)
    weight = torch.zeros((output, hidden), device=x.device, dtype=x.dtype)
    _, dw = mx._backward(dy, x, weight, False, True)
    assert calls == [(dy.shape, x.shape)]
    torch.testing.assert_close(dw, dy.T @ x, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["off", "forward_dx", mx.TMA_QKV_DW_MODE, mx.MXFP8_DW_MODE])
def test_full_finetune_passes_attention_mode_to_preflight(monkeypatch, mode):
    from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer

    accelerator = SimpleNamespace(device=torch.device("cuda"), num_processes=1)
    monkeypatch.setattr(MiniMaxH3NetworkTrainer, "_prepare_accelerator_and_dtypes", lambda _self, _args: (accelerator,))
    calls = []
    monkeypatch.setattr(mx, "preflight", lambda device, selected_mode: calls.append((device, selected_mode)))
    result = MiniMaxH3Trainer()._prepare_accelerator_and_dtypes(SimpleNamespace(h3_attention_mxfp8=mode, h3_quartet2_ffn=False))
    assert result == (accelerator,)
    assert calls == ([] if mode == "off" else [(accelerator.device, mode)])


def test_bf16_default_needs_no_install(monkeypatch):
    monkeypatch.setattr(mx, "_native_mx", lambda *_: pytest.fail("unexpected MXFP8 dispatch"))
    transformer = model()
    x = torch.randn(1, 2, 3, dtype=torch.bfloat16)
    attention = transformer.blocks[0].attn
    expected = F.linear(F.linear(x, attention.qkv_proj.weight), attention.out_proj.weight)
    assert torch.equal(attention(x), expected)


def test_full_trainer_cli_toml_and_install(monkeypatch):
    from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser, read_config_from_file

    parser = create_parser()
    assert parser.parse_args([]).h3_attention_mxfp8 == "off"
    argv = ["--config_file", "candidate.toml"]
    with (
        patch("os.path.exists", return_value=True),
        patch("builtins.open", mock_open(read_data='h3_attention_mxfp8 = "forward_dx"\n')),
    ):
        args = read_config_from_file(parser.parse_args(argv), parser, argv)
    assert args.h3_attention_mxfp8 == "forward_dx"

    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    calls = []

    def fake_native(a, weight, *, cache_weight=True):
        calls.append(True)
        return a.mm(weight.t())

    monkeypatch.setattr(mx, "_native_mx", fake_native)
    args.gradient_checkpointing = False
    transformer = model()
    net = MiniMaxH3Trainer()._build_network(args, None, transformer, None, None)
    net.transformer.blocks[0].attn(torch.randn(1, 2, 3, dtype=torch.bfloat16)).sum().backward()
    assert len(calls) == 4


def test_forward_dx_dw_compiled_graph_and_opcheck(monkeypatch):
    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    monkeypatch.setattr(mx, "_native_mx", lambda a, weight, **_: a.mm(weight.t()))
    monkeypatch.setattr(mx, "_native_mx_dw", lambda grad, activation, *, seed_g, seed_x: grad.t().mm(activation))
    x = torch.randn(2, 3, 7, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(5, 7, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(2, 3, 5, dtype=torch.bfloat16)
    assert all(value == "SUCCESS" for value in torch.library.opcheck(mx.project, (x, weight, True, False, True)).values())
    assert all(
        value == "SUCCESS"
        for value in torch.library.opcheck(mx._backward, (grad, x.detach(), weight.detach(), True, False, True)).values()
    )

    transformer = model()
    mx.install(transformer, mx.MXFP8_DW_MODE)
    graphs = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(transformer.blocks[0].attn, backend=backend, fullgraph=True)
    for _ in range(3):
        inp = torch.randn(1, 7, 3, dtype=torch.bfloat16, requires_grad=True)
        compiled(inp).sum().backward()
    assert len(graphs) == 1


def test_mxfp8_dw_rng_state_hooks_roundtrip(tmp_path):
    save_hooks = []
    load_hooks = []
    acc = SimpleNamespace(
        is_main_process=True,
        register_save_state_pre_hook=lambda fn: save_hooks.append(fn) or fn,
        register_load_state_pre_hook=lambda fn: load_hooks.append(fn) or fn,
    )
    mx.register_mxfp8_dw_state_hooks(acc)
    mx.seed_mxfp8_dw_rng(123)
    first_pair = mx._dw_sr_seeds.next_pair()
    save_hooks[0]([], [], str(tmp_path))
    expected_next = mx._dw_sr_seeds.next_pair()
    assert expected_next != first_pair
    mx.seed_mxfp8_dw_rng(999)
    load_hooks[0]([], str(tmp_path))
    assert mx._dw_sr_seeds.next_pair() == expected_next
    # Missing or corrupt SR RNG state on forward_dx_dw resume must fail instead of replaying seeds.
    empty_dir = tmp_path / "missing"
    empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="missing MXFP8 dW SR RNG state"):
        load_hooks[0]([], str(empty_dir))
    (empty_dir / mx._DW_RNG_STATE_FILE).write_text("{bad json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot read MXFP8 dW SR RNG state"):
        load_hooks[0]([], str(empty_dir))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("projection", ["qkv_proj", "out_proj"])
def test_cuda_forward_dx_dw_sm120_end_to_end_and_rng_replay(projection):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")

    outputs, inputs = mx.PROJECTIONS[projection]
    x = torch.randn((1, 1808, inputs), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((outputs, inputs), device="cuda", dtype=torch.bfloat16) * 0.02
    grad = torch.randn((1, 1808, outputs), device="cuda", dtype=torch.bfloat16)

    mx.seed_mxfp8_dw_rng(42)
    snapshot = mx.mxfp8_dw_rng_state_dict()

    x1 = x.detach().clone().requires_grad_(True)
    w1 = weight.detach().clone().requires_grad_(True)
    y1 = mx.project(x1, w1, True, False, True)
    y1.backward(grad)

    x2 = x.detach().clone().requires_grad_(True)
    w2 = weight.detach().clone().requires_grad_(True)
    y2 = mx.project(x2, w2, True, False, True)
    y2.backward(grad)

    assert torch.isfinite(x1.grad).all() and torch.isfinite(w1.grad).all()
    assert not torch.equal(w1.grad, w2.grad)  # independent SR seeds per backward call

    ref_dw = grad.reshape(-1, outputs).t().mm(x.reshape(-1, inputs)).float()
    cos = F.cosine_similarity(w1.grad.float().flatten(), ref_dw.flatten(), dim=0).item()
    assert cos > 0.99

    # Restoring the host-side SR seed stream reproduces bit-exact dW.
    mx.load_mxfp8_dw_rng_state_dict(snapshot)
    x3 = x.detach().clone().requires_grad_(True)
    w3 = weight.detach().clone().requires_grad_(True)
    y3 = mx.project(x3, w3, True, False, True)
    y3.backward(grad)
    assert torch.equal(w1.grad, w3.grad)
    assert torch.equal(x1.grad, x3.grad)
