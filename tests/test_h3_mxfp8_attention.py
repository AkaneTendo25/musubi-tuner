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

    def pack(tensor, *, stochastic, seed):
        assert not stochastic and seed == 0
        seen.append(tensor.clone())
        return tensor

    def mm(a, b):
        return a.mm(b.t())

    fake = SimpleNamespace(_pack=pack, _mm=mm)
    monkeypatch.setitem(sys.modules, "musubi_tuner.minimax_h3.mxfp8_attention_quant", fake)
    a = torch.randn(3, 7, dtype=torch.bfloat16)
    weight = torch.randn(7, 5, dtype=torch.bfloat16).t()
    actual = mx._native_mx(a, weight)
    assert torch.equal(actual, a.mm(weight.t()))
    assert [tuple(t.shape) for t in seen] == [(128, 128), (128, 128)]
    assert torch.count_nonzero(seen[0][3:]) == 0
    assert torch.count_nonzero(seen[1][5:]) == 0


@pytest.mark.parametrize("mx_dx", [False, True])
def test_padded_crop_and_noncontiguous_input_match_fake_metadata(monkeypatch, mx_dx):
    def padded_native(a, weight):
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

    def fake_native(a, weight):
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


@pytest.mark.parametrize("mode", ["forward", "forward_dx"])
def test_training_replay_eval_and_no_grad(monkeypatch, mode):
    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    calls = []

    def fake_native(a, weight):
        calls.append(tuple(weight.shape))
        return a.mm(weight.t()) + 0.125

    monkeypatch.setattr(mx, "_native_mx", fake_native)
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

    transformer.eval()
    calls.clear()
    block.attn(x)
    assert not calls


def test_compiled_forward_reuses_graph_after_warmup(monkeypatch):
    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    monkeypatch.setattr(mx, "_native_mx", lambda a, weight: a.mm(weight.t()))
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


@pytest.mark.parametrize("mode", ["forward", "forward_dx"])
def test_four_block_save_resume_lifecycle(monkeypatch, mode):
    monkeypatch.setattr(mx, "PROJECTIONS", {"qkv_proj": (4, 3), "out_proj": (3, 4)})
    calls = []

    def fake_native(a, weight):
        calls.append(True)
        return a.mm(weight.t()) + 0.125

    monkeypatch.setattr(mx, "_native_mx", fake_native)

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
    torch.save({"model": first.state_dict(), "optimizer": first_opt.state_dict()}, stream)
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

    def fake_native(a, weight):
        calls.append(True)
        return a.mm(weight.t())

    monkeypatch.setattr(mx, "_native_mx", fake_native)
    args.gradient_checkpointing = False
    transformer = model()
    net = MiniMaxH3Trainer()._build_network(args, None, transformer, None, None)
    net.transformer.blocks[0].attn(torch.randn(1, 2, 3, dtype=torch.bfloat16)).sum().backward()
    assert len(calls) == 4
