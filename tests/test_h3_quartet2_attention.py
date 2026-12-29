import hashlib
import struct
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from test_h3_quartet2_bf16_tail import model_with_blocks
from musubi_tuner.minimax_h3 import mxfp8_attention as mx
from musubi_tuner.minimax_h3 import quartet2_ffn as q
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer


class LinearOracle:
    @staticmethod
    def forward(ctx, x, weight, *_):
        ctx.save_for_backward(x, weight)
        return x @ weight.t()

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        return grad @ weight, grad.t() @ x, None, None, None, None, None, None


def backend():
    return q.Quartet2Backend(LinearOracle, None, torch.eye(128, dtype=torch.bfloat16), torch.device("cpu"), native=False)


def build(count=1, *, attention=True, tail=0, mx_tail=0, mode="off"):
    model = model_with_blocks(count)
    trainer = MiniMaxH3Trainer()
    trainer._quartet2_backend = backend()
    args = SimpleNamespace(
        h3_freeze_blocks=None,
        h3_freeze_params=None,
        h3_quartet2_ffn=True,
        h3_quartet2_attention=attention,
        h3_quartet2_bf16_tail=tail,
        h3_quartet2_mxfp8_tail=mx_tail,
        h3_attention_mxfp8=mode,
        gradient_checkpointing=False,
        debug_no_save_weights=True,
        mem_eff_save=False,
        seed=13,
    )
    trainer._build_network(args, None, model, None, None)
    return model


def test_cli():
    parser = create_parser()
    assert parser.parse_args([]).h3_quartet2_attention is False
    args = parser.parse_args(["--h3_quartet2_attention"])
    trainer = MiniMaxH3Trainer()
    for validate in (q.validate_quartet2_training_args, MiniMaxH3NetworkTrainer().handle_model_specific_args):
        with pytest.raises(ValueError, match="requires --h3_quartet2_ffn"):
            validate(args)
    args.h3_quartet2_ffn = True
    args.full_bf16, args.mixed_precision = True, "bf16"
    with pytest.raises(ValueError, match="LoRA"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)
    assert trainer.extra_metadata(args)["ss_h3_quartet2_attention"] == "True"
    for keep in ("none", "attention"):
        args.h3_checkpoint_keep = keep
        q.validate_quartet2_training_args(args)
    for mode in mx.VALID_MODES:
        args.h3_attention_mxfp8 = mode
        args.h3_quartet2_mxfp8_tail = 0
        with pytest.raises(ValueError, match="mxfp8_tail"):
            q.validate_quartet2_training_args(args)
        args.h3_quartet2_mxfp8_tail = 4
        q.validate_quartet2_training_args(args)


@pytest.mark.parametrize(
    "key,value,reason",
    [
        *(("h3_checkpoint_keep", keep, "checkpoint_keep") for keep in ("qkv", "adaln", "mlp")),
        ("h3_freeze_params", [r"^blocks\.49\.attn\.qkv_proj\.weight$"], "freeze"),
        ("h3_freeze_params", ["attn.out_proj.weight"], "freeze"),
        ("h3_bf16_tma_dw", True, "tma_dw"),
        ("network_module", "lora", "LoRA"),
        ("full_bf16", False, "BF16"),
    ],
)
def test_invalid_args(key, value, reason):
    args = SimpleNamespace(h3_quartet2_ffn=True, h3_quartet2_attention=True, mixed_precision="bf16", full_bf16=True)
    setattr(args, key, value)
    with pytest.raises(ValueError, match=reason):
        q.validate_quartet2_training_args(args)


def test_seeds():
    engine = build()._quartet2_engine
    token = (7, 42, 1)
    seeds = [engine.seeds_for(token, i) for i in range(4)]
    assert len(set(sum(seeds, ()))) == 16
    for i in range(2):
        payload = struct.pack("<QQQQ", *token, i)
        assert seeds[i] == tuple(
            int.from_bytes(
                hashlib.blake2b(payload + label, key=engine._root, digest_size=8, person=b"h3-q2-seed-v1").digest(), "little"
            )
            for label in (b"forward-cpu", b"forward-cuda", b"backward-cpu", b"backward-cuda")
        )
    with pytest.raises(ValueError):
        engine.seeds_for(token, 4)


@pytest.mark.parametrize("opaque,rows", [(False, 3), (True, 131), (False, 131), (True, 3)])
def test_block_checkpoint_replay(monkeypatch, opaque, rows):
    model = build()
    engine, block = model._quartet2_engine, model.blocks[0]
    block.attn.opaque_attention = opaque
    events = []
    original = engine.seeds_for

    def record(token, projection):
        seeds = original(token, projection)
        events.append((projection, seeds))
        return seeds

    monkeypatch.setattr(engine, "seeds_for", record)
    x = torch.randn(1, rows, 128, requires_grad=True)
    time = torch.randn(1, 64)
    indices = torch.zeros(rows, dtype=torch.long)
    token = (engine.next_invocation(), 0, 0)
    run = torch.compile(block, backend="eager") if rows == 3 else block

    def scoped(value):
        with engine.block_scope(token):
            return run(value, time, indices, None, None)

    before = torch.get_rng_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = checkpoint(scoped, x, use_reentrant=False)
    assert out.shape == x.shape
    assert [i for i, _ in events] == [2, 3, 0, 1]
    out.float().square().mean().backward()
    assert events[4:] == events[:4]
    assert torch.equal(before, torch.get_rng_state())
    for layer in (block.attn.qkv_proj, block.attn.out_proj):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.count_nonzero()


def test_fallback_and_autocast():
    attn = build().blocks[0].attn
    x = torch.randn(1, 3, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        expected = attn(x)
    torch.testing.assert_close(attn.eval()(x), expected, atol=0, rtol=0)
    attn.train()
    with pytest.raises(RuntimeError, match="autocast"):
        attn.project_out(x.float())
    with pytest.raises(ValueError, match="zero rows"):
        attn.project_qkv(x[:, :0], None)
    with attn._quartet2_engine.block_scope((0, 0, 0)), torch.autocast("cpu", dtype=torch.bfloat16):
        assert attn(x.float()).dtype == torch.bfloat16


@pytest.mark.parametrize("tail,mx_tail,mode", [(0, 0, "off"), (2, 0, "off"), (2, 10, "off"), *((1, 4, m) for m in mx.VALID_MODES)])
def test_tail(monkeypatch, tail, mx_tail, mode):
    calls, seeds = [], []
    monkeypatch.setattr(mx, "seed_mxfp8_dw_rng", seeds.append)
    monkeypatch.setattr(mx, "install", lambda *_: pytest.fail("global install"))

    def project(x, weight, *flags):
        calls.append(flags)
        return x @ weight.t()

    monkeypatch.setattr(mx, "project", project)
    model = build(13, tail=tail, mx_tail=mx_tail, mode=mode)
    assert seeds == ([13] if mode == "forward_dx_dw" else [])
    start = len(model.blocks) - tail - mx_tail
    for i, block in enumerate(model.blocks):
        expected = model._quartet2_engine if i < start else None
        assert block.attn._quartet2_engine is block.mlp._quartet2_engine is expected
        for layer in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2):
            calls.clear()
            x = torch.ones(3, layer.in_features, dtype=torch.bfloat16)
            layer(x)
            is_mx = start <= i < start + mx_tail
            flags = (
                mode != "forward" or layer in (block.mlp.fc1, block.mlp.fc2),
                mode == "forward_dx_tma_qkv_dw" and layer is block.attn.qkv_proj,
                mode == "forward_dx_dw",
            )
            assert calls == ([flags] if is_mx else [])
            calls.clear()
            with torch.no_grad():
                layer(x)
            assert not calls
    ref = model.token_refiner.blocks[0]
    assert ref.attn._quartet2_engine is ref.mlp._quartet2_engine is None
    assert ref.attn.qkv_proj.forward.__func__ is ref.attn.out_proj.forward.__func__ is nn.Linear.forward


@pytest.mark.parametrize("tail,mx_tail,version", [(0, 0, 2), (1, 0, 3), (0, 1, 4), (1, 1, 4)])
def test_formats(tail, mx_tail, version):
    legacy = build(3, attention=False, tail=tail, mx_tail=mx_tail)._quartet2_engine
    engine = build(3, tail=tail, mx_tail=mx_tail)._quartet2_engine
    old = legacy.state_dict()
    keys = {"version", "root", "backward", "next_invocation"}
    if version >= 3:
        keys.update(("main_block_count", "bf16_tail_blocks"))
    if version == 4:
        keys.add("mxfp8_tail_blocks")
    assert set(old) == keys and old["version"] == version
    state = engine.state_dict()
    assert state == dict(
        old,
        version=5,
        root=engine._root.hex(),
        attention=True,
        main_block_count=3,
        bf16_tail_blocks=tail,
        mxfp8_tail_blocks=mx_tail,
    )
    engine.load_state_dict(state)
    for target, saved in ((engine, old), (legacy, state)):
        with pytest.raises(RuntimeError, match="attention"):
            target.load_state_dict(saved)
    for change in (dict(attention=False), dict(attention=1), dict(main_block_count=4), dict(mxfp8_tail_blocks=-1)):
        with pytest.raises(RuntimeError):
            engine.load_state_dict(dict(state, **change))


@pytest.mark.parametrize("case", ["frozen", "dtype", "stride", "bias", "wrapped", "shape", "inner", "device", "keep"])
def test_atomic_install(case):
    model = model_with_blocks(2)
    attn = model.blocks[-1].attn
    if case == "frozen":
        attn.qkv_proj.weight.requires_grad_(False)
    elif case == "dtype":
        attn.out_proj.float()
    elif case == "stride":
        attn.out_proj.weight = nn.Parameter(attn.out_proj.weight.t())
    elif case == "bias":
        attn.qkv_proj.bias = nn.Parameter(torch.zeros(384))
    elif case == "wrapped":
        attn.out_proj.forward = lambda x: x
    elif case == "shape":
        attn.qkv_proj = nn.Linear(128, 383, bias=False, dtype=torch.bfloat16)
    elif case == "inner":
        attn.inner_dim = 256
    elif case == "device":
        attn.out_proj.to("meta")
    else:
        model.checkpoint_keep = "qkv"
    with pytest.raises(ValueError, match="Quartet-II attention"):
        model.enable_quartet2_ffn(backend(), attention=True)
    assert model._quartet2_engine is None
    assert all(b.attn._quartet2_engine is b.mlp._quartet2_engine is None for b in model.blocks)


def test_precision_transition_v5(tmp_path):
    from test_h3_quartet2_precision_transition import ENABLE, DISABLE, RNG, read, save_source, setup, snapshot

    source, target = tmp_path / "source", tmp_path / "target"
    original = save_source(source, False)
    run = setup(True, ENABLE, num_blocks=8)
    run.q._attention_enabled = True
    run.q._main_block_count = 8
    run.acc.load_state(str(source))
    run.q.next_invocation()
    run.acc.save_state(str(target))
    state = read(target / RNG)
    assert state["version"] == 5 and state["attention"] is True and "root_seed" in state
    with pytest.raises(RuntimeError, match="attention"):
        setup(True, num_blocks=8).acc.load_state(str(target))
    fresh = setup(True, num_blocks=8)
    fresh.q._attention_enabled = True
    fresh.q._main_block_count = 8
    fresh.acc.load_state(str(target))
    assert fresh.q.state_dict() == state
    restored = setup(False, DISABLE, num_blocks=8)
    restored.acc.load_state(str(target))
    torch.testing.assert_close(snapshot(restored), original, atol=0, rtol=0)


@pytest.mark.parametrize("projection", [2, 3])
def test_adjoint(projection):
    attn = build().blocks[0].attn
    layer = attn.qkv_proj if projection == 2 else attn.out_proj
    # Small integer operands make every product and reduction exact in BF16.
    with torch.no_grad():
        layer.weight.random_(0, 2)
    x = torch.randint(0, 2, (1, 3, 128), dtype=torch.bfloat16, requires_grad=True)
    with attn._quartet2_engine.block_scope((0, 0, 0)):
        y = attn._project_quartet2(x, layer, projection)
    g = torch.randint(-1, 2, y.shape, dtype=y.dtype)
    dx, dw = torch.autograd.grad(y, (x, layer.weight), g)
    assert (y * g).float().sum() == (x * dx).float().sum() == (layer.weight * dw).float().sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("projection,name", [(2, "qkv_proj"), (3, "out_proj")])
def test_sm120_adjoint(projection, name):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    engine = q.Quartet2Engine(q.load_quartet2_backend("cuda"))
    n, k = mx.PROJECTIONS[name]
    x = torch.randn(128, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = nn.Parameter(torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5)
    with engine.block_scope((0, 0, 0)):
        y = engine.project(x, weight, projection)
    # Independent quantization in backward permits only approximate adjointness.
    # Choosing g=y avoids cancellation in the reference inner product.
    dx, dw = torch.autograd.grad(y, (x, weight), y.detach())
    energy = y.detach().float().square().sum()
    assert energy.isfinite() and energy > 0
    for operand, grad in ((x, dx), (weight, dw)):
        torch.testing.assert_close((operand.detach().float() * grad.float()).sum(), energy, rtol=0.2, atol=0)


def test_legacy_v1_and_checkpoint_settings():
    model = build()
    engine = model._quartet2_engine
    legacy = build(attention=False)._quartet2_engine
    state = {"version": 1, "root": legacy._root.hex(), "next_invocation": 7}
    legacy.load_state_dict(state)
    assert legacy.next_invocation() == 7
    with pytest.raises(RuntimeError, match="attention"):
        engine.load_state_dict(state)
    for keep in ("qkv", "adaln", "mlp"):
        with pytest.raises(ValueError, match="Quartet-II attention"):
            model.set_checkpoint_keep(keep)


def test_transformer_checkpoint_scope(monkeypatch):
    model = build()
    model.enable_gradient_checkpointing()
    engine = model._quartet2_engine
    events = []
    original = engine.seeds_for

    def record(token, projection):
        result = original(token, projection)
        events.append((token, projection, result))
        return result

    monkeypatch.setattr(engine, "seeds_for", record)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(
            video_hidden_states=torch.zeros(1, 1, 96),
            audio_hidden_states=torch.zeros(1, 1, 32),
            encoder_hidden_states=torch.zeros(1, 1, 128),
            timestep=torch.zeros(1),
            timestep_indices=torch.zeros(3, dtype=torch.long),
            token_tags=torch.tensor([0, 1, 2]),
            position_ids=torch.zeros(3, 3, dtype=torch.long),
            video_indices=torch.tensor([0]),
            text_indices=torch.tensor([1]),
            audio_indices=torch.tensor([2]),
            token_tags_have_padding=False,
        )
    (out.video.float().sum() + out.audio.float().sum()).backward()
    assert [event[1] for event in events[:4]] == [2, 3, 0, 1]
    assert events[4:] == events[:4]
    assert engine.state_dict()["next_invocation"] == 1
