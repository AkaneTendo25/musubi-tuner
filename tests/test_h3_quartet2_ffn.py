import importlib
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import musubi_tuner.minimax_h3.quartet2_ffn as quartet2_ffn
from musubi_tuner.minimax_h3.model import MiniMaxH3FeedForward, MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3.quartet2_ffn import (
    Quartet2Backend,
    Quartet2Engine,
    _load_native_modules,
    install_quartet2_ffns,
    validate_quartet2_training_args,
)


class FakeNative:
    events = []
    fail = None

    @staticmethod
    def forward(ctx, x, weight, had, mode, disable_backward_quant=False, weight_amax=None, input_amax=None, scratch_amax=None):
        assert mode == "four_six" and disable_backward_quant is False
        assert weight_amax is input_amax is scratch_amax is None
        draw = int(torch.randint(0, 1 << 62, ()).item())
        FakeNative.events.append(("f", weight.shape[0], draw))
        if FakeNative.fail == "forward":
            raise RuntimeError("fake forward failure")
        ctx.fake_out = weight.shape[0]
        # Model saved quantized copies, not the live BF16 parameter/ring view.
        ctx.save_for_backward(x.detach().clone(), weight.detach().clone(), had)
        return x @ weight.t() + (draw % 17) / 64

    @staticmethod
    def backward(ctx, grad_output):
        draw = int(torch.randint(0, 1 << 62, ()).item())
        FakeNative.events.append(("b", ctx.fake_out, draw))
        if FakeNative.fail == "backward":
            raise RuntimeError("fake backward failure")
        x, weight, _had = ctx.saved_tensors
        factor = 1 + (draw % 4) / 4
        return ((grad_output @ weight) * factor, (grad_output.t() @ x) * factor, None, None, None, None, None, None)


@pytest.fixture(autouse=True)
def reset_fake():
    FakeNative.events = []
    FakeNative.fail = None
    yield
    FakeNative.fail = None


def fake_backend():
    return Quartet2Backend(FakeNative, "four_six", torch.eye(128, dtype=torch.bfloat16), torch.device("cpu"), False)


def make_ffn():
    ffn = MiniMaxH3FeedForward(128, 128).to(dtype=torch.bfloat16).train()
    ffn.fused_swiglu = False
    engine = install_quartet2_ffns([ffn], fake_backend())
    return ffn, engine


def make_x(rows=129):
    return torch.linspace(-0.5, 0.5, rows * 128).reshape(1, rows, 128).requires_grad_()


def forward(ffn, engine, x, token):
    with engine.block_scope(token), torch.autocast("cpu", dtype=torch.bfloat16):
        return ffn(x)


def test_exact_gradient_plumbing_fp32_input_and_padding():
    ffn, engine = make_ffn()
    x = make_x()
    token = (engine.next_invocation(), 0, 0)
    y = forward(ffn, engine, x, token)
    dy = torch.linspace(-0.4, 0.4, y.numel()).reshape(y.shape).to(torch.bfloat16)
    y.backward(dy)
    events = FakeNative.events
    assert [(e[0], e[1]) for e in events] == [("f", 256), ("f", 128), ("b", 128), ("b", 256)]
    f1, f2, b2, b1 = (event[2] for event in events)
    xp = F.pad(x.detach().to(torch.bfloat16).view(-1, 128), (0, 0, 0, 127))
    gp = F.pad(dy.view(-1, 128), (0, 0, 0, 127))
    w1, w2 = ffn.fc1.weight.detach(), ffn.fc2.weight.detach()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        p = xp @ w1.t() + (f1 % 17) / 64
        p = p.detach().requires_grad_()
        gate, value = p.chunk(2, dim=-1)
        activated = F.silu(gate) * value
        expected_y = activated @ w2.t() + (f2 % 17) / 64
    da = (gp @ w2) * (1 + (b2 % 4) / 4)
    expected_dw2 = (gp.t() @ activated.detach()) * (1 + (b2 % 4) / 4)
    (dp,) = torch.autograd.grad(activated, p, da)
    expected_dx = ((dp @ w1) * (1 + (b1 % 4) / 4))[:129].reshape_as(x).float()
    expected_dw1 = (dp.t() @ xp) * (1 + (b1 % 4) / 4)
    torch.testing.assert_close(y, expected_y[:129].reshape_as(y), rtol=0, atol=0)
    torch.testing.assert_close(x.grad, expected_dx, rtol=0, atol=0)
    torch.testing.assert_close(ffn.fc1.weight.grad, expected_dw1, rtol=0, atol=0)
    torch.testing.assert_close(ffn.fc2.weight.grad, expected_dw2, rtol=0, atol=0)
    assert x.grad.dtype == torch.float32
    assert ffn.fc1.weight.grad.dtype == ffn.fc2.weight.grad.dtype == torch.bfloat16


def test_rng_noise_sequence_and_exception_restoration():
    ffn, engine = make_ffn()
    x = make_x()
    state = torch.get_rng_state().clone()
    expected_noise = torch.randn(32)
    torch.set_rng_state(state)
    y = forward(ffn, engine, x, (engine.next_invocation(), 0, 0))
    assert torch.equal(torch.get_rng_state(), state)
    y.sum().backward()
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(torch.randn(32), expected_noise)

    state = torch.get_rng_state().clone()
    FakeNative.fail = "forward"
    with pytest.raises(RuntimeError, match="fake forward"):
        forward(ffn, engine, x, (engine.next_invocation(), 0, 0))
    assert torch.equal(torch.get_rng_state(), state)
    FakeNative.fail = None
    y = forward(ffn, engine, x, (engine.next_invocation(), 0, 0))
    state = torch.get_rng_state().clone()
    FakeNative.fail = "backward"
    with pytest.raises(RuntimeError, match="fake backward"):
        y.sum().backward()
    assert torch.equal(torch.get_rng_state(), state)


def test_tokens_resample_replay_and_state_roundtrip():
    ffn, engine = make_ffn()
    state = torch.get_rng_state().clone()
    token1 = (engine.next_invocation(), 4, 0)
    token2 = (engine.next_invocation(), 4, 0)
    assert len(set(engine.seeds_for(token1, 0))) == 4
    assert engine.seeds_for(token1, 0) != engine.seeds_for(token1, 1)
    assert engine.seeds_for(token1, 0) != engine.seeds_for(token2, 0)
    draws = []
    for token in (token1, token2, token1):
        FakeNative.events.clear()
        y = forward(ffn, engine, make_x(), token)
        y.sum().backward()
        draws.append(list(FakeNative.events))
    assert draws[0] == draws[2]
    assert draws[0] != draws[1]
    assert torch.equal(torch.get_rng_state(), state)
    saved = engine.state_dict()
    restored = Quartet2Engine(fake_backend())
    restored.load_state_dict(saved)
    assert restored.next_invocation() == engine.next_invocation()
    assert restored.seeds_for((3, 4, 0), 0) == engine.seeds_for((3, 4, 0), 0)


@pytest.mark.parametrize("compiled", [False, True])
def test_nonreentrant_checkpoint_replays_and_compiles_swiglu(compiled):
    ffn, engine = make_ffn()
    graphs = []
    if compiled:
        if not hasattr(torch, "compile"):
            pytest.skip("torch.compile unavailable")

        def counting_eager(graph, _inputs):
            graphs.append(graph)
            return graph.forward

        caller = torch.compile(ffn, backend=counting_eager, fullgraph=False)
    else:
        caller = ffn
    token = (engine.next_invocation(), 2, 0)
    count = engine.state_dict()["next_invocation"]

    def run(use_checkpoint):
        FakeNative.events.clear()
        x = make_x()

        def scoped(value):
            with engine.block_scope(token):
                return caller(value)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = checkpoint(scoped, x, use_reentrant=False) if use_checkpoint else scoped(x)
        before_backward = torch.get_rng_state().clone()
        grads = torch.autograd.grad(y, (x, ffn.fc1.weight, ffn.fc2.weight), torch.ones_like(y))
        assert torch.equal(torch.get_rng_state(), before_backward)
        return y.detach(), grads, list(FakeNative.events)

    eager_y, eager_g, eager_events = run(False)
    before = torch.get_rng_state().clone()
    checkpoint_y, checkpoint_g, checkpoint_events = run(True)
    assert torch.equal(torch.get_rng_state(), before)
    torch.testing.assert_close(checkpoint_y, eager_y, rtol=0, atol=0)
    for a, b in zip(checkpoint_g, eager_g):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    expected = {e[1]: e[2] for e in eager_events if e[0] == "f"}
    recomputed = [e for e in checkpoint_events if e[0] == "f"]
    assert len(recomputed) >= 4
    assert all(expected[e[1]] == e[2] for e in recomputed)
    assert engine.state_dict()["next_invocation"] == count
    if compiled:
        targets = [[str(node.target).lower() for node in graph.graph.nodes if node.op.startswith("call_")] for graph in graphs]
        assert any(any("silu" in name for name in names) and any("mul" in name for name in names) for names in targets)
        assert not any("quartet" in name for names in targets for name in names)


def tiny_config():
    return MiniMaxH3TransformerConfig(
        num_attention_heads=1,
        attention_head_dim=128,
        hidden_size=128,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=128,
        text_dim=128,
        freq_dim=64,
        time_embed_hidden_dim=128,
        time_embed_dim=64,
    )


def test_model_identity_state_dict_refiner_and_internal_checkpoint():
    model = MiniMaxH3Transformer(tiny_config()).to(dtype=torch.bfloat16).train()
    ids = {name: id(p) for name, p in model.named_parameters()}
    keys = set(model.state_dict())
    fc_ids = (id(model.blocks[0].mlp.fc1), id(model.blocks[0].mlp.fc2))
    model.enable_quartet2_ffn(fake_backend())
    assert ids == {name: id(p) for name, p in model.named_parameters()}
    assert keys == set(model.state_dict())
    assert fc_ids == (id(model.blocks[0].mlp.fc1), id(model.blocks[0].mlp.fc2))
    assert model.token_refiner.blocks[0].mlp._quartet2_engine is None
    plain = MiniMaxH3Transformer(tiny_config()).to(dtype=torch.bfloat16)
    plain.load_state_dict(model.state_dict(), strict=True)
    model.enable_gradient_checkpointing()
    kwargs = dict(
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
    before = torch.get_rng_state().clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(**kwargs)
        loss = result.video.float().sum() + result.audio.float().sum()
    assert torch.equal(torch.get_rng_state(), before)
    loss.backward()
    assert torch.equal(torch.get_rng_state(), before)
    assert model._quartet2_engine.state_dict()["next_invocation"] == 1
    forward_events = [event for event in FakeNative.events if event[0] == "f"]
    assert len(forward_events) >= 4
    assert len({event[2] for event in forward_events if event[1] == 256}) == 1
    assert len({event[2] for event in forward_events if event[1] == 128}) == 1
    assert model.blocks[0].mlp.fc1.weight.grad.dtype == torch.bfloat16


def test_saved_hooks_and_repointed_weight_do_not_change_backward():
    ffn, engine = make_ffn()
    token = (engine.next_invocation(), 0, 0)
    x = make_x()
    y = forward(ffn, engine, x, token)
    reference = torch.autograd.grad(y, (x, ffn.fc1.weight, ffn.fc2.weight), torch.ones_like(y))
    raw_ptrs = {ffn.fc1.weight.data_ptr(), ffn.fc2.weight.data_ptr()}
    packed, unpacked = [], []

    def pack(tensor):
        packed.append(tensor.data_ptr())
        assert tensor.data_ptr() not in raw_ptrs
        return tensor

    def unpack(tensor):
        unpacked.append(tensor.data_ptr())
        return tensor

    x2 = make_x()
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        y2 = forward(ffn, engine, x2, token)
        ffn.fc1.weight.data = torch.zeros_like(ffn.fc1.weight)
        ffn.fc2.weight.data = torch.zeros_like(ffn.fc2.weight)
        actual = torch.autograd.grad(y2, (x2, ffn.fc1.weight, ffn.fc2.weight), torch.ones_like(y2))
    assert packed and unpacked
    for a, b in zip(reference, actual):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_disabled_and_eval_paths_need_no_native_import(monkeypatch):
    original = importlib.import_module

    def guarded(name, *args, **kwargs):
        if name.startswith(("quartet2", "musubi_tuner.minimax_h3.nvfp4")):
            raise AssertionError("unexpected optional import")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", guarded)
    plain = MiniMaxH3FeedForward(128, 128)
    plain(torch.ones(1, 2, 128)).sum().backward()
    ffn, engine = make_ffn()
    ffn.eval()
    FakeNative.events.clear()
    with torch.no_grad():
        ffn(torch.ones(1, 2, 128, dtype=torch.bfloat16))
    assert not FakeNative.events
    with pytest.raises(RuntimeError, match="outer block invocation scope"):
        engine.project(torch.ones(128, 128, dtype=torch.bfloat16), ffn.fc2.weight, 1)


def test_freeze_api_and_cli_rejections(monkeypatch):
    ffn = MiniMaxH3FeedForward(128, 128).to(dtype=torch.bfloat16)
    ffn.fc1.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="trainable BF16"):
        install_quartet2_ffns([ffn], fake_backend())
    assert ffn._quartet2_engine is None
    good = dict(h3_quartet2_ffn=True, mixed_precision="bf16", full_bf16=True)
    validate_quartet2_training_args(SimpleNamespace(**good))
    for change in (
        {"fp8_base": True},
        {"h3_int8_attention": "train"},
        {"network_module": "lora"},
        {"h3_freeze_blocks": "0"},
        {"h3_freeze_params": ["blocks[.]0[.]mlp[.]fc1[.]weight"]},
        {"h3_swiglu_chunk_rows": 128},
        {"compile_fullgraph": True},
        {"h3_checkpoint_keep": "mlp"},
    ):
        with pytest.raises(ValueError):
            validate_quartet2_training_args(SimpleNamespace(**(good | change)))
    original = importlib.import_module

    def bad_api(name, *args, **kwargs):
        if name.startswith("musubi_tuner.minimax_h3.nvfp4"):
            return SimpleNamespace()
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", bad_api)
    with pytest.raises(RuntimeError, match="expected FOUR_SIX/RHT API"):
        _load_native_modules()


def test_adafactor_sees_original_bf16_parameters():
    optimizer_type = getattr(torch.optim, "Adafactor", None)
    if optimizer_type is None:
        pytest.skip("torch.optim.Adafactor unavailable")
    ffn, engine = make_ffn()
    parameter = ffn.fc1.weight
    before = parameter.detach().clone()
    optimizer = optimizer_type(ffn.parameters(), lr=0.01)
    forward(ffn, engine, make_x(), (engine.next_invocation(), 0, 0)).float().square().mean().backward()
    assert parameter.grad is not None and parameter.grad.dtype == torch.bfloat16
    optimizer.step()
    assert ffn.fc1.weight is parameter and parameter.dtype == torch.bfloat16
    assert not torch.equal(parameter, before)


def _mock_stream_probe(monkeypatch, wrong_index=None, gate_finished=False, fail_candidate=False):
    """CPU-only scheduling simulation; it is not a CUDA correctness test."""
    trace = []
    state = SimpleNamespace(stream="default", probes=0, events=0, gate_recorded=False, drains=0, candidate=None)

    class MockStream:
        def __init__(self, name):
            self.name = name

        def synchronize(self):
            trace.append(("sync", self.name))
            if self.name == "default" and state.gate_recorded:
                state.drains += 1
                for index, value in enumerate(state.candidate or ()):
                    value.tensor.fill_(index + 1)

    default, other = MockStream("default"), MockStream("other")

    @contextmanager
    def use_stream(stream):
        previous = state.stream
        state.stream = stream.name
        try:
            yield
        finally:
            state.stream = previous

    class MockEvent:
        def __init__(self, name):
            self.name = name

        def record(self):
            trace.append(("record", self.name, state.stream))
            if self.name == "gate":
                state.gate_recorded = True

        def synchronize(self):
            trace.append(("event_sync", self.name))

        def query(self):
            trace.append(("query", self.name))
            return gate_finished

    def new_event():
        name = ("gate", "done")[state.events]
        state.events += 1
        return MockEvent(name)

    class Result:
        def __init__(self, phase, index, value):
            self.phase, self.index = phase, index
            self.tensor = torch.tensor([value], dtype=torch.float32)

        def clone(self):
            trace.append(("clone", self.phase, self.index, state.stream))
            return self.tensor.clone()

    def fake_probe(_backend, _x, _weight, _grad):
        phase = ("reference", "warm", "candidate")[state.probes]
        state.probes += 1
        trace.append(("probe", phase, state.stream))
        if phase == "candidate" and fail_candidate:
            raise RuntimeError("injected candidate failure")
        result = tuple(
            Result(phase, index, -7 if phase == "candidate" and index == wrong_index else index + 1) for index in range(3)
        )
        if phase == "candidate":
            state.candidate = result
        return result

    monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: default)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: other)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda, "Event", new_event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: trace.append(("device_sync",)))
    monkeypatch.setattr(torch.cuda, "_sleep", lambda cycles: trace.append(("sleep", cycles, state.stream)), raising=False)
    monkeypatch.setattr(quartet2_ffn, "_probe_once", fake_probe)
    return state, trace


@pytest.mark.parametrize("wrong_index", [None, 0, 1, 2], ids=["correct", "y", "dx", "dw"])
def test_stream_probe_snapshots_and_cleanup_cpu_mock(monkeypatch, wrong_index):
    state, trace = _mock_stream_probe(monkeypatch, wrong_index=wrong_index)
    backend = SimpleNamespace(device=torch.device("cpu"))
    if wrong_index is None:
        quartet2_ffn._probe_native_stream(backend)
    else:
        with pytest.raises(RuntimeError, match="did not respect the current CUDA stream"):
            quartet2_ffn._probe_native_stream(backend)
    # The simulated late default work repairs the originals, not the snapshots.
    assert state.drains == 1
    assert [value.tensor.item() for value in state.candidate] == [1, 2, 3]
    assert [event for event in trace if event[0] == "probe"] == [
        ("probe", "reference", "default"),
        ("probe", "warm", "other"),
        ("probe", "candidate", "other"),
    ]
    assert [event for event in trace if event[0] == "clone"] == [
        ("clone", phase, index, stream)
        for phase, stream in (("reference", "default"), ("warm", "other"), ("candidate", "other"))
        for index in range(3)
    ]
    sleep = trace.index(("sleep", 200_000_000, "default"))
    warm_last = trace.index(("clone", "warm", 2, "other"))
    assert any(warm_last < index < sleep for index, event in enumerate(trace) if event == ("device_sync",))
    assert trace.index(("record", "gate", "default")) < trace.index(("probe", "candidate", "other"))
    done_record = trace.index(("record", "done", "other"))
    assert all(trace.index(("clone", "candidate", index, "other")) < done_record for index in range(3))
    done_sync = trace.index(("event_sync", "done"))
    gate_query = trace.index(("query", "gate"))
    assert done_record < done_sync < gate_query < trace.index(("sync", "default"), gate_query + 1)


def test_stream_probe_inconclusive_fails_closed_cpu_mock(monkeypatch):
    state, trace = _mock_stream_probe(monkeypatch, wrong_index=0, gate_finished=True)
    with pytest.raises(RuntimeError, match="stream probe was inconclusive"):
        quartet2_ffn._probe_native_stream(SimpleNamespace(device=torch.device("cpu")))
    assert state.drains == 1
    gate_query = trace.index(("query", "gate"))
    assert gate_query < trace.index(("sync", "default"), gate_query + 1)


def test_stream_probe_exception_drains_default_cpu_mock(monkeypatch):
    state, trace = _mock_stream_probe(monkeypatch, fail_candidate=True)
    with pytest.raises(RuntimeError, match="injected candidate failure"):
        quartet2_ffn._probe_native_stream(SimpleNamespace(device=torch.device("cpu")))
    assert state.drains == 1
    assert trace.index(("record", "gate", "default")) < trace.index(("probe", "candidate", "other"))
    assert ("record", "done", "other") not in trace
    assert trace[-1] == ("sync", "default")


@pytest.mark.parametrize("failure", [None, "import", "hadamard", "forward", "backward"])
def test_load_backend_rng_scope_and_cross_thread_probe_cpu_mock(monkeypatch, failure):
    """Use real load/probe/RNG wrappers with CPU tensors standing in for CUDA."""
    device = torch.device("cuda:1")
    caller = threading.get_ident()
    state = SimpleNamespace(
        active=False,
        device_events=[],
        init=[],
        probe_owned=None,
        probe_states=[],
        once_states=[],
        aranges=[],
        native=[],
        workers=[],
    )
    cuda_gens = tuple(torch.Generator().manual_seed(seed) for seed in (101, 102))
    init_cpu = torch.Generator().manual_seed(0x48335132)
    init_cuda = torch.Generator().manual_seed(0x48335133)

    def snapshot():
        return (torch.get_rng_state().clone(),) + tuple(g.get_state().clone() for g in cuda_gens)

    original = snapshot()

    def assert_original(actual):
        assert len(actual) == len(original)
        assert all(torch.equal(a, b) for a, b in zip(actual, original))

    real_arange = torch.arange
    a = real_arange(128 * 128, dtype=torch.float32).reshape(128, 128)
    expected_x = ((a.remainder(31) - 15) / 16).to(torch.bfloat16)
    expected_w = ((a.t().contiguous().remainder(29) - 14) / 16).to(torch.bfloat16)
    expected_g = ((a.remainder(23) - 11) / 16).to(torch.bfloat16)

    class BoundedRLock:
        # A bounded acquisition turns a lock-order deadlock into a test failure.
        def __init__(self):
            self.lock = threading.RLock()
            self.owner = None
            self.depth = 0

        def __enter__(self):
            if not self.lock.acquire(timeout=3):
                raise RuntimeError("timed out entering the preflight RNG scope")
            self.owner = threading.get_ident()
            self.depth += 1
            return self

        def __exit__(self, _type, _value, _traceback):
            self.depth -= 1
            if not self.depth:
                self.owner = None
            self.lock.release()

        def owned(self):
            return self.owner == threading.get_ident()

    rng_lock = BoundedRLock()
    monkeypatch.setattr(quartet2_ffn, "_RNG_LOCK", rng_lock)

    @contextmanager
    def mock_cuda_device(value):
        assert value == device and not state.active
        state.active = True
        state.device_events.append(("enter", value))
        try:
            yield
        finally:
            state.device_events.append(("exit", value))
            state.active = False

    def capability(value):
        assert value == device
        return 10, 0

    def get_cuda_rng(device=None):
        assert device == 1
        return cuda_gens[device].get_state().clone()

    def set_cuda_rng(new_state, device=None):
        assert device == 1
        cuda_gens[device].set_state(new_state)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.cuda, "device", mock_cuda_device)
    monkeypatch.setattr(torch.cuda, "default_generators", cuda_gens)
    monkeypatch.setattr(torch.cuda, "get_rng_state", get_cuda_rng)
    monkeypatch.setattr(torch.cuda, "set_rng_state", set_cuda_rng)

    # CPU projection tensors represent cuda:1; retain the real RNG context.
    real_device = quartet2_ffn._device

    def mapped_device(value):
        value = torch.device(value)
        return device if value.type == "cpu" else real_device(value)

    monkeypatch.setattr(quartet2_ffn, "_device", mapped_device)

    def mapped_arange(*args, **kwargs):
        if kwargs.get("device") != device:
            return real_arange(*args, **kwargs)
        assert state.active and threading.get_ident() == caller
        before = snapshot()
        mapped = dict(kwargs, device="cpu")
        result = real_arange(*args, **mapped)
        state.aranges.append((args, kwargs.get("dtype"), before, snapshot()))
        return result

    monkeypatch.setattr(torch, "arange", mapped_arange)

    class MockHad(torch.Tensor):
        @staticmethod
        def __new__(cls):
            return torch.Tensor._make_subclass(cls, torch.ones((128, 128), dtype=torch.bfloat16), False)

        @property
        def device(self):
            return device

    def init_draw(stage):
        assert state.active and rng_lock.owned() and threading.get_ident() == caller
        state.init.append(stage)
        assert torch.randint(0, 1 << 30, ()).item() == torch.randint(0, 1 << 30, (), generator=init_cpu).item()
        assert (
            torch.randint(0, 1 << 30, (), generator=cuda_gens[1]).item()
            == torch.randint(0, 1 << 30, (), generator=init_cuda).item()
        )
        if failure == stage:
            raise RuntimeError(f"injected {stage} failure")

    def draw(stage):
        assert state.active and rng_lock.owned()
        before_cpu = torch.get_rng_state().clone()
        before_cuda = cuda_gens[1].get_state().clone()
        cpu_draw = int(torch.randint(0, 1 << 30, ()).item())
        cuda_draw = int(torch.randint(0, 1 << 30, (), generator=cuda_gens[1]).item())
        assert not torch.equal(before_cpu, torch.get_rng_state())
        assert not torch.equal(before_cuda, cuda_gens[1].get_state())
        state.native.append((stage, threading.get_ident(), cpu_draw, cuda_draw))
        if failure == stage:
            raise RuntimeError(f"injected {stage} failure")
        return cpu_draw, cuda_draw

    class ProbeNative:
        @staticmethod
        def forward(ctx, x, weight, had, mode, disable_backward_quant, weight_amax, input_amax, scratch_amax):
            assert had.device == device and mode == "four_six" and disable_backward_quant is False
            assert weight_amax is input_amax is scratch_amax is None
            cpu_draw, cuda_draw = draw("forward")
            return x + weight + ((cpu_draw ^ cuda_draw) % 7) / 64

        @staticmethod
        def backward(ctx, grad_output):
            cpu_draw, cuda_draw = draw("backward")
            factor = 1 + ((cpu_draw ^ cuda_draw) % 4) / 4
            return grad_output * factor, grad_output * factor, None, None, None, None, None, None

    def mock_hadamard(size, dtype, actual_device):
        assert (size, dtype, actual_device) == (128, torch.bfloat16, device)
        init_draw("hadamard")
        return MockHad()

    def mock_modules():
        init_draw("import")
        return SimpleNamespace(Quartet_II_fn=ProbeNative, get_hadamard_matrix=mock_hadamard), "four_six"

    real_backend_type = quartet2_ffn.Quartet2Backend

    def make_backend(*args, **kwargs):
        assert state.active and rng_lock.owned() and threading.get_ident() == caller
        state.init.append("backend")
        return real_backend_type(*args, **kwargs)

    monkeypatch.setattr(quartet2_ffn, "_load_native_modules", mock_modules)
    monkeypatch.setattr(quartet2_ffn, "Quartet2Backend", make_backend)

    real_once = quartet2_ffn._probe_once
    stream_state, _ = _mock_stream_probe(monkeypatch)

    def observe_once(backend, x, weight, grad):
        assert state.active and threading.get_ident() == caller
        assert torch.equal(x.detach(), expected_x)
        assert torch.equal(weight.detach(), expected_w)
        assert torch.equal(grad, expected_g)
        state.once_states.append(snapshot())
        try:
            return real_once(backend, x, weight, grad)
        finally:
            state.once_states.append(snapshot())

    monkeypatch.setattr(quartet2_ffn, "_probe_once", observe_once)

    real_stream_probe = quartet2_ffn._probe_native_stream

    def observe_stream(backend):
        assert state.active and threading.get_ident() == caller
        state.probe_owned = rng_lock.owned()
        state.probe_states.append(snapshot())
        try:
            return real_stream_probe(backend)
        finally:
            state.probe_states.append(snapshot())

    monkeypatch.setattr(quartet2_ffn, "_probe_native_stream", observe_stream)

    real_grad = torch.autograd.grad

    def threaded_grad(*args, **kwargs):
        assert state.active and threading.get_ident() == caller
        condition = threading.Condition()
        outcome = {}

        def work():
            # This acquisition can occur only after the caller starts waiting.
            with condition:
                pass
            try:
                outcome["value"] = real_grad(*args, **kwargs)
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                with condition:
                    outcome["done"] = True
                    condition.notify()

        worker = threading.Thread(target=work, name="q2-test-autograd", daemon=True)
        with condition:
            worker.start()
            state.workers.append(worker)
            finished = condition.wait_for(lambda: outcome.get("done", False), timeout=10)
        if not finished:
            raise RuntimeError("cross-thread autograd worker timed out")
        worker.join(timeout=2)
        if worker.is_alive():
            raise RuntimeError("cross-thread autograd worker did not exit")
        if "error" in outcome:
            raise outcome["error"]
        return outcome["value"]

    monkeypatch.setattr(torch.autograd, "grad", threaded_grad)

    try:
        if failure is None:
            backend = quartet2_ffn.load_quartet2_backend(device)
        else:
            with pytest.raises(RuntimeError, match="Quartet-II native preflight failed") as caught:
                quartet2_ffn.load_quartet2_backend(device)
            assert f"injected {failure} failure" in str(caught.value.__cause__)
    finally:
        for worker in state.workers:
            worker.join(timeout=5)
        assert not any(worker.is_alive() for worker in state.workers)

    assert state.device_events == [("enter", device), ("exit", device)]
    assert not state.active
    assert_original(snapshot())
    expected_init = (
        ["import"]
        if failure == "import"
        else (["import", "hadamard"] if failure == "hadamard" else ["import", "hadamard", "backend"])
    )
    assert state.init == expected_init
    expected_native = {
        None: ["forward", "backward"] * 3,
        "import": [],
        "hadamard": [],
        "forward": ["forward"],
        "backward": ["forward", "backward"],
    }[failure]
    assert [event[0] for event in state.native] == expected_native
    for stage, thread_id, _, _ in state.native:
        assert (thread_id == caller) == (stage == "forward")
    assert len(state.workers) == (3 if failure is None else 1 if failure == "backward" else 0)

    if failure in ("import", "hadamard"):
        assert not state.probe_states and not state.once_states and not state.aranges
    else:
        assert state.probe_owned is False
        assert len(state.probe_states) == 2
        assert len(state.once_states) == (6 if failure is None else 2)
        for saved in state.probe_states + state.once_states:
            assert_original(saved)
        assert len(state.aranges) == 1
        args, dtype, before, after = state.aranges[0]
        assert args == (128 * 128,) and dtype == torch.float32
        assert_original(before)
        assert_original(after)

    if failure is None:
        assert backend.native and backend.device == device and backend.fn is ProbeNative
        assert stream_state.drains == 1
        for stage in ("forward", "backward"):
            draws = [(cpu, cuda) for name, _, cpu, cuda in state.native if name == stage]
            assert len(draws) == 3 and len(set(draws)) == 1
    else:
        assert stream_state.drains == 0


class _StateHookAccelerator:
    """Exercise real hook registration without saving model or optimizer files."""

    def __init__(self, main=True):
        self.is_main_process = main
        self.save_hooks = []
        self.load_hooks = []
        self.dense_pending = False

    def unwrap_model(self, model):
        return model

    def register_save_state_pre_hook(self, hook):
        self.save_hooks.append(hook)
        return hook

    def register_load_state_pre_hook(self, hook):
        self.load_hooks.append(hook)
        return hook

    def save_state(self, directory, models):
        for hook in self.save_hooks:
            hook(models, [], directory)

    def load_state(self, directory, models):
        for hook in self.load_hooks:
            hook(models, directory)


def _register_test_state_hooks(monkeypatch, enabled):
    from musubi_tuner.minimax_h3_train import MiniMaxH3NetworkTrainer, MiniMaxH3Trainer
    from musubi_tuner.training import h3_dense_state

    class PendingMarker:
        def __init__(self, accelerator):
            self.accelerator = accelerator

        def __truediv__(self, name):
            assert name == h3_dense_state.INCOMPLETE
            return self

        def unlink(self):
            assert self.accelerator.dense_pending
            self.accelerator.dense_pending = False

    def dense_save(self, models, _weights, _directory):
        if self.accelerator.is_main_process and any(self._handled(model) for model in models):
            self.accelerator.dense_pending = True
            self.pending_output = PendingMarker(self.accelerator)

    monkeypatch.setattr(h3_dense_state.DenseStateHooks, "save", dense_save)
    monkeypatch.setattr(h3_dense_state.DenseStateHooks, "load", lambda *_args: None)
    monkeypatch.setattr(MiniMaxH3NetworkTrainer, "_register_hooks_and_resume", lambda _self, _args, _accelerator, _network: None)
    engine = Quartet2Engine(fake_backend()) if enabled else None
    network = SimpleNamespace(transformer=SimpleNamespace(_quartet2_engine=engine))
    accelerator = _StateHookAccelerator()
    trainer = MiniMaxH3Trainer()
    trainer._dense_optimizer = object()
    # No explicit resume: the disabled hooks still need to be registered.
    args = SimpleNamespace(h3_quartet2_ffn=enabled, resume=None)
    trainer._register_hooks_and_resume(args, accelerator, network)
    return accelerator, network


def test_enabled_save_disabled_overwrite_and_resume_hooks(monkeypatch, tmp_path):
    enabled, enabled_network = _register_test_state_hooks(monkeypatch, True)
    disabled, disabled_network = _register_test_state_hooks(monkeypatch, False)
    marker = tmp_path / "h3_quartet2_rng.json"

    enabled.save_state(tmp_path, [enabled_network])
    assert marker.is_file() and not enabled.dense_pending
    original = marker.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="requires --h3_quartet2_ffn"):
        disabled.load_state(tmp_path, [disabled_network])
    assert marker.read_text(encoding="utf-8") == original

    disabled.is_main_process = False
    disabled.save_state(tmp_path, [disabled_network])
    assert marker.read_text(encoding="utf-8") == original
    disabled.is_main_process = True
    disabled.save_state(tmp_path, [object()])
    assert marker.read_text(encoding="utf-8") == original

    path_type = type(marker)
    real_unlink = path_type.unlink

    def checked_unlink(path, *args, **kwargs):
        if path == marker:
            assert disabled.is_main_process and disabled.dense_pending
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "unlink", checked_unlink)
    disabled.save_state(tmp_path, [disabled_network])
    assert not marker.exists() and not disabled.dense_pending
    disabled.load_state(tmp_path, [disabled_network])
    with pytest.raises(RuntimeError, match="requires h3_quartet2_rng.json"):
        enabled.load_state(tmp_path, [enabled_network])


def test_disabled_cleanup_failure_leaves_dense_transaction_pending(monkeypatch, tmp_path):
    disabled, network = _register_test_state_hooks(monkeypatch, False)
    marker = tmp_path / "h3_quartet2_rng.json"
    marker.write_text("{}", encoding="utf-8")
    path_type = type(marker)
    real_unlink = path_type.unlink

    def failed_unlink(path, *args, **kwargs):
        if path == marker:
            assert disabled.dense_pending
            raise OSError("simulated cleanup failure")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "unlink", failed_unlink)
    with pytest.raises(OSError, match="simulated cleanup failure"):
        disabled.save_state(tmp_path, [network])
    assert disabled.dense_pending and marker.is_file()


def test_checkpoint_maxima_replay_and_invalidation():
    maxima = quartet2_ffn._checkpoint_maxima
    cache = {}
    seeds = (1, 2, 3, 4)
    weight = torch.nn.Parameter(torch.tensor([2.0]))
    x = torch.tensor([-3.0])
    with torch.no_grad():
        pair = maxima(cache, seeds, x, weight)
        assert tuple(map(float, pair)) == (2, 3)
        assert maxima(cache, seeds, x.clone(), weight) is pair
        assert not cache
        maxima(cache, seeds, x, weight)
        weight.grad = torch.tensor([-5.0])
        torch.optim.SGD([weight], lr=1.0).step()
        assert float(maxima(cache, seeds, x, weight)[0]) == 7
        assert float(maxima({}, seeds, x * 2, weight)[1]) == 6
        replacement = torch.nn.Parameter(torch.tensor([11.0]))
        assert float(maxima(cache, seeds, x, replacement)[0]) == 11


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [1, 127, 128, 129, 7033])
def test_native_projection_matches_explicit_padding(rows):
    from musubi_tuner.minimax_h3.nvfp4 import _build

    if torch.cuda.get_device_capability() not in _build._ARCHES:
        pytest.skip("requires native NVFP4")
    engine = Quartet2Engine(quartet2_ffn.load_quartet2_backend("cuda"))
    x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(384, 256, device="cuda", dtype=torch.bfloat16))
    dy = torch.randn(rows, 384, device="cuda", dtype=torch.bfloat16)

    def evaluate(value, cache):
        with engine.block_scope((0, 0, 0), cache):
            y = engine.project(value, w, 2)[:rows]
        return y, *torch.autograd.grad(y, (x, w), dy)

    expected = evaluate(F.pad(x, (0, 0, 0, -rows % 128)), None)
    cache = {}
    for _ in range(2):
        for result, ref in zip(evaluate(x, cache), expected):
            assert torch.isfinite(result).all() and torch.equal(result, ref)
    assert not cache


def test_parse_and_validate_quartet2_replay_cache():
    parse = quartet2_ffn.parse_quartet2_replay_cache
    assert parse("") == {}
    assert parse(None) == {}
    assert parse("fc2:46,out:46,qkv:10") == {1: 46, 3: 46, 2: 10}
    assert parse("fc1:0,fc2:8") == {1: 8}

    for bad in ("fc2", "bad:4", "fc2:-1", "fc2:51", "fc2:abc", "fc2:4,fc2:8"):
        with pytest.raises(ValueError):
            parse(bad)

    from musubi_tuner.minimax_h3_train import create_parser

    parser = create_parser()
    assert parser.parse_args([]).h3_quartet2_replay_cache == ""
    parsed = parser.parse_args(["--h3_quartet2_replay_cache", "fc2:46,out:46"])
    assert parsed.h3_quartet2_replay_cache == "fc2:46,out:46"

    with pytest.raises(ValueError, match="requires --h3_quartet2_ffn"):
        quartet2_ffn.validate_quartet2_training_args(parsed)

    parsed_ffn = parser.parse_args(
        ["--mixed_precision", "bf16", "--full_bf16", "--h3_quartet2_ffn", "--h3_quartet2_replay_cache", "fc2:46,out:46"]
    )
    with pytest.raises(ValueError, match="requires --h3_quartet2_attention"):
        quartet2_ffn.validate_quartet2_training_args(parsed_ffn)

    parsed_ok = parser.parse_args(
        [
            "--mixed_precision",
            "bf16",
            "--full_bf16",
            "--h3_quartet2_ffn",
            "--h3_quartet2_attention",
            "--h3_quartet2_replay_cache",
            "fc2:46,out:46,qkv:10",
        ]
    )
    quartet2_ffn.validate_quartet2_training_args(parsed_ok)


def test_quartet2_replay_cache_skips_second_mm_and_invalidates_on_version(monkeypatch):
    mm_calls = []

    class _StubFn:
        @staticmethod
        def forward(ctx, x, weight, had, mode, _flag, w_amax, x_amax, _extra):
            ctx.save_for_backward(x, weight)
            cached = getattr(ctx, "_h3_cached_output", None)
            if cached is not None:
                ctx._h3_cached_output = None
                return cached.view_as(cached)
            mm_calls.append(x.shape)
            return torch.matmul(x, weight.t())

        @staticmethod
        def backward(ctx, grad_output):
            x, weight = ctx.saved_tensors
            return torch.matmul(grad_output, weight), torch.matmul(grad_output.t(), x), None, None, None, None, None, None

    backend = Quartet2Backend(
        fn=_StubFn,
        had=torch.eye(128, dtype=torch.bfloat16),
        mode=None,
        device=torch.device("cpu"),
        native=False,
    )
    engine = Quartet2Engine(backend, replay_cache={1: 2})
    # Exercise native checkpoint replay path on CPU by toggling native flag after init.
    backend = Quartet2Backend(
        fn=_StubFn,
        had=backend.had,
        mode=None,
        device=torch.device("cpu"),
        native=True,
    )
    engine.backend = backend
    monkeypatch.setattr("musubi_tuner.minimax_h3.nvfp4.linear.abs_max", lambda t: t.abs().max())
    monkeypatch.setattr("musubi_tuner.minimax_h3.nvfp4.quant._check_extent", lambda *a, **kw: None)

    x = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16))
    dy = torch.randn(128, 128, dtype=torch.bfloat16)

    cache = {}
    # Pass 1 (block 0 < limit 2): computes and caches output.
    with engine.block_scope((0, 0, 0), cache):
        y1 = engine.project(x, w, 1)
    assert len(mm_calls) == 1
    assert "_h3_replay_outputs" in cache and len(cache["_h3_replay_outputs"]) == 1

    # Pass 2 (checkpoint recompute, same block & version): hits cache, skips mm, bit-exact grads.
    with engine.block_scope((0, 0, 0), cache):
        y2 = engine.project(x, w, 1)
        dx2, dw2 = torch.autograd.grad(y2, (x, w), dy)
    assert len(mm_calls) == 1
    assert torch.equal(y1, y2)
    assert len(cache["_h3_replay_outputs"]) == 0

    # Compare gradients against uncached baseline.
    with engine.block_scope((0, 0, 0), None):
        y_ref = engine.project(x, w, 1)
        dx_ref, dw_ref = torch.autograd.grad(y_ref, (x, w), dy)
    assert torch.equal(dx2, dx_ref) and torch.equal(dw2, dw_ref)

    # Weight version bump must invalidate cached entry.
    mm_calls.clear()
    cache2 = {}
    with engine.block_scope((0, 0, 0), cache2):
        engine.project(x, w, 1)
    with torch.no_grad():
        w.add_(0.01)
    with engine.block_scope((0, 0, 0), cache2):
        engine.project(x, w, 1)
    assert len(mm_calls) == 2

    # Block index >= limit must not cache.
    mm_calls.clear()
    cache3 = {}
    with engine.block_scope((0, 2, 0), cache3):
        engine.project(x, w, 1)
    assert len(mm_calls) == 1
    assert "_h3_replay_outputs" not in cache3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_projection_replay_cache_bit_exact():
    from musubi_tuner.minimax_h3.nvfp4 import _build

    if torch.cuda.get_device_capability() not in _build._ARCHES:
        pytest.skip("requires native NVFP4")
    backend = quartet2_ffn.load_quartet2_backend("cuda")
    engine = Quartet2Engine(backend, replay_cache={1: 1, 3: 1})
    x = torch.randn(257, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(384, 256, device="cuda", dtype=torch.bfloat16))
    dy = torch.randn(257, 384, device="cuda", dtype=torch.bfloat16)

    def eval_once(cache):
        with engine.block_scope((0, 0, 0), cache):
            y = engine.project(x, w, 1)[:257]
        return y, *torch.autograd.grad(y, (x, w), dy)

    ref = eval_once(None)
    cache = {}
    first = eval_once(cache)
    second = eval_once(cache)
    for pair in (first, second):
        for got, exp in zip(pair, ref):
            assert torch.isfinite(got).all() and torch.equal(got, exp)
    assert not cache.get("_h3_replay_outputs")


def test_project_output_rows_validation_and_trimmed_grad_fn():
    class _FakeFn:
        explicit_rng_mode = object()

        @staticmethod
        def forward(ctx, x, weight, had, mode, disable_bwd, w_amax, x_amax, scratch):
            ctx.save_for_backward(x, weight)
            return x @ weight.t()

        @staticmethod
        def backward(ctx, grad_output):
            x, weight = ctx.saved_tensors
            return grad_output @ weight, grad_output.t() @ x, None, None, None, None, None, None

    backend = quartet2_ffn.Quartet2Backend(
        fn=_FakeFn,
        mode=_FakeFn.explicit_rng_mode,
        had=torch.eye(128, dtype=torch.bfloat16),
        device=torch.device("cpu"),
        native=False,
    )
    engine = Quartet2Engine(backend)
    w = torch.nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16))
    x = torch.randn(135, 128, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(135, 128, dtype=torch.bfloat16)

    with engine.block_scope((0, 0, 0)):
        with pytest.raises(ValueError, match="output_rows must be an integer"):
            engine.project(x, w, 2, output_rows=True)
        with pytest.raises(ValueError, match="must pad to 256"):
            engine.project(x, w, 2, output_rows=128)
        with pytest.raises(ValueError, match="must pad to 256"):
            engine.project(x, w, 2, output_rows=257)
        y_trim = engine.project(x, w, 2, output_rows=135)
    assert y_trim.shape == (135, 128)
    assert type(y_trim.grad_fn).__name__ == "_NativeProjectionBackward"
    dx_trim, dw_trim = torch.autograd.grad(y_trim, (x, w), dy)

    with engine.block_scope((0, 0, 0)):
        y_slice = engine.project(x, w, 2)[:135]
    dx_slice, dw_slice = torch.autograd.grad(y_slice, (x, w), dy)
    assert torch.equal(y_trim, y_slice)
    assert torch.equal(dx_trim, dx_slice)
    assert torch.equal(dw_trim, dw_slice)

    # FC2 pattern: padded input (256 rows with zero tail) + trimmed output_rows=135.
    x_pad = torch.nn.functional.pad(x.detach(), (0, 0, 0, 256 - 135)).requires_grad_(True)
    with engine.block_scope((0, 0, 0)):
        y_fc2 = engine.project(x_pad, w, 1, output_rows=135)
    assert y_fc2.shape == (135, 128)
    dx_fc2, dw_fc2 = torch.autograd.grad(y_fc2, (x_pad, w), dy)
    assert dx_fc2.shape == (256, 128)
    assert torch.equal(dx_fc2[:135], dx_trim)
    assert torch.equal(dx_fc2[135:], torch.zeros_like(dx_fc2[135:]))
    assert torch.equal(dw_fc2, dw_trim)

    # Non-reentrant checkpoint with trimmed output and non-contiguous upstream gradient.
    dy_noncontig = torch.randn(128, 135, dtype=torch.bfloat16).t()
    assert not dy_noncontig.is_contiguous()
    x_ref = x.detach().clone().requires_grad_(True)
    with engine.block_scope((0, 0, 0)):
        y_ref = engine.project(x_ref, w, 2)[:135]
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_ref, w), dy_noncontig)
    x_ckpt = x.detach().clone().requires_grad_(True)

    def _run_ckpt(inp):
        with engine.block_scope((0, 0, 0)):
            return engine.project(inp, w, 2, output_rows=135)

    y_ckpt = checkpoint(_run_ckpt, x_ckpt, use_reentrant=False)
    dx_ckpt, dw_ckpt = torch.autograd.grad(y_ckpt, (x_ckpt, w), dy_noncontig)
    assert torch.equal(y_ckpt, y_ref)
    assert torch.equal(dx_ckpt, dx_ref)
    assert torch.equal(dw_ckpt, dw_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("padded_input", [False, True])
def test_native_projection_output_rows_bit_exact_cuda(padded_input):
    from musubi_tuner.minimax_h3.nvfp4 import _build

    if torch.cuda.get_device_capability() not in _build._ARCHES:
        pytest.skip("requires native NVFP4")
    torch.manual_seed(9001 + int(padded_input))
    backend = quartet2_ffn.load_quartet2_backend("cuda")
    engine = Quartet2Engine(backend, replay_cache={1: 1, 2: 1})
    valid_rows = 257
    padded_rows = 384
    raw_x = torch.randn(valid_rows, 256, device="cuda", dtype=torch.bfloat16)
    x_base = torch.nn.functional.pad(raw_x, (0, 0, 0, padded_rows - valid_rows)) if padded_input else raw_x
    w = torch.nn.Parameter(torch.randn(384, 256, device="cuda", dtype=torch.bfloat16))
    dy = torch.randn(valid_rows, 384, device="cuda", dtype=torch.bfloat16)
    proj = 1 if padded_input else 2

    x_ref = x_base.clone().requires_grad_(True)
    with engine.block_scope((0, 0, 0), None):
        y_ref = engine.project(x_ref, w, proj)[:valid_rows]
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_ref, w), dy)

    cache = {}
    for _ in range(2):
        x_got = x_base.clone().requires_grad_(True)
        with engine.block_scope((0, 0, 0), cache):
            y_got = engine.project(x_got, w, proj, output_rows=valid_rows)
        assert y_got.shape == (valid_rows, 384)
        assert type(y_got.grad_fn).__name__ == "_NativeProjectionBackward"
        dx_got, dw_got = torch.autograd.grad(y_got, (x_got, w), dy)
        for got, exp in ((y_got, y_ref), (dx_got, dx_ref), (dw_got, dw_ref)):
            assert torch.isfinite(got).all() and torch.equal(got, exp)
    assert not cache.get("_h3_replay_outputs")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("padded_input", [False, True])
def test_native_projection_nonreentrant_checkpoint_trimmed_cuda(padded_input):
    from musubi_tuner.minimax_h3.nvfp4 import _build

    if torch.cuda.get_device_capability() not in _build._ARCHES:
        pytest.skip("requires native NVFP4")
    torch.manual_seed(9101 + int(padded_input))
    backend = quartet2_ffn.load_quartet2_backend("cuda")
    engine = Quartet2Engine(backend, replay_cache={1: 1, 2: 1})
    valid_rows = 257
    padded_rows = 384
    raw_x = torch.randn(valid_rows, 256, device="cuda", dtype=torch.bfloat16)
    x_base = torch.nn.functional.pad(raw_x, (0, 0, 0, padded_rows - valid_rows)) if padded_input else raw_x
    w = torch.nn.Parameter(torch.randn(384, 256, device="cuda", dtype=torch.bfloat16))
    dy = torch.randn(384, valid_rows, device="cuda", dtype=torch.bfloat16).t()
    assert not dy.is_contiguous()
    proj = 1 if padded_input else 2
    token = (0, 0, 0)

    x_ref = x_base.clone().requires_grad_(True)
    with engine.block_scope(token, None):
        y_ref = engine.project(x_ref, w, proj)[:valid_rows]
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_ref, w), dy)

    cache = {}
    x_ckpt = x_base.clone().requires_grad_(True)

    def _run(inp):
        with engine.block_scope(token, cache):
            return engine.project(inp, w, proj, output_rows=valid_rows)

    y_ckpt = checkpoint(_run, x_ckpt, use_reentrant=False)
    assert y_ckpt.shape == (valid_rows, 384)
    dx_ckpt, dw_ckpt = torch.autograd.grad(y_ckpt, (x_ckpt, w), dy)
    for got, exp in ((y_ckpt, y_ref), (dx_ckpt, dx_ref), (dw_ckpt, dw_ref)):
        assert torch.isfinite(got).all() and torch.equal(got, exp)
    assert not cache.get("_h3_replay_outputs")
