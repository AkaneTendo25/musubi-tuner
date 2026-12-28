import json
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3 import quartet2_ffn as quartet
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer


class FakeNative:
    calls = []

    @staticmethod
    def forward(ctx, x, weight, had, mode, disable_backward_quant=False, weight_amax=None, input_amax=None, scratch_amax=None):
        assert mode == "four_six" and disable_backward_quant is False
        draw = int(torch.randint(0, 1 << 30, ()).item())
        FakeNative.calls.append(("forward", tuple(weight.shape), draw))
        ctx.save_for_backward(x.detach().clone(), weight.detach().clone())
        return x @ weight.t() + (draw % 7) / 64

    @staticmethod
    def backward(ctx, grad_output):
        draw = int(torch.randint(0, 1 << 30, ()).item())
        FakeNative.calls.append(("backward", draw))
        x, weight = ctx.saved_tensors
        return grad_output @ weight, grad_output.t() @ x, None, None, None, None, None, None


def backend(backward="nvfp4"):
    return quartet.Quartet2Backend(
        FakeNative, "four_six", torch.eye(128, dtype=torch.bfloat16), torch.device("cpu"), native=False, backward=backward
    )


def model_with_blocks(n):
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=1,
        attention_head_dim=128,
        hidden_size=128,
        num_layers=n,
        num_refiner_layers=1,
        ffn_dim=128,
        text_dim=128,
        freq_dim=64,
        time_embed_hidden_dim=128,
        time_embed_dim=64,
    )
    model = MiniMaxH3Transformer(config).to(dtype=torch.bfloat16)
    for block in model.blocks:
        block.mlp.fused_swiglu = False
    return model


def trainer_install(model, tail, backward="nvfp4", mx_tail=0):
    trainer = MiniMaxH3Trainer()
    trainer._quartet2_backend = backend(backward)
    args = SimpleNamespace(
        h3_freeze_blocks=None,
        h3_freeze_params=None,
        h3_quartet2_ffn=True,
        h3_quartet2_bf16_tail=tail,
        h3_quartet2_mxfp8_tail=mx_tail,
        gradient_checkpointing=False,
        debug_no_save_weights=True,
        mem_eff_save=False,
    )
    network = trainer._build_network(args, None, model, None, None)
    assert network.transformer is model
    return model._quartet2_engine


@pytest.mark.parametrize("tail", [0, 10])
def test_production_trainer_installs_default_or_40_10_without_changing_weights(tail):
    model = model_with_blocks(50)
    original = {name: id(p) for name, p in model.named_parameters()}
    keys = set(model.state_dict())
    engine = trainer_install(model, tail)
    assert {name: id(p) for name, p in model.named_parameters()} == original
    assert set(model.state_dict()) == keys
    assert model.token_refiner.blocks[0].mlp._quartet2_engine is None
    assert [i for i, b in enumerate(model.blocks) if b.mlp._quartet2_engine is None] == list(range(50 - tail, 50))
    assert all(b.mlp._quartet2_engine is engine for b in model.blocks[: 50 - tail])
    state = engine.state_dict()
    assert state["version"] == (3 if tail else 2)
    if tail:
        assert state["bf16_tail_blocks"] == 10 and state["main_block_count"] == 50
    else:
        assert set(state) == {"version", "backward", "root", "next_invocation"}

    for index in (0, 39, 40, 49):
        FakeNative.calls = []
        x = torch.randn(1, 3, 128, dtype=torch.bfloat16, requires_grad=True)
        before = torch.get_rng_state().clone()
        with engine.block_scope((engine.next_invocation(), index, 0)), torch.autocast("cpu", dtype=torch.bfloat16):
            output = model.blocks[index].mlp(x)
        output.float().sum().backward()
        assert torch.equal(before, torch.get_rng_state())
        assert x.grad is not None and torch.isfinite(x.grad).all()
        fwd = [call for call in FakeNative.calls if call[0] == "forward"]
        assert len(fwd) == (2 if index < 50 - tail else 0)
        assert model.blocks[index].mlp.fc1.weight.grad is not None
        assert model.blocks[index].mlp.fc2.weight.grad is not None

    model.eval()
    FakeNative.calls = []
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        model.blocks[0].mlp(torch.ones(1, 3, 128, dtype=torch.bfloat16))
    assert FakeNative.calls == []


def test_checkpoint_replay_uses_same_rng_with_tail_selected():
    model = model_with_blocks(4)
    engine = trainer_install(model, 2)
    block = model.blocks[1].mlp
    token = (engine.next_invocation(), 1, 0)
    x = torch.randn(1, 9, 128, dtype=torch.bfloat16, requires_grad=True)
    before = torch.get_rng_state().clone()

    def scoped(value):
        with engine.block_scope(token):
            return block(value)

    FakeNative.calls = []
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = checkpoint(scoped, x, use_reentrant=False)
    output.float().sum().backward()
    draws = [call for call in FakeNative.calls if call[0] == "forward"]
    assert len(draws) >= 4 and len({c[2] for c in draws if c[1][0] == 256}) == 1
    assert len({c[2] for c in draws if c[1][0] == 128}) == 1
    assert engine.state_dict()["next_invocation"] == 1
    assert torch.equal(before, torch.get_rng_state())
    assert [b.mlp._quartet2_engine is None for b in model.blocks] == [False, False, True, True]


def test_resume_rejects_other_backward_precision():
    native = trainer_install(model_with_blocks(4), 2)
    before = native.state_dict()
    with pytest.raises(RuntimeError, match="backward precision mismatch"):
        native.load_state_dict(dict(before, backward="mxfp8"))
    assert native.state_dict() == before


def test_resume_mask_and_legacy_states_reject_mismatch_without_mutating_rng():
    selected = trainer_install(model_with_blocks(4), 2)
    selected.next_invocation()
    saved = selected.state_dict()
    matching = trainer_install(model_with_blocks(4), 2)
    matching.load_state_dict(saved)
    assert matching.state_dict() == saved
    assert matching.seeds_for((1, 0, 0), 0) == selected.seeds_for((1, 0, 0), 0)
    default = trainer_install(model_with_blocks(4), 0)
    legacy2 = default.state_dict()
    legacy1 = {k: legacy2[k] for k in ("root", "next_invocation")} | {"version": 1}
    default.load_state_dict(legacy1)
    default.load_state_dict(legacy2)
    different_tail = trainer_install(model_with_blocks(4), 1)
    different_length = trainer_install(model_with_blocks(5), 2)
    for engine, state in (
        (default, saved),
        (selected, legacy1),
        (selected, legacy2),
        (different_tail, saved),
        (different_length, saved),
    ):
        before = engine.state_dict()
        with pytest.raises(RuntimeError, match="BF16 tail selection mismatch"):
            engine.load_state_dict(state)
        assert engine.state_dict() == before
    malformed = dict(saved, bf16_tail_blocks=True)
    before = matching.state_dict()
    with pytest.raises(RuntimeError, match="invalid Quartet-II training RNG state"):
        matching.load_state_dict(malformed)
    assert matching.state_dict() == before
    with pytest.raises(RuntimeError, match="invalid Quartet-II training RNG state"):
        default.load_state_dict(dict(legacy2, bf16_tail_blocks=2))


def test_resume_hooks_save_selection_and_restore_compatible_state(tmp_path):
    class Accelerator:
        is_main_process = True

        def unwrap_model(self, model):
            return model

        def register_save_state_pre_hook(self, callback):
            self.save = callback

        def register_load_state_pre_hook(self, callback):
            self.load = callback

    first, second = model_with_blocks(4), model_with_blocks(4)
    engine = trainer_install(first, 2)
    trainer_install(second, 2)
    engine.next_invocation()
    a, b = Accelerator(), Accelerator()
    quartet.register_quartet2_state_hooks(a, SimpleNamespace(transformer=first))
    quartet.register_quartet2_state_hooks(b, SimpleNamespace(transformer=second))
    a.save([], [], tmp_path)
    b.load([], tmp_path)
    assert second._quartet2_engine.state_dict() == engine.state_dict()


def test_invalid_tail_and_late_or_partial_selection_fail_closed():
    for tail in (-1, True, 1.5):
        with pytest.raises(ValueError, match="non-negative integer"):
            quartet.validate_quartet2_training_args(SimpleNamespace(h3_quartet2_ffn=True, h3_quartet2_bf16_tail=tail))
    with pytest.raises(ValueError, match="requires --h3_quartet2_ffn"):
        quartet.validate_quartet2_training_args(SimpleNamespace(h3_quartet2_ffn=False, h3_quartet2_bf16_tail=2))
    with pytest.raises(ValueError, match="requires --h3_quartet2_ffn"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(SimpleNamespace(h3_quartet2_ffn=False, h3_quartet2_bf16_tail=2))
    model = model_with_blocks(4)
    with pytest.raises(ValueError, match="at least one"):
        trainer_install(model, 4)
    assert model._quartet2_engine is None
    engine = trainer_install(model, 0)
    engine.next_invocation()
    with pytest.raises(RuntimeError, match="before training"):
        quartet.select_quartet2_bf16_tail(model, 2)
    assert all(block.mlp._quartet2_engine is engine for block in model.blocks)
    other = model_with_blocks(4)
    engine = trainer_install(other, 0)
    other.blocks[1].mlp._quartet2_engine = None
    with pytest.raises(RuntimeError, match="every main FFN"):
        quartet.select_quartet2_bf16_tail(other, 2)
    assert all(other.blocks[i].mlp._quartet2_engine is engine for i in (0, 2, 3))


@pytest.mark.parametrize("mx_tail,bf_tail", [(3, 7), (10, 0)])
def test_mixed_ffn_tail_training_replay_and_resume(monkeypatch, mx_tail, bf_tail):
    from musubi_tuner.minimax_h3 import mxfp8_attention as mx

    calls = []

    def project(x, weight, mx_dx, tma_dw=False, mx_dw=False):
        assert mx_dx and not tma_dw and not mx_dw
        calls.append(id(weight))
        return torch.nn.functional.linear(x, weight)

    monkeypatch.setattr(mx, "project", project)
    model = model_with_blocks(50)
    weights = {k: id(p) for k, p in model.named_parameters()}
    engine = trainer_install(model, bf_tail, mx_tail=mx_tail)
    assert weights == {k: id(p) for k, p in model.named_parameters()}
    for i, block in enumerate(model.blocks):
        assert block.mlp._quartet2_engine is (engine if i < 40 else None)
    x = torch.randn(1, 4, 128, dtype=torch.bfloat16, requires_grad=True)
    for i in range(40, 50):
        mlp = model.blocks[i].mlp
        calls.clear()
        with torch.no_grad():
            expected = mlp(x)
        assert not calls
        mlp.eval()
        assert torch.equal(mlp(x), expected) and not calls
        mlp.train()
        y = checkpoint(mlp, x, use_reentrant=False)
        assert torch.equal(y, expected)
        y.sum().backward()
        assert calls == ([id(mlp.fc1.weight), id(mlp.fc2.weight)] * 2 if i < 40 + mx_tail else [])
        assert all(p.grad is not None for p in (x, mlp.fc1.weight, mlp.fc2.weight))
    state = engine.state_dict()
    assert state["version"] == 4 and state["mxfp8_tail_blocks"] == mx_tail and state["bf16_tail_blocks"] == bf_tail
    engine.load_state_dict(state)
    with pytest.raises(RuntimeError, match="MXFP8 tail"):
        trainer_install(model_with_blocks(50), 10).load_state_dict(state)
    with pytest.raises(RuntimeError, match="invalid Quartet-II"):
        engine.load_state_dict(dict(state, mxfp8_tail_blocks=0))
    assert engine.state_dict() == state


def test_mxfp8_tail_propagates_mxfp8_dw_with_forward_dx_dw(monkeypatch):
    from musubi_tuner.minimax_h3 import mxfp8_attention as mx

    seen_flags = []

    def project(x, weight, mx_dx, tma_dw=False, mx_dw=False):
        seen_flags.append((mx_dx, tma_dw, mx_dw))
        return torch.nn.functional.linear(x, weight)

    monkeypatch.setattr(mx, "project", project)
    for mode, expected_dw in (("forward_dx", False), ("forward_dx_dw", True)):
        seen_flags.clear()
        model = model_with_blocks(50)
        args = SimpleNamespace(
            h3_freeze_blocks=None,
            h3_freeze_params=None,
            h3_quartet2_ffn=True,
            h3_quartet2_backward="nvfp4",
            h3_quartet2_bf16_tail=0,
            h3_quartet2_mxfp8_tail=10,
            h3_attention_mxfp8=mode,
            seed=42,
            h3_bf16_tma_dw=False,
            gradient_checkpointing=False,
            debug_no_save_weights=True,
            mem_eff_save=False,
        )
        trainer = MiniMaxH3Trainer()
        trainer._quartet2_backend = backend("nvfp4")
        monkeypatch.setattr(mx, "install", lambda *_a, **_k: None)
        monkeypatch.setattr(mx, "seed_mxfp8_dw_rng", lambda *_a, **_k: None)
        trainer._build_network(args, None, model, None, None)
        x = torch.randn(1, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        model.blocks[40].mlp(x).sum().backward()
        assert seen_flags == [(True, False, expected_dw), (True, False, expected_dw)]


def test_mxfp8_tail_limits_and_metadata(monkeypatch):
    from musubi_tuner.minimax_h3 import mxfp8_attention as mx

    args = create_parser().parse_args(["--h3_quartet2_mxfp8_tail", "10"])
    assert MiniMaxH3Trainer().extra_metadata(args)["ss_h3_quartet2_mxfp8_tail"] == "10"
    with pytest.raises(ValueError, match="requires --h3_quartet2_ffn"):
        quartet.validate_quartet2_training_args(args)
    args.h3_quartet2_ffn = True
    args.h3_quartet2_bf16_tail = 40
    with pytest.raises(ValueError, match="at least one"):
        quartet.validate_quartet2_training_args(args)
    for invalid in (-1, True, 1.5, 3, 4):
        model = model_with_blocks(4)
        with pytest.raises(ValueError):
            trainer_install(model, 1, mx_tail=invalid)
        assert model._quartet2_engine is None
    monkeypatch.setattr(mx, "mxfp8_weight_cache_enabled", lambda: True)
    with pytest.raises(ValueError, match="WEIGHT_CACHE"):
        trainer_install(model_with_blocks(4), 1, mx_tail=1)


def test_parser_defaults_validation_and_checkpoint_metadata():
    parser = create_parser()
    default = parser.parse_args([])
    assert default.h3_quartet2_mxfp8_tail == 0
    assert default.h3_quartet2_ffn is False and default.h3_quartet2_bf16_tail == 0
    args = parser.parse_args(["--h3_quartet2_ffn", "--h3_quartet2_bf16_tail", "10"])
    args.mixed_precision, args.full_bf16 = "bf16", True
    quartet.validate_quartet2_training_args(args)
    assert MiniMaxH3Trainer().extra_metadata(args)["ss_h3_quartet2_bf16_tail"] == "10"
    with redirect_stderr(StringIO()), pytest.raises(SystemExit):
        parser.parse_args(["--h3_quartet2_backward", "mxfp8"])
    with redirect_stderr(StringIO()), pytest.raises(SystemExit):
        parser.parse_args(["--h3_quartet2_bf16_tail", "ten"])


def register_ordered_hooks(monkeypatch, model, dense_load, enabled=True):
    from musubi_tuner.training import h3_dense_state

    class Accelerator:
        is_main_process = True

        def __init__(self):
            self.load_hooks, self.save_hooks = [], []

        def unwrap_model(self, model):
            return model

        def register_save_state_pre_hook(self, hook):
            self.save_hooks.append(hook)
            return hook

        def register_load_state_pre_hook(self, hook):
            self.load_hooks.append(hook)
            return hook

        def load_state(self, directory, models):
            for hook in self.load_hooks:
                hook(models, directory)

    def register_dense(accelerator, network, optimizer):
        accelerator.register_load_state_pre_hook(dense_load)
        return SimpleNamespace()

    monkeypatch.setattr(h3_dense_state, "register_dense_state_hooks", register_dense)
    monkeypatch.setattr(MiniMaxH3NetworkTrainer, "_register_hooks_and_resume", lambda self, args, accelerator, network: None)
    accelerator = Accelerator()
    trainer = MiniMaxH3Trainer()
    trainer._dense_optimizer = object()
    network = SimpleNamespace(transformer=model)
    trainer._register_hooks_and_resume(SimpleNamespace(h3_quartet2_ffn=enabled), accelerator, network)
    return accelerator, network


def test_resume_precheck_rejects_mismatched_or_missing_state_before_dense_mutation(tmp_path, monkeypatch):
    source = trainer_install(model_with_blocks(4), 2)
    saved = source.state_dict()
    target = model_with_blocks(4)
    engine = trainer_install(target, 1)
    weight = target.blocks[0].mlp.fc1.weight
    original_weight = weight.detach().clone()
    original_rng = engine.state_dict()
    touched = []

    def dense_load(models, directory):
        touched.append(True)
        with torch.no_grad():
            weight.fill_(9)

    accelerator, network = register_ordered_hooks(monkeypatch, target, dense_load)
    path = tmp_path / "h3_quartet2_rng.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(RuntimeError, match="BF16 tail selection mismatch"):
        accelerator.load_state(tmp_path, [network])
    assert not touched and torch.equal(weight, original_weight) and engine.state_dict() == original_rng
    path.write_text("{", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot read Quartet-II"):
        accelerator.load_state(tmp_path, [network])
    assert not touched and torch.equal(weight, original_weight) and engine.state_dict() == original_rng
    missing = tmp_path / "missing"
    missing.mkdir()
    with pytest.raises(RuntimeError, match="requires h3_quartet2_rng.json"):
        accelerator.load_state(missing, [network])
    assert not touched and torch.equal(weight, original_weight) and engine.state_dict() == original_rng


def test_resume_commits_validated_rng_only_after_successful_dense_load(tmp_path, monkeypatch):
    saved_engine = trainer_install(model_with_blocks(4), 2)
    saved_engine.next_invocation()
    saved = saved_engine.state_dict()
    target = model_with_blocks(4)
    engine = trainer_install(target, 2)
    before = engine.state_dict()
    weight = target.blocks[0].mlp.fc1.weight
    path = tmp_path / "h3_quartet2_rng.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    called = []

    def dense_load(models, directory):
        assert engine.state_dict() == before
        called.append(True)
        with torch.no_grad():
            weight.fill_(3)
        # The later RNG commit must use the prechecked snapshot, not a changed file.
        path.write_text("{", encoding="utf-8")

    accelerator, network = register_ordered_hooks(monkeypatch, target, dense_load)
    accelerator.load_state(tmp_path, [network])
    assert called == [True] and bool((weight == 3).all()) and engine.state_dict() == saved


def test_resume_dense_failure_or_disabled_mismatch_never_commits(tmp_path, monkeypatch):
    saved = trainer_install(model_with_blocks(4), 2).state_dict()
    path = tmp_path / "h3_quartet2_rng.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    target = model_with_blocks(4)
    engine = trainer_install(target, 2)
    before = engine.state_dict()

    def failed_dense(models, directory):
        assert engine.state_dict() == before
        raise RuntimeError("dense restore failed")

    accelerator, network = register_ordered_hooks(monkeypatch, target, failed_dense)
    with pytest.raises(RuntimeError, match="dense restore failed"):
        accelerator.load_state(tmp_path, [network])
    assert engine.state_dict() == before
    touched = []
    plain = model_with_blocks(4)
    disabled, net = register_ordered_hooks(monkeypatch, plain, lambda *args: touched.append(True), enabled=False)
    with pytest.raises(RuntimeError, match="requires --h3_quartet2_ffn"):
        disabled.load_state(tmp_path, [net])
    assert not touched
