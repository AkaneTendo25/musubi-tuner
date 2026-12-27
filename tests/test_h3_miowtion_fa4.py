"""Exercise Miowtion dispatch without requiring the optional CUDA runtime."""

import builtins
import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from musubi_tuner.minimax_h3 import block_sparse_attention as sparse
from musubi_tuner.minimax_h3 import miowtion_fa4_backend as backend
from musubi_tuner.minimax_h3.miowtion_predictor import MiowtionHeadGroup, MiowtionTileLayout, MiowtionTileShape
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser


def test_backend_choices():
    assert backend.normalize_miowtion_backend(None) == "flex"
    for name in ("flex", "auto", "fa4"):
        assert backend.normalize_miowtion_backend(name) == name
    for name in ("", "other"):
        with pytest.raises(ValueError):
            backend.normalize_miowtion_backend(name)
    parser = create_parser()
    assert parser.parse_args(["--sdpa"]).h3_miowtion_backend == "flex"
    with pytest.raises(SystemExit):
        parser.parse_args(["--sdpa", "--h3_miowtion_backend", "other"])


@pytest.mark.parametrize("name", ["auto", "fa4"])
def test_backend_validation(name):
    options = ["--sdpa", "--h3_miowtion_backend", name]
    parser = create_parser()
    trainer = MiniMaxH3NetworkTrainer()
    with pytest.raises(ValueError, match="--h3_miowtion_backend requires --h3_miowtion_predictor"):
        trainer.handle_model_specific_args(parser.parse_args(options))
    args = parser.parse_args(options + ["--h3_miowtion_predictor", "model.pt", "--h3_block_sparse_kv_fraction", "0.5"])
    trainer.handle_model_specific_args(args)
    with pytest.raises(ValueError, match="dense FFT"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args)
    if name == "fa4":
        with pytest.raises(RuntimeError, match="requires CUDA"):
            trainer.on_transformer_loaded(args, SimpleNamespace(device=torch.device("cpu")), Mock())


def test_model_propagation(monkeypatch):
    monkeypatch.setattr(sparse, "prepare_flex_attention", Mock())
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=4,
        attention_head_dim=32,
        hidden_size=32,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        text_dim=12,
        freq_dim=8,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    )
    model = MiniMaxH3Transformer(config)
    bundle = SimpleNamespace(num_layers=2, num_heads=4, head_dim=32)
    for name in ("fa4", "auto", "flex"):
        model.set_miowtion_sparse_attention(bundle, start_block=1, backend=name)
        assert model.miowtion_backend == name
        assert model.miowtion_modules
        for module in model.miowtion_modules:
            assert module.miowtion_backend == name
            assert module.miowtion_layer_index == 1
    with pytest.raises(ValueError):
        model.set_miowtion_sparse_attention(bundle, backend="invalid")


@pytest.mark.parametrize("error", [ImportError, RuntimeError, OSError])
def test_optional_runtime_errors(monkeypatch, error):
    loader = Mock(side_effect=error("missing runtime"))
    monkeypatch.setattr(backend, "import_module", loader)
    assert not backend.miowtion_fa4_available(torch.device("cpu"))[0]
    loader.assert_not_called()
    device = torch.device("cuda")
    ok, reason = backend.miowtion_fa4_available(device)
    assert not ok and "missing runtime" in reason
    loader.side_effect = None
    loader.return_value.available.side_effect = error("initialization error")
    ok, reason = backend.miowtion_fa4_available(device)
    assert not ok and "initialization error" in reason


@pytest.fixture
def runtime(monkeypatch):
    fa4 = Mock()
    fa4.available.return_value = True
    monkeypatch.setitem(sys.modules, "miowtion.kernels.fa4", fa4)
    return fa4


@pytest.fixture
def lazy_attention(monkeypatch):
    spec = importlib.util.find_spec("musubi_tuner.modules.attention")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.delitem(sys.modules, "flash_attn.cute", raising=False)
    with monkeypatch.context() as guard:
        imports = Mock(wraps=builtins.__import__)
        guard.setattr(builtins, "__import__", imports)
        spec.loader.exec_module(module)
    assert all(call.args[0] != "flash_attn.cute" for call in imports.call_args_list)
    assert "flash_attn.cute" not in sys.modules
    return module


def test_lazy_flash4_prefers_miowtion(lazy_attention, runtime, monkeypatch):
    runtime.interface.return_value = SimpleNamespace(flash_attn_func=Mock())
    assert lazy_attention.flash_attn_4_func is runtime.interface.return_value.flash_attn_func
    runtime.interface.assert_called_once_with()
    override = Mock(side_effect=lambda q, k, v: q)
    monkeypatch.setattr(lazy_attention, "flash_attn_4_func", override)
    q = torch.randn(1, 4, 2, 8, dtype=torch.float16)
    lazy_attention.attention(q, q, q, attn_params=lazy_attention.AttentionParams(attn_mode="flash4"))
    override.assert_called_once()


def test_lazy_flash4_keeps_patched_callable(lazy_attention, runtime, monkeypatch):
    patched = Mock()

    def interface():
        monkeypatch.setitem(sys.modules, "flash_attn.cute", SimpleNamespace(flash_attn_func=Mock()))
        return SimpleNamespace(flash_attn_func=patched)

    runtime.interface.side_effect = interface
    assert lazy_attention.flash_attn_4_func is patched
    assert lazy_attention.flash_attn_4_func is patched
    assert "flash_attn_4_func" not in vars(lazy_attention)
    runtime.interface.assert_called_once_with()


def test_lazy_flash4_missing_library(lazy_attention, monkeypatch):
    monkeypatch.setitem(sys.modules, "miowtion.kernels.fa4", None)
    original_import = builtins.__import__
    attempts = []

    def fake_import(name, *args, **kwargs):
        if name == "flash_attn.cute":
            attempts.append(name)
            raise OSError("missing library")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert lazy_attention.flash_attn_4_func is None
    assert lazy_attention.flash_attn_4_func is None
    assert len(attempts) == 1


def test_lazy_flash4_without_miowtion(lazy_attention, monkeypatch):
    monkeypatch.setitem(sys.modules, "miowtion.kernels.fa4", None)
    cute = SimpleNamespace(flash_attn_func=Mock())
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "flash_attn.cute":
            return cute
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert lazy_attention.flash_attn_4_func is cute.flash_attn_func


def test_unavailable_reason(runtime):
    device = torch.device("cuda:1")
    runtime.available.return_value = False
    runtime.unavailable_reason.return_value = "unsupported architecture"
    assert backend.miowtion_fa4_available(device) == (False, "unsupported architecture")
    runtime.unavailable_reason.assert_called_once_with(device)
    runtime.unavailable_reason.side_effect = RuntimeError("diagnostic failed")
    assert "unavailable" in backend.miowtion_fa4_available(device)[1]


def _inputs(batch=1, dtype=torch.float16):
    # Reversed rows, a partial tile and an empty tile expose incorrect padding or restoration.
    rows = 130
    slots = torch.arange(rows).flip(0)
    valid = torch.arange(384) < rows
    layout = MiowtionTileLayout(
        torch.cat((slots, torch.zeros(384 - rows, dtype=torch.long))),
        slots,
        torch.tensor([128, 2, 0]),
        valid,
        torch.tensor([True, False, False]),
        2,
        3,
        rows,
    )
    group = MiowtionHeadGroup(MiowtionTileShape(1, 8, 16), torch.tensor([1, 0]))
    plan = SimpleNamespace(
        rows=rows, head_shape=((0, 0),), target_start=0, head_groups=lambda *_: (group,), layout=lambda *_: layout
    )
    predictor = SimpleNamespace(layers=[lambda q, k, heads: q @ k.transpose(-2, -1)])
    bundle = SimpleNamespace(num_heads=2, head_dim=4, num_layers=1, keep_fraction=0.5, predictor=predictor)
    qkv = tuple(torch.randn(batch, 2, rows, 4, dtype=dtype, requires_grad=True) for _ in range(3))
    return qkv, dict(bundle=bundle, plan=plan, layer_index=0), layout


@torch.no_grad()
def test_auto_cpu_flex_matches_dense(monkeypatch):
    qkv, kwargs, _ = _inputs(dtype=torch.float32)
    monkeypatch.setattr(sparse, "_compiled_flex", lambda _: sparse.flex_attention)
    actual = sparse.miowtion_block_sparse_attention(*qkv, **kwargs, keep_fraction=1.0, backend="auto")
    torch.testing.assert_close(actual, torch.nn.functional.scaled_dot_product_attention(*qkv))


def _simulate_cuda(monkeypatch):
    # Keep all storage and indexing on CPU while probing the runtime with a CUDA device.
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(sparse, "miowtion_fa4_available", lambda _: backend.miowtion_fa4_available(torch.device("cuda")))


@pytest.mark.parametrize("batch,dtype", [(1, torch.float16), (2, torch.bfloat16)])
@pytest.mark.parametrize("name", ["auto", "fa4"])
def test_fa4_batch_layout(monkeypatch, runtime, batch, dtype, name):
    _simulate_cuda(monkeypatch)
    qkv, kwargs, layout = _inputs(batch, dtype)
    monkeypatch.setattr(sparse.BlockMask, "from_kv_blocks", Mock(side_effect=AssertionError))
    keep = torch.eye(3, dtype=torch.bool).expand(batch, 2, 3, 3).clone()
    keep[-1, 1, 0, 1] = True
    monkeypatch.setattr(sparse, "_miowtion_keep", lambda *_: keep)
    runtime.block_sparse_attention.side_effect = lambda q, k, v, *_: q + k + v
    result = sparse.miowtion_block_sparse_attention(*qkv, **kwargs, backend=name)
    torch.testing.assert_close(result, sum(qkv))
    result.sum().backward()
    for tensor in qkv:
        torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))
    runtime.available.assert_called_once_with(torch.device("cuda"))
    assert runtime.block_sparse_attention.call_count == batch
    for b, call in enumerate(runtime.block_sparse_attention.call_args_list):
        q, k, v, mask, actual = call.args
        for tensor, source in zip((q, k, v), qkv):
            assert tensor.shape == (384, 2, 4) and tensor.is_contiguous()
            torch.testing.assert_close(tensor[:130], source[b].flip((0, 1)).transpose(0, 1))
            assert not tensor[130:].count_nonzero()
        assert torch.equal(mask, keep[b])
        assert actual.n_tiles == layout.n_tiles
        assert actual.slot_valid.dtype == torch.int32
        assert torch.equal(actual.slot_valid, layout.slot_valid.int())
        assert torch.equal(actual.kv_ok, layout.valid_count > 0)
        assert torch.equal(actual.full_tile, layout.full_tile)


@pytest.mark.parametrize("case", ["flex", "cpu", "fp32", "key_fp32", "value_fp32", "unavailable"])
def test_flex_and_strict_dispatch(monkeypatch, runtime, case):
    if case != "cpu":
        _simulate_cuda(monkeypatch)
    runtime.available.return_value = case != "unavailable"
    qkv, kwargs, _ = _inputs(dtype=torch.float32 if case == "fp32" else torch.float16)
    if case == "key_fp32":
        qkv = (qkv[0], qkv[1].float(), qkv[2])
    elif case == "value_fp32":
        qkv = (qkv[0], qkv[1], qkv[2].float())
    flex = Mock(side_effect=lambda q, k, v, **kw: q)
    monkeypatch.setattr(sparse, "_compiled_flex", lambda _: flex)
    result = sparse.miowtion_block_sparse_attention(*qkv, **kwargs, backend="flex" if case == "flex" else "auto")
    torch.testing.assert_close(result, qkv[0])
    if case != "flex":
        reason = "float16" if case.endswith("fp32") else {"cpu": "CUDA", "unavailable": "unavailable"}[case]
        with pytest.raises(RuntimeError, match=reason):
            sparse.miowtion_block_sparse_attention(*qkv, **kwargs, backend="fa4")
    if case != "unavailable":
        runtime.available.assert_not_called()
    runtime.block_sparse_attention.assert_not_called()
    flex.assert_called_once()
