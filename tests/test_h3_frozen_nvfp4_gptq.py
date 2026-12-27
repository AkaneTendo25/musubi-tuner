"""Offline calibration and canonical frozen weight loading."""

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from musubi_tuner.minimax_h3 import frozen_nvfp4 as frozen
from musubi_tuner.minimax_h3.frozen_nvfp4_gptq import calibrate_weight
from musubi_tuner.minimax_h3_calibrate_nvfp4 import CaptureTrainer, pack_checkpoint


def test_additive_shift_changes_scale():
    w = torch.zeros(1, 16)
    w[0, :3] = torch.tensor([12, 9, 1])
    gram = torch.eye(16)
    gram[2, 2] = 8
    forward = calibrate_weight(w, gram)
    assert torch.equal(forward, calibrate_weight(w, gram * 7))
    joint = calibrate_weight(w, gram, torch.tensor([2]), lambda_dx=1, normalize_lambda=False)
    a, b = [frozen.decode_weight(p, 1, 16, torch.float32) for p in (forward, joint)]
    assert a[0, :3].tolist() == [12, 8, 1]
    assert b[0, :3].tolist() == [12, 9, 1.5]
    assert [((w - q) @ (gram + 2 * torch.eye(16)) @ (w - q).T).item() for q in (a, b)] == [3, 2.5]


def test_scalar_row_weighting_cancels_across_tiles():
    rng = torch.Generator().manual_seed(7)
    w = torch.randn(4, 160, generator=rng)
    w[:, 0] = 5
    x = torch.randn(180, 160, generator=rng)
    gram = x.T @ x
    # Keep one shared tensor scale for the independent row solves.
    expected = calibrate_weight(w, gram)
    rows = [calibrate_weight(row[None], gram * c) for row, c in zip(w, [0.25, 1, 4, 16])]
    actual = torch.cat([rows[0][:4], *(p[4:84] for p in rows), *(p[84:] for p in rows)])
    assert torch.equal(actual, expected)


def test_correlated_joint_objective():
    rng = torch.Generator().manual_seed(20)
    w = torch.randn(128, 160, generator=rng)
    x = torch.randn(256, 24, generator=rng) @ torch.randn(24, 160, generator=rng)
    gram = x.T @ x
    energy = torch.logspace(-3, 3, len(w))
    shifts = energy / energy.mean() * gram.diagonal().mean()

    def loss(p):
        error = w - frozen.decode_weight(p, *w.shape, torch.float32)
        return (error @ x.T).square().sum() + (error.square().sum(1) * shifts).sum()

    joint = calibrate_weight(w, gram, energy, lambda_dx=1)
    assert loss(joint) < min(
        loss(frozen.pack_weight(w)),
        loss(calibrate_weight(w, gram, gptq=False)),
        loss(calibrate_weight(w, gram, energy, lambda_dx=0)),
    )


def test_degenerate_metrics_and_rne():
    w = torch.zeros(3, 32)
    w[1, :8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6])
    p = calibrate_weight(w, four_over_six=False)
    assert frozen.decode_weight(p, 3, 32, torch.float32)[1, :8].tolist() == [0, 1, 1, 2, 2, 4, 4, 6]
    for gram in (torch.zeros(32, 32), torch.ones(32, 32)):
        p = calibrate_weight(w, gram, torch.zeros(3), damp=0)
        q = frozen.decode_weight(p, 3, 32, torch.float32)
        assert q.isfinite().all() and not q[0].any()
        assert torch.equal(calibrate_weight(w, gram, torch.ones(3)), calibrate_weight(w, gram, torch.ones(3), bins=1))


def test_capture_and_stream(tmp_path, monkeypatch, caplog):
    model = nn.Module()
    block = nn.Module()
    model.blocks = nn.ModuleList([block])
    block.attn, block.mlp = nn.Module(), nn.Module()
    capture = CaptureTrainer()
    capture.directory, capture.step = tmp_path, 0
    capture.seen, capture.completed = set(), set()
    for suffix in frozen.PROJECTIONS:
        parent, name = suffix.split(".")
        layer = nn.Linear(16, 16, bias=False)
        setattr(getattr(block, parent), name, layer)
        handle = layer.register_forward_hook(capture._hook(f"blocks.0.{suffix}.weight"))
        layer(torch.randn(1, 17, 16)).sum().backward()
        handle.remove()
    dense = tmp_path / "dense.safetensors"
    path = tmp_path / "packed.safetensors"
    save_file(model.state_dict(), dense)
    pack_checkpoint(dense, tmp_path, 1, path, device="cpu", blocks=1)
    packed = load_file(path)
    monkeypatch.setattr(frozen, "pack_weight", lambda w: pytest.fail("unexpected RTN"))
    quantizer = frozen.FrozenNvfp4Quantizer(model, path)
    state = quantizer.load_and_quantize([dense], None, placement_fn=lambda key, device: "cpu")
    renamed = tmp_path / "renamed.safetensors"
    dense.rename(renamed)
    assert quantizer.load_and_quantize([renamed], None, placement_fn=lambda key, device: "cpu").keys() == state.keys()
    assert dense.name in caplog.text
    renamed.rename(dense)
    quantizer.prepare(state)
    model.load_state_dict(state, assign=True)
    for key, module in quantizer.modules.items():
        p = packed[key]
        assert p.dtype == torch.uint8 and p.shape == (148,) and torch.equal(p, module.weight)
        x = torch.randn(7, 16, requires_grad=True)
        module(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x) @ frozen.decode_weight(p, 16, 16, x.dtype))
    for bad in (None, p[:-1], p.float(), p.reshape(2, -1)):
        broken = packed.copy()
        del broken[key]
        if bad is not None:
            broken[key] = bad
        other = tmp_path / f"bad-{len(broken)}-{None if bad is None else (bad.dtype, bad.ndim)}.safetensors"
        save_file(broken, other)
        with pytest.raises(ValueError, match="projection keys" if bad is None else "invalid calibrated NVFP4 payload"):
            frozen.FrozenNvfp4Quantizer(model, other).load_and_quantize([dense], None)


@pytest.fixture
def calibrated_model(tmp_path):
    model = nn.Module()
    block = nn.Module()
    model.blocks = nn.ModuleList([block])
    block.attn, block.mlp = nn.Module(), nn.Module()
    for suffix in frozen.PROJECTIONS:
        parent, name = suffix.split(".")
        setattr(getattr(block, parent), name, nn.Linear(16, 16, bias=False))
    path = tmp_path / "packed.safetensors"
    return frozen.FrozenNvfp4Quantizer(model, path), {key: frozen.pack_weight(w) for key, w in model.state_dict().items()}


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), 0.0, -1.0])
def test_invalid_calibrated_scale(calibrated_model, scale):
    quantizer, packed = calibrated_model
    key = next(reversed(packed))
    packed[key][:4].view(torch.float32).fill_(scale)
    save_file(packed, quantizer.calibrated_file)
    with pytest.raises(ValueError, match="invalid calibrated NVFP4 scale") as exc:
        quantizer.load_and_quantize([], None)
    assert key in str(exc.value)


@pytest.mark.parametrize("metadata", [None, {"format": "unknown"}])
def test_invalid_calibrated_metadata(calibrated_model, metadata):
    quantizer, packed = calibrated_model
    save_file(packed, quantizer.calibrated_file, metadata=metadata)
    with pytest.raises(ValueError, match="invalid calibrated NVFP4 metadata format"):
        quantizer.load_and_quantize([], None)


@pytest.mark.parametrize(
    "flag,value", [("--h3_frozen_nvfp4_file", "packed"), ("--h3_overlay_weights", "overlay"), ("--h3_adaln_rank", "0")]
)
def test_calibration_rejects_modified_base(tmp_path, capsys, flag, value):
    from musubi_tuner import minimax_h3_calibrate_nvfp4 as cli

    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "--dit",
                "base",
                "--seed",
                "42",
                "--network_module",
                "networks.lora_minimax_h3",
                "--calibration_dir",
                str(tmp_path / "shards"),
                "--calibration_output",
                str(tmp_path / "packed"),
                flag,
                value,
            ]
        )
    assert exc.value.code == 2 and "use an unmerged dense base" in capsys.readouterr().err


@pytest.mark.parametrize("enabled,base", [(False, None), (True, ["merge"]), (True, None)])
def test_file_guards(tmp_path, enabled, base):
    with pytest.raises(ValueError, match="h3_frozen_nvfp4_file"):
        frozen.validate_calibrated_file(tmp_path / "missing", enabled, base)


@pytest.mark.parametrize("reentrant", [False, True])
def test_checkpoint_capture_once(tmp_path, reentrant):
    from torch.utils.checkpoint import checkpoint

    layer = nn.Linear(16, 8)
    capture = CaptureTrainer()
    capture.directory, capture.step = tmp_path, 0
    capture.seen, capture.completed = set(), set()
    layer.register_forward_hook(capture._hook("proj"))
    x = torch.randn(1, 21, 16, requires_grad=True)
    y = checkpoint(layer, x, use_reentrant=reentrant)
    y.square().sum().backward()
    assert capture.completed == {"proj"}
    torch.testing.assert_close(load_file(tmp_path / "0.proj.x")["x"], x[0])
    torch.testing.assert_close(load_file(tmp_path / "0.proj.g")["energy"], 4 * y[0].square().sum(0))


def test_normalized_shift_is_scale_invariant():
    rng = torch.Generator().manual_seed(7)
    w = torch.randn(16, 48, generator=rng)
    x = torch.randn(17, 48, generator=rng)
    energy = torch.arange(16).float()
    gram = x.T @ x
    assert torch.equal(calibrate_weight(w, gram, energy), calibrate_weight(w, 4 * gram, energy / 16))


def test_cli_calibration_flags(tmp_path, monkeypatch):
    from musubi_tuner import minimax_h3_calibrate_nvfp4 as cli

    checkpoint = tmp_path / "base.safetensors"
    checkpoint.touch()
    output = tmp_path / "packed.safetensors"
    seen = {}

    def capture(self, args):
        assert args.max_train_steps == 2 and self.skip_optimizer_step()
        assert not self.should_save_final_checkpoint(args)
        seen["captured"] = True

    def pack(source, directory, batches, path, **options):
        assert source == checkpoint and path == output and directory.is_dir() and batches == 2
        seen.update(options)

    monkeypatch.setattr(cli.CaptureTrainer, "train", capture)
    monkeypatch.setattr(cli, "pack_checkpoint", pack)
    cli.main(
        [
            "--dit",
            str(checkpoint),
            "--seed",
            "42",
            "--network_module",
            "networks.lora_minimax_h3",
            "--calibration_dir",
            str(tmp_path / "shards"),
            "--calibration_output",
            str(output),
        ]
    )
    assert seen == dict(captured=True, bins=8, lambda_dx=0.3, normalize_lambda=True, four_over_six=True)
