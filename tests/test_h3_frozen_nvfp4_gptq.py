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
    assert seen == dict(
        captured=True,
        bins=8,
        lambda_dx=0.3,
        normalize_lambda=True,
        four_over_six=True,
        scale_search="default",
        av_gram_lambda=0.0,
        av_dx_floor=0.0,
    )

    seen.clear()
    output = tmp_path / "packed_av.safetensors"
    cli.main(
        [
            "--dit",
            str(checkpoint),
            "--seed",
            "42",
            "--network_module",
            "networks.lora_minimax_h3",
            "--calibration_dir",
            str(tmp_path / "shards_av"),
            "--calibration_output",
            str(output),
            "--av_gram_lambda",
            "0.35",
            "--av_dx_floor",
            "0.25",
            "--scale_search",
            "fp8_pm1",
        ]
    )
    assert seen == dict(
        captured=True,
        bins=8,
        lambda_dx=0.3,
        normalize_lambda=True,
        four_over_six=True,
        scale_search="fp8_pm1",
        av_gram_lambda=0.35,
        av_dx_floor=0.25,
    )


def test_calibration_rejects_chunked_ffn_and_bad_av_flags(tmp_path, capsys):
    from musubi_tuner import minimax_h3_calibrate_nvfp4 as cli

    base_argv = [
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
    ]
    with pytest.raises(SystemExit) as exc:
        cli.main([*base_argv, "--h3_swiglu_chunk_rows", "128"])
    assert exc.value.code == 2 and "chunked FFN" in capsys.readouterr().err

    for bad_args in (["--av_gram_lambda", "-0.1"], ["--av_dx_floor", "1.0"], ["--av_dx_floor", "-0.1"]):
        with pytest.raises(SystemExit) as exc:
            cli.main([*base_argv, *bad_args])
        assert exc.value.code == 2


def test_capture_token_tags_modality_split_and_chunk_guard(tmp_path):
    from musubi_tuner.minimax_h3.model import MiniMaxH3TokenTag

    layer = nn.Linear(16, 8, bias=False)
    capture = CaptureTrainer()
    capture.directory, capture.step = tmp_path, 0
    capture.seen, capture.completed = set(), set()
    tags = torch.tensor(
        [int(MiniMaxH3TokenTag.VIDEO)] * 6 + [int(MiniMaxH3TokenTag.TEXT)] * 2 + [int(MiniMaxH3TokenTag.AUDIO)] * 3 + [-1],
        dtype=torch.long,
    )
    capture._capture_token_tags(None, (), {"token_tags": tags})
    assert torch.equal(load_file(tmp_path / "0.token_tags")["token_tags"], tags.to(torch.int8))

    handle = layer.register_forward_hook(capture._hook("proj"))
    x = torch.randn(1, 12, 16, requires_grad=True)
    y = layer(x)
    grad = torch.randn_like(y)
    y.backward(grad)
    handle.remove()

    g_shard = load_file(tmp_path / "0.proj.g")
    g_flat = grad[0].float().square()
    torch.testing.assert_close(g_shard["energy_non_audio"], g_flat[:8].sum(0))
    torch.testing.assert_close(g_shard["energy_audio"], g_flat[8:11].sum(0))
    torch.testing.assert_close(g_shard["energy"], g_flat.sum(0))

    # Mismatched row count (as produced by chunked FFN) must fail loudly instead of silently dropping chunks.
    capture.seen, capture.completed = set(), set()
    handle = layer.register_forward_hook(capture._hook("proj"))
    with pytest.raises(ValueError, match="token count mismatch"):
        layer(torch.randn(1, 6, 16, requires_grad=True))
    handle.remove()


def test_av_gram_balance_and_e_floor_statistics(tmp_path):
    from musubi_tuner.minimax_h3.model import MiniMaxH3TokenTag
    from musubi_tuner.minimax_h3_calibrate_nvfp4 import statistics

    rng = torch.Generator().manual_seed(31)
    n_vid, n_aud, k, n = 40, 2, 16, 8
    tags = torch.tensor([int(MiniMaxH3TokenTag.VIDEO)] * n_vid + [int(MiniMaxH3TokenTag.AUDIO)] * n_aud, dtype=torch.int8)
    x = torch.randn(n_vid + n_aud, k, generator=rng)
    e_na_starved = torch.full((n,), 99.0)
    e_a_starved = torch.full((n,), 1.0)
    save_file({"token_tags": tags}, tmp_path / "0.token_tags")
    save_file({"x": x}, tmp_path / "0.starved.x")
    save_file(
        {"energy": e_na_starved + e_a_starved, "energy_non_audio": e_na_starved, "energy_audio": e_a_starved},
        tmp_path / "0.starved.g",
    )

    gram_av, energy_floor = statistics(tmp_path, "starved", 1, "cpu", av_gram_lambda=0.35, av_dx_floor=0.25)
    # Trace of trace-normalized mix equals K exactly.
    torch.testing.assert_close(gram_av.diagonal().sum(), torch.tensor(float(k)))
    # Audio energy share is lifted from 1% to 25% -> sum_a_boosted = sum_na / 3 = 33 per channel.
    torch.testing.assert_close(energy_floor, torch.full((n,), 99.0 + 33.0))

    # Naturally audio-rich layer (70% >= 25%) must remain untouched by av_dx_floor.
    e_na_rich = torch.full((n,), 30.0)
    e_a_rich = torch.full((n,), 70.0)
    save_file({"x": x}, tmp_path / "0.rich.x")
    save_file(
        {"energy": e_na_rich + e_a_rich, "energy_non_audio": e_na_rich, "energy_audio": e_a_rich},
        tmp_path / "0.rich.g",
    )
    _, energy_rich = statistics(tmp_path, "rich", 1, "cpu", av_gram_lambda=0.35, av_dx_floor=0.25)
    torch.testing.assert_close(energy_rich, e_na_rich + e_a_rich)

    # Video-only batch (0 audio tokens) degrades gracefully without NaN/Inf.
    save_file({"token_tags": torch.zeros(n_vid + n_aud, dtype=torch.int8)}, tmp_path / "0.token_tags")
    save_file(
        {"energy": e_na_rich.clone(), "energy_non_audio": e_na_rich, "energy_audio": torch.zeros(n)},
        tmp_path / "0.rich.g",
    )
    gram_vo, energy_vo = statistics(tmp_path, "rich", 1, "cpu", av_gram_lambda=0.35, av_dx_floor=0.25)
    assert gram_vo.isfinite().all() and energy_vo.isfinite().all()
    torch.testing.assert_close(gram_vo, x.T @ x)

    # Flag independence and legacy backward compatibility with a non-zero padding row (tag == -1).
    pad_tags = torch.cat([tags, torch.tensor([-1], dtype=torch.int8)])
    pad_row = torch.full((1, k), 3.0)
    x_pad = torch.cat([x, pad_row], dim=0)
    e_pad = torch.full((n,), 50.0)
    e_all = e_na_starved + e_a_starved + e_pad
    save_file({"token_tags": pad_tags}, tmp_path / "0.token_tags")
    save_file({"x": x_pad}, tmp_path / "0.pad.x")
    save_file(
        {"energy": e_all, "energy_non_audio": e_na_starved, "energy_audio": e_a_starved},
        tmp_path / "0.pad.g",
    )
    gram_leg, energy_leg = statistics(tmp_path, "pad", 1, "cpu", av_gram_lambda=0.0, av_dx_floor=0.0)
    torch.testing.assert_close(gram_leg, x_pad.T @ x_pad)
    torch.testing.assert_close(energy_leg, e_all)

    gram_dx_only, energy_dx_only = statistics(tmp_path, "pad", 1, "cpu", av_gram_lambda=0.0, av_dx_floor=0.25)
    torch.testing.assert_close(gram_dx_only, x_pad.T @ x_pad)
    torch.testing.assert_close(energy_dx_only, torch.full((n,), 99.0 + 33.0))

    gram_av_only, energy_av_only = statistics(tmp_path, "pad", 1, "cpu", av_gram_lambda=0.35, av_dx_floor=0.0)
    torch.testing.assert_close(gram_av_only, gram_av)
    torch.testing.assert_close(energy_av_only, e_all)

    # Overflow-safe scaling when audio energy is tiny compared to non-audio energy.
    e_na_huge = torch.full((n,), 1e10)
    e_a_tiny = torch.zeros(n)
    e_a_tiny[0] = 1e-35
    save_file({"x": x}, tmp_path / "0.extreme.x")
    save_file(
        {"energy": e_na_huge + e_a_tiny, "energy_non_audio": e_na_huge, "energy_audio": e_a_tiny},
        tmp_path / "0.extreme.g",
    )
    _, energy_ext = statistics(tmp_path, "extreme", 1, "cpu", av_gram_lambda=0.0, av_dx_floor=0.25)
    assert energy_ext.isfinite().all()
    expected_boost = float(e_na_huge.sum().item()) / 3.0
    torch.testing.assert_close(energy_ext[0], torch.tensor(1e10 + expected_boost, dtype=torch.float32), rtol=1e-5, atol=0.0)
    torch.testing.assert_close(energy_ext[1:], e_na_huge[1:])


def test_fp8_pm1_scale_search_and_fp64_fallback(monkeypatch):
    from musubi_tuner.minimax_h3 import frozen_nvfp4_gptq as gptq

    rng = torch.Generator().manual_seed(99)
    w = torch.randn(64, 128, generator=rng)
    w[0].zero_()
    x = torch.randn(192, 32, generator=rng) @ torch.randn(32, 128, generator=rng)
    gram = x.T @ x
    energy = torch.logspace(-2, 2, len(w))
    shifts = energy / energy.mean() * gram.diagonal().mean() * 0.3

    def loss(p):
        err = w - frozen.decode_weight(p, *w.shape, torch.float32)
        return (err @ x.T).square().sum() + (err.square().sum(1) * shifts).sum()

    p_def = calibrate_weight(w, gram, energy, lambda_dx=0.3, scale_search="default")
    p_pm1 = calibrate_weight(w, gram, energy, lambda_dx=0.3, scale_search="fp8_pm1")
    q_pm1 = frozen.decode_weight(p_pm1, *w.shape, torch.float32)
    assert q_pm1.isfinite().all() and not q_pm1[0].any()
    assert loss(p_pm1) < loss(p_def)

    # Verify _factor falls back to FP64 when FP32 Cholesky fails.
    orig = gptq._factor_dtype
    calls = []

    def _force_fp64(g, s, d, dtype):
        calls.append(dtype)
        if dtype == torch.float32:
            return None
        return orig(g, s, d, dtype)

    monkeypatch.setattr(gptq, "_factor_dtype", _force_fp64)
    upper = gptq._factor(torch.eye(16), torch.tensor(0.0), 0.01)
    assert calls == [torch.float32, torch.float64]
    assert upper.dtype == torch.float32 and upper.isfinite().all()
