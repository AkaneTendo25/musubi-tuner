import copy
import hashlib
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from transformers import Adafactor

from musubi_tuner.minimax_h3.quartet2_ffn import Quartet2Backend, Quartet2Engine, _initial_transition_state
from musubi_tuner.minimax_h3_train import MiniMaxH3FullFinetuneModule, MiniMaxH3Trainer, create_parser
from musubi_tuner.training.h3_dense_state import INCOMPLETE, MANIFEST, install_adafactor_state_restore
from musubi_tuner.utils.train_utils import save_resume_metadata

RNG = "h3_quartet2_rng.json"
ENABLE = "bf16_to_quartet2"
DISABLE = "quartet2_to_bf16"


def engine(tails=(0, 0)):
    backend = Quartet2Backend(None, "four_six", torch.eye(128, dtype=torch.bfloat16), torch.device("cpu"), False)
    result = Quartet2Engine(backend)
    result._bf16_tail_blocks, result._mxfp8_tail_blocks = tails
    if any(tails):
        result._main_block_count = 8
    return result


def setup(enabled, transition=None, *, seed=17, tails=(0, 0), lr=0.9, mxfp8="off", num_blocks=None):
    acc = Accelerator(cpu=True)
    model = MiniMaxH3FullFinetuneModule(torch.nn.Linear(4, 3, dtype=torch.bfloat16))
    if num_blocks is not None:
        model.transformer.blocks = [object() for _ in range(num_blocks)]
    q = engine(tails) if enabled else None
    model.transformer._quartet2_engine = q
    raw = Adafactor(model.parameters(), lr=lr, relative_step=False, scale_parameter=False)
    install_adafactor_state_restore(raw)
    model, opt = acc.prepare(model, raw)
    scheduler = acc.prepare(torch.optim.lr_scheduler.ExponentialLR(raw, gamma=0.8))
    trainer = MiniMaxH3Trainer()
    trainer._dense_optimizer = opt
    args = SimpleNamespace(
        h3_quartet2_ffn=enabled,
        h3_resume_precision_transition=transition,
        h3_attention_mxfp8=mxfp8,
        seed=seed,
        resume=None,
    )
    trainer._register_hooks_and_resume(args, acc, model)
    return SimpleNamespace(acc=acc, model=model, opt=opt, scheduler=scheduler, q=q, trainer=trainer)


def snapshot(run):
    return copy.deepcopy((run.model.state_dict(), run.opt.state_dict(), run.scheduler.state_dict()))


def files(path):
    return {f.name: (f.stat().st_mtime_ns, f.read_bytes()) for f in path.iterdir()}


def save_source(path, enabled):
    run = setup(enabled, lr=0.01)
    run.model(torch.randn(2, 4, dtype=torch.bfloat16)).float().square().mean().backward()
    run.opt.step()
    run.scheduler.step()
    assert "exp_avg_sq_row" in run.opt.state_dict()["state"][0]
    if enabled:
        run.q.next_invocation()
    run.acc.save_state(str(path))
    save_resume_metadata(str(path), 12, 2, 1)
    return snapshot(run)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("enabled", [False, True])
def test_transition_roundtrip(tmp_path, enabled):
    source, target = tmp_path / "source", tmp_path / "target"
    expected = save_source(source, not enabled)
    original = files(source)
    rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    sequences = []
    for tails in [(0, 0), (1, 0), (1, 2)] if enabled else [(0, 0)]:
        run = setup(enabled, ENABLE if enabled else DISABLE, tails=tails)
        random.random()
        np.random.rand()
        args = SimpleNamespace(resume=str(source), resume_from_huggingface=False)
        assert run.trainer.resume_from_local_or_hf_if_specified(run.acc, args) == 12
        torch.testing.assert_close(snapshot(run), expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), rng[0])
        assert random.getstate() == rng[1]
        np.testing.assert_equal(np.random.get_state(), rng[2])
        with pytest.raises(RuntimeError, match="precheck"):
            run.trainer._quartet2_resume_precheck.consume(run.q, source)
        if enabled:
            state = run.q.state_dict()
            assert state["next_invocation"] == 0
            assert state["root_seed"] == int.from_bytes(hashlib.sha256(b"h3-quartet2:17:12").digest()[:8], "little")
            sequences.append([run.q.seeds_for((run.q.next_invocation(), 0, 0), 0) for _ in range(3)])
        else:
            target.mkdir()
            (target / RNG).write_bytes((source / RNG).read_bytes())
        run.acc.save_state(str(target))
        assert read(target / MANIFEST)["quartet2_enabled"] is enabled
        assert (target / RNG).exists() is enabled
        fresh = setup(enabled, tails=tails)
        fresh.acc.load_state(str(target))
        torch.testing.assert_close(snapshot(fresh), expected, rtol=0, atol=0)
        if enabled:
            assert fresh.q.state_dict() == run.q.state_dict()
        assert files(source) == original
    if enabled:
        assert sequences[0] == sequences[1] == sequences[2]


def test_seed_fallbacks(tmp_path):
    q = engine()
    for step in (0, 7):
        if step:
            torch.save({"last_epoch": step}, tmp_path / "scheduler.bin")
        state = _initial_transition_state(q, tmp_path, None)
        assert state["root_seed"] == int.from_bytes(hashlib.sha256(f"h3-quartet2:0:{step}".encode()).digest()[:8], "little")
        assert state == _initial_transition_state(q, tmp_path, 0)


def reject(run, source):
    before = snapshot(run)
    original = files(source)
    with pytest.raises((ValueError, RuntimeError)):
        run.acc.load_state(str(source))
    torch.testing.assert_close(snapshot(run), before, rtol=0, atol=0)
    assert files(source) == original


@pytest.mark.parametrize("enabled", [False, True])
def test_default_strict_and_manifest_mismatch(tmp_path, enabled):
    save_source(tmp_path, enabled)
    reject(setup(not enabled), tmp_path)
    write(tmp_path / MANIFEST, dict(read(tmp_path / MANIFEST), quartet2_enabled=not enabled))
    reject(setup(enabled), tmp_path)
    reject(setup(not enabled, DISABLE if enabled else ENABLE), tmp_path)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("case", ["missing", "corrupt", "incomplete", "version", "mode", "sidecar", "optimizer"])
def test_invalid_source(tmp_path, enabled, case):
    save_source(tmp_path, enabled)
    manifest = tmp_path / MANIFEST
    if case == "missing":
        manifest.unlink()
    elif case == "corrupt":
        manifest.write_text("{", encoding="utf-8")
    elif case == "incomplete":
        (tmp_path / INCOMPLETE).touch()
    elif case == "optimizer":
        (tmp_path / "optimizer.bin").unlink()
    elif case == "version":
        write(manifest, dict(read(manifest), format_version=True))
    elif case == "mode":
        write(manifest, dict(read(manifest), quartet2_enabled=int(enabled)))
    elif enabled:
        (tmp_path / RNG).unlink()
    else:
        write(tmp_path / RNG, engine().state_dict())
    reject(setup(not enabled, DISABLE if enabled else ENABLE), tmp_path)


@pytest.mark.parametrize(
    "patch",
    [
        None,
        [],
        {"version": 0},
        {"root": "bad"},
        {"root_seed": True},
        {"next_invocation": -1},
        {"backward": "bad"},
        {"bf16_tail_blocks": 1},
        {"version": 4, "bf16_tail_blocks": 1, "mxfp8_tail_blocks": 2, "main_block_count": 3},
    ],
)
def test_invalid_rng(tmp_path, patch):
    save_source(tmp_path, True)
    path = tmp_path / RNG
    if patch is None:
        path.write_text("{", encoding="utf-8")
    else:
        write(path, dict(read(path), **patch) if isinstance(patch, dict) else patch)
    reject(setup(False, DISABLE), tmp_path)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("parent", [False, True])
def test_legacy_config(tmp_path, enabled, parent):
    source = tmp_path / "state"
    expected = save_source(source, enabled)
    manifest = read(source / MANIFEST)
    del manifest["quartet2_enabled"]
    write(source / MANIFEST, manifest)
    config = (tmp_path if parent else source) / "effective_config.json"
    transition = DISABLE if enabled else ENABLE
    for declared in (None, enabled, not enabled):
        run = setup(not enabled, transition)
        if declared is not None:
            write(config, {"h3_quartet2_ffn": declared})
        if declared is not None and declared != enabled:
            reject(run, source)
        else:
            run.acc.load_state(str(source))
            torch.testing.assert_close(snapshot(run), expected, rtol=0, atol=0)


@pytest.mark.parametrize("direction", [ENABLE, DISABLE])
def test_cli_metadata(tmp_path, direction):
    parser = create_parser()
    trainer = MiniMaxH3Trainer()
    assert "ss_h3_resume_precision_transition" not in trainer.extra_metadata(parser.parse_args(["--sdpa"]))
    argv = ["--sdpa", "--resume", str(tmp_path), "--h3_resume_precision_transition", direction]
    if direction == ENABLE:
        argv.extend(["--h3_quartet2_ffn", "--full_bf16", "--mixed_precision", "bf16"])
    args = parser.parse_args(argv)
    trainer._validate_full_finetune_args(args)
    assert trainer.extra_metadata(args)["ss_h3_resume_precision_transition"] == direction


@pytest.mark.parametrize("case", ["missing", "absent", "file", "remote", "shard", "enable", "disable"])
def test_cli_validation(tmp_path, case):
    action = create_parser()._option_string_actions["--h3_resume_precision_transition"]
    assert action.default is None and tuple(action.choices) == (ENABLE, DISABLE)
    args = SimpleNamespace(resume=str(tmp_path), h3_resume_precision_transition=ENABLE, h3_quartet2_ffn=True)
    if case == "missing":
        args.resume = None
    elif case in ("absent", "file"):
        path = tmp_path / "invalid"
        if case == "file":
            path.touch()
        args.resume = str(path)
    elif case == "remote":
        args.resume_from_huggingface = True
    elif case == "shard":
        args.resume_as_new_shard = True
    elif case == "enable":
        args.h3_quartet2_ffn = False
    else:
        args.h3_resume_precision_transition = DISABLE
    with pytest.raises(ValueError, match="h3_resume_precision_transition"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("case", ["incomplete_manifest", "corrupt_manifest", "sidecar_mismatch"])
def test_state_manifest_integrity(tmp_path, enabled, case):
    from musubi_tuner.utils.state_files import STATE_MANIFEST_NAME

    save_source(tmp_path, enabled)
    manifest_path = tmp_path / STATE_MANIFEST_NAME
    all_files = sorted(f.name for f in tmp_path.iterdir() if f.is_file())
    if case == "incomplete_manifest":
        write(manifest_path, {"complete": False, "files": all_files})
    elif case == "corrupt_manifest":
        manifest_path.write_text("{", encoding="utf-8")
    else:
        listed = [name for name in all_files if name != RNG] if enabled else [*all_files, RNG]
        write(manifest_path, {"complete": True, "files": listed})
    reject(setup(not enabled, DISABLE if enabled else ENABLE), tmp_path)


@pytest.mark.parametrize("bad_sidecar", [None, "{", {"version": True, "root": 1, "counter": 0}])
def test_mxfp8_dw_precheck_no_mutation_and_disabled_cleanup(tmp_path, bad_sidecar):
    from musubi_tuner.minimax_h3.mxfp8_attention import _DW_RNG_STATE_FILE

    source = tmp_path / "source"
    save_source(source, False)
    sidecar = source / _DW_RNG_STATE_FILE
    if bad_sidecar == "{":
        sidecar.write_text("{", encoding="utf-8")
    elif isinstance(bad_sidecar, dict):
        write(sidecar, bad_sidecar)
    run = setup(True, ENABLE, mxfp8="forward_dx_dw")
    before_q = copy.deepcopy(run.q.state_dict())
    reject(run, source)
    assert run.q.state_dict() == before_q

    target = tmp_path / "target"
    target.mkdir()
    stale = target / _DW_RNG_STATE_FILE
    write(stale, {"version": 1, "root": 7, "counter": 2})
    bf16_run = setup(False, mxfp8="off")
    bf16_run.acc.save_state(str(target))
    assert not stale.exists()


def test_quartet2_to_bf16_main_block_count_mismatch(tmp_path):
    source = tmp_path / "source"
    run = setup(True, tails=(2, 1), lr=0.01)
    run.model(torch.randn(2, 4, dtype=torch.bfloat16)).float().square().mean().backward()
    run.opt.step()
    run.scheduler.step()
    run.acc.save_state(str(source))
    save_resume_metadata(str(source), 12, 2, 1)
    reject(setup(False, DISABLE, num_blocks=10), source)
    ok_run = setup(False, DISABLE, num_blocks=8)
    ok_run.acc.load_state(str(source))


def test_resume_step_metadata_and_strict_pre_load_order(tmp_path):
    source = tmp_path / "source"
    save_source(source, False)
    run = setup(True, ENABLE)
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--resume",
            str(source),
            "--resume_lr_policy",
            "override_lr",
            "--h3_quartet2_ffn",
            "--full_bf16",
            "--mixed_precision",
            "bf16",
            "--h3_resume_precision_transition",
            ENABLE,
        ]
    )
    run.trainer._resume_lr_snapshot = {"optimizer_lrs": [0.05]}
    step = run.trainer.resume_from_local_or_hf_if_specified(run.acc, args)
    assert step == 12
    metadata = run.trainer.extra_metadata(args)
    assert metadata["ss_h3_resume_precision_transition"] == ENABLE
    assert metadata["ss_h3_resume_precision_transition_step"] == "12"

    zero_source = tmp_path / "zero_source"
    save_source(zero_source, False)
    save_resume_metadata(str(zero_source), 0, 0, 0)
    write(zero_source / "resume_metadata.json", {"global_step": 0})
    torch.save({"last_epoch": 0}, zero_source / "scheduler.bin")
    bad_run = setup(True, ENABLE)
    before = snapshot(bad_run)
    bad_args = SimpleNamespace(
        resume=str(zero_source),
        resume_from_huggingface=False,
        resume_lr_policy="exact",
        resume_as_new_shard=False,
    )
    with pytest.raises(ValueError):
        bad_run.trainer.resume_from_local_or_hf_if_specified(bad_run.acc, bad_args)
    torch.testing.assert_close(snapshot(bad_run), before, rtol=0, atol=0)
