import pytest
import torch

from musubi_tuner.kandinsky_s2v_evaluate import evaluation_pair


def test_fixed_bank_ignores_global_rng_and_preserves_flow_target():
    clean = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    first = evaluation_pair(clean, 27011, 0.3, 10)
    torch.manual_seed(112)
    torch.randn(53)
    second = evaluation_pair(clean, 27011, 0.3, 10)
    for left, right in zip(first, second):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    noisy, velocity, sigma = first
    torch.testing.assert_close(noisy, clean + sigma * velocity)
    assert not torch.equal(velocity, evaluation_pair(clean, 27012, 0.3, 10)[1])


def test_bfloat_latents_do_not_quantize_scheduler_time():
    clean = torch.ones(4, dtype=torch.bfloat16)
    sigma = evaluation_pair(clean, 42, 0.3, 10)[2]
    assert sigma.dtype == torch.float32
    torch.testing.assert_close(sigma, torch.tensor(3.0 / 3.7), rtol=1e-6, atol=0)


def test_evaluate_dit_override_handles_frozen_pydantic_config(tmp_path, monkeypatch):
    from pydantic import BaseModel, ConfigDict
    import musubi_tuner.kandinsky_s2v_evaluate as ev

    class _Paths(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)
        dit: str

    class _Cfg(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)
        paths: _Paths

    captured = {}
    monkeypatch.setattr(ev, "add_source_repo", lambda _repo: None)
    monkeypatch.setattr(ev, "load_training_config", lambda _path: _Cfg(paths=_Paths(dit="old.safetensors")))

    def _stop_after_override(cfg, keys):
        captured["dit"] = cfg.paths.dit
        captured["keys"] = keys
        raise RuntimeError("sentinel-stop")

    monkeypatch.setattr(ev, "require_local_weights", _stop_after_override)
    override = str(tmp_path / "override.safetensors")
    with pytest.raises(RuntimeError, match="sentinel-stop"):
        ev.main(
            [
                "--s2v_repo",
                str(tmp_path),
                "--model_config",
                str(tmp_path / "cfg.yaml"),
                "--cache_dir",
                str(tmp_path),
                "--output",
                str(tmp_path / "out.json"),
                "--dit",
                override,
            ]
        )
    assert captured["dit"] == override
    assert captured["keys"] == ("dit",)
