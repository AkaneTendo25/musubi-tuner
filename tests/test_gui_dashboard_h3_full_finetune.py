import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.gui_dashboard.command_builder import build_full_finetune_cmd
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.gui_dashboard.training_dashboard_state import get_training_run_dir
from musubi_tuner.gui_dashboard.validation import validate_full_finetune_config, validate_process_config
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser
from musubi_tuner.minimax_h3_train_network import _effective_image_timestep_sampling, read_config_from_file
from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig


def _config(tmp_path: Path) -> ProjectConfig:
    config = ProjectConfig(project_dir=str(tmp_path))
    config.full_finetune.backend = "minimax_h3"
    config.h3_full_finetune.h3_model = "h3.safetensors"
    config.h3_full_finetune.output_dir = "h3-output"
    config.dataset.datasets = [DatasetEntry(type="video", directory="train", batch_size=1, target_frames=22)]
    return config


def _parse(command: list[str]):
    index = next(i for i, value in enumerate(command) if value.endswith("minimax_h3_train.py"))
    return create_parser().parse_args(command[index + 1 :])


def test_legacy_full_finetune_still_selects_ltx2(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("musubi_tuner.gui_dashboard.command_builder._find_script", lambda name: name)
    config = ProjectConfig(
        project_dir=str(tmp_path), full_finetune={"model_type": "minimax_h3", "ltx2_checkpoint": "ltx.safetensors"}
    )
    command = build_full_finetune_cmd(config)
    assert any(value.endswith("ltx2_train.py") for value in command)
    assert "--ltx2_checkpoint" in command
    assert config.full_finetune.backend == "ltx2"


def test_switching_backends_preserves_ltx_arguments(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("musubi_tuner.gui_dashboard.command_builder._find_script", lambda name: name)
    config = ProjectConfig(
        project_dir=str(tmp_path),
        full_finetune={"model_type": "minimax_h3", "ltx2_checkpoint": "ltx.safetensors", "learning_rate": 2e-6},
    )
    before = build_full_finetune_cmd(config)
    config.full_finetune.backend = "minimax_h3"
    config.h3_full_finetune.learning_rate = 3e-6
    config.h3_full_finetune.h3_immiscible = True
    path = tmp_path / "project.json"
    config.save(path)
    restored = ProjectConfig.load(path)
    restored.full_finetune.backend = "ltx2"
    assert build_full_finetune_cmd(restored) == before


def test_h3_fft_defaults_build_real_parser_and_preflight(tmp_path: Path) -> None:
    config = _config(tmp_path)
    command = build_full_finetune_cmd(config)
    args = _parse(command)
    assert args.network_module is None
    assert args.mixed_precision == "bf16" and args.full_bf16
    assert args.optimizer_type == "Adafactor"
    assert args.optimizer_args == ["scale_parameter=False", "relative_step=False", "warmup_init=False"]
    assert (args.learning_rate, args.lr_scheduler, args.max_grad_norm) == (1e-6, "constant_with_warmup", 0)
    assert args.gradient_checkpointing and args.fused_backward_pass and args.mem_eff_save
    assert args.h3_loss_balance == "token"
    assert not any(flag in command for flag in ("--network_module", "--network_dim", "--network_weights", "--base_weights"))
    MiniMaxH3Trainer()._validate_full_finetune_args(args)
    assert validate_full_finetune_config(config)["ok"]
    assert Path(args.dataset_config).name == "h3_training_dataset_config.toml"
    assert get_training_run_dir(config, "full_finetune") == tmp_path / "h3-output"


@pytest.mark.parametrize("mode", ["sm120_fp8", "sm120_fp8_hadamard"])
def test_packed_fp8_training_options(tmp_path: Path, mode: str) -> None:
    config = _config(tmp_path)
    config.dataset.datasets[0].batch_size = 2
    t = config.h3_full_finetune
    t.h3_pack_clips = True
    t.h3_pack_tokens = 4096
    t.h3_attention_kernel = mode
    t.h3_advanced_options = "--h3_attention_cache_blocks 2"
    args = _parse(build_full_finetune_cmd(config))
    assert args.h3_pack_clips and args.h3_pack_tokens == 4096
    assert args.h3_attention_kernel == mode and args.h3_attention_cache_blocks == 2
    MiniMaxH3Trainer()._validate_full_finetune_args(args)
    assert validate_full_finetune_config(config)["ok"]


def test_packed_fp8_rejects_compile_fullgraph(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.dataset.datasets[0].batch_size = 2
    t = config.h3_full_finetune
    t.h3_pack_clips = True
    t.h3_attention_kernel = "sm120_fp8_hadamard"
    t.h3_advanced_options = "--compile"
    args = _parse(build_full_finetune_cmd(config))
    MiniMaxH3Trainer()._validate_full_finetune_args(args)
    assert validate_full_finetune_config(config)["ok"]
    t.h3_advanced_options = "--compile --compile_fullgraph"
    args_fg = _parse(build_full_finetune_cmd(config))
    with pytest.raises(ValueError, match="compile_fullgraph"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args_fg)
    errors = validate_full_finetune_config(config)["field_errors"]
    assert "fullgraph" in str(errors["h3_full_finetune.h3_attention_kernel"])


@pytest.mark.parametrize("option", ["--h3_int8_attention train", "--h3_block_sparse_kv_fraction 0.5"])
def test_packed_training_rejects_unsupported_attention(tmp_path: Path, option: str) -> None:
    config = _config(tmp_path)
    config.dataset.datasets[0].batch_size = 2
    config.h3_full_finetune.h3_pack_clips = True
    base_args = _parse(build_full_finetune_cmd(config))
    config.h3_full_finetune.h3_advanced_options = option
    errors = validate_full_finetune_config(config)["field_errors"]
    assert option.split()[0] in str(errors["h3_full_finetune.h3_advanced_options"])
    if "int8" in option:
        base_args.h3_int8_attention = "train"
    else:
        base_args.h3_block_sparse_kv_fraction = 0.5
    with pytest.raises(ValueError, match="incompatible with sparse attention and --h3_int8_attention train"):
        MiniMaxH3Trainer()._validate_full_finetune_args(base_args)


def test_grouped_training_options(tmp_path: Path) -> None:
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_sequential_draws = 3
    t.block_swap_ring_size = 3
    args = _parse(build_full_finetune_cmd(config))
    assert args.h3_sequential_draws == 3 and not args.h3_pack_clips
    assert validate_full_finetune_config(config)["ok"]
    t.h3_pack_clips = True
    assert not validate_full_finetune_config(config)["ok"]
    t.h3_sequential_draws = 0
    t.h3_pack_tokens = 4096
    config.dataset.datasets[0].batch_size = 2
    args = _parse(build_full_finetune_cmd(config))
    assert args.h3_pack_clips and args.h3_pack_tokens == 4096
    assert validate_full_finetune_config(config)["ok"]


@pytest.mark.parametrize(
    "kind,batch_size,advanced",
    [("video", 1, ""), ("audio", 2, ""), ("video", 2, "--h3_caption_dropout_rate 0.1")],
)
def test_clip_packing_validation(tmp_path: Path, kind, batch_size, advanced) -> None:
    config = _config(tmp_path)
    config.h3_full_finetune.h3_pack_clips = True
    config.h3_full_finetune.h3_advanced_options = advanced
    config.dataset.datasets[0].type = kind
    config.dataset.datasets[0].batch_size = batch_size
    errors = validate_full_finetune_config(config)["field_errors"]
    assert "h3_full_finetune.h3_pack_clips" in errors
    assert "h3_full_finetune.h3_multi_timestep_per_clip" not in errors


def test_h3_fft_options_and_persistence(tmp_path: Path) -> None:
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.adafactor_triton = t.h3_apollo_mini = True
    t.h3_attention_mxfp8 = "forward_dx"
    t.blocks_to_swap = 30
    t.use_pinned_memory_for_block_swap = True
    t.block_swap_ring_size = 3
    t.block_swap_trainable_ring = t.h3_split_trainable_ring = True
    t.h3_defer_ring_writeback = True
    t.block_swap_pin_pool_blocks = 2
    t.h3_short_batch_swap, t.h3_short_batch_max_latent_frames = 10, 4
    t.h3_multi_timestep_per_clip = True
    t.mem_eff_save = False
    t.skip_final_save = True
    path = tmp_path / "project.json"
    config.save(path)
    restored = ProjectConfig.load(path)
    args = _parse(build_full_finetune_cmd(restored))
    assert args.adafactor_triton and args.h3_apollo_mini
    assert args.h3_attention_mxfp8 == "forward_dx"
    assert args.h3_defer_ring_writeback
    assert args.block_swap_trainable_ring and args.h3_split_trainable_ring
    assert args.h3_short_batch_swap == [10, 4]
    assert args.h3_multi_timestep_per_clip and args.block_swap_pin_pool_blocks == 2
    assert not args.mem_eff_save and args.skip_final_save
    MiniMaxH3Trainer()._validate_full_finetune_args(args)
    offload = BlockSwapConfig.from_args(args, torch.device("cuda"), supports_backward=True)
    assert offload.trainable_ring and offload.split_trainable_ring and offload.ring_size == 3
    assert validate_full_finetune_config(restored)["ok"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("full_bf16", False),
        ("h3_apollo_mini", True),
        ("h3_split_trainable_ring", True),
        ("h3_quartet2_bf16_tail", 50),
        ("h3_quartet2_mxfp8_tail", 3),
        ("block_swap_pin_pool_blocks", 2),
    ],
)
def test_h3_fft_validation_rejects_invalid_settings(tmp_path: Path, field: str, value) -> None:
    config = _config(tmp_path)
    setattr(config.h3_full_finetune, field, value)
    assert not validate_full_finetune_config(config)["ok"]
    assert not validate_process_config("full_finetune", config)["ok"]


def test_h3_quartet_and_immiscible_match_real_fft_parser(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.dataset.datasets[0].batch_size = 2
    t = config.h3_full_finetune
    t.h3_immiscible = True
    t.h3_quartet2_ffn = True
    t.h3_quartet2_attention = True
    t.h3_attention_mxfp8 = "forward_dx_dw"
    t.h3_quartet2_bf16_tail = 10
    t.h3_quartet2_mxfp8_tail = 3
    args = _parse(build_full_finetune_cmd(config))
    assert args.h3_immiscible and args.h3_quartet2_ffn and args.h3_quartet2_attention
    assert args.h3_quartet2_mxfp8_tail == 3
    assert (args.h3_quartet2_backward, args.h3_quartet2_bf16_tail) == ("nvfp4", 10)
    MiniMaxH3Trainer()._validate_full_finetune_args(args)
    assert validate_full_finetune_config(config)["ok"]
    t.h3_quartet2_mxfp8_tail = 40
    assert not validate_full_finetune_config(config)["ok"]
    t.h3_quartet2_mxfp8_tail = 3
    t.h3_checkpoint_keep = "mlp"
    assert not validate_full_finetune_config(config)["ok"]


def test_h3_fft_sampling_uses_shared_cache_and_bundled_tokenizer(tmp_path: Path) -> None:
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.sample_prompts = "prompts.txt"
    t.sample_every_n_steps = 20
    config.caching.h3_text_encoder = "qwen.safetensors"
    config.caching.h3_video_vae = "vae.safetensors"
    config.caching.h3_audio_vae = "audio-vae.safetensors"
    config.caching.h3_text_encoder_quantization = "nvfp4_awq"
    config.caching.h3_text_encoder_blocks_to_stream = 25
    command = build_full_finetune_cmd(config)
    args = _parse(command)
    assert args.sample_prompts == "prompts.txt"
    assert args.text_encoder == "qwen.safetensors"
    assert (args.text_encoder_quantization, args.h3_text_encoder_blocks_to_stream) == ("nvfp4_awq", 25)
    assert "--tokenizer" not in command
    assert validate_full_finetune_config(config)["ok"]
    config.caching.h3_text_encoder_quantization = "int8"
    assert "caching.h3_text_encoder_blocks_to_stream" in validate_full_finetune_config(config)["field_errors"]


def test_h3_fft_validation_toml(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.dataset.validation_datasets = [DatasetEntry(type="video", directory="validation", target_frames=22)]
    config.h3_full_finetune.validate_at_start = True
    args = _parse(build_full_finetune_cmd(config))
    assert args.validate_at_start
    assert Path(args.validation_dataset_config).name == "h3_validation_dataset_config.toml"
    assert Path(args.validation_dataset_config).is_file()
    assert validate_full_finetune_config(config)["ok"]


def test_h3_fft_dashboard_run_directory(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("sse_starlette")
    from musubi_tuner.gui_dashboard.management_server import _get_run_dir

    config = _config(tmp_path)

    class ProcessManager:
        def get_status(self, name):
            return {"state": "running" if name == "full_finetune" else "idle"}

    app = SimpleNamespace(state=SimpleNamespace(project_config=config, process_manager=ProcessManager()))
    assert Path(_get_run_dir(app)) == tmp_path / "h3-output"


def test_h3_fft_stats_do_not_claim_lora_estimates(tmp_path: Path, monkeypatch) -> None:
    from musubi_tuner.gui_dashboard.routers import stats

    config = _config(tmp_path)
    manager = SimpleNamespace(get_status=lambda _: {"state": "running"})
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(project_config=config, process_manager=manager)))
    monkeypatch.setattr(stats, "_scan_dataset", lambda _: None)
    monkeypatch.setattr(stats, "_calculate_vram_stats", lambda _: pytest.fail("LoRA estimate used for dense FFT"))
    result = asyncio.run(stats.get_project_stats(request))
    assert result.vram is None and result.training is None


def test_h3_fft_invalid_combinations_are_blocked_before_launch(tmp_path: Path) -> None:
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_multi_timestep_per_clip = True
    t.h3_immiscible = True
    t.gradient_accumulation_steps = 2
    assert "h3_full_finetune.h3_multi_timestep_per_clip" in validate_full_finetune_config(config)["field_errors"]
    assert not validate_process_config("full_finetune", config)["ok"]


def test_h3_fft_invalid_launch_returns_422(tmp_path: Path) -> None:
    pytest.importorskip("sse_starlette")
    from fastapi import HTTPException
    from musubi_tuner.gui_dashboard.routers.processes import _validate_process_or_raise

    config = _config(tmp_path)
    config.h3_full_finetune.h3_quartet2_bf16_tail = 50
    with pytest.raises(HTTPException) as exc:
        _validate_process_or_raise("full_finetune", config)
    assert exc.value.status_code == 422


@pytest.mark.parametrize(
    "optimizer_args",
    [
        "scale_parameter=false relative_step=False",
        "scale_parameter=False relative_step=True",
        "scale_parameter=False relative_step=False warmup_init=True",
        "scale_parameter=False relative_step=False bad_option=1",
    ],
)
def test_h3_fft_rejects_invalid_optimizer_arguments_before_launch(tmp_path: Path, optimizer_args: str) -> None:
    config = _config(tmp_path)
    config.h3_full_finetune.optimizer_args = optimizer_args
    assert "h3_full_finetune.optimizer_args" in validate_full_finetune_config(config)["field_errors"]


def test_h3_fft_uses_h3_dataset_validation(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.dataset.datasets[0].target_frames = 33
    assert "dataset.datasets[0].target_frames" in validate_full_finetune_config(config)["field_errors"]


def test_h3_fft_explicit_dataset_config_is_never_overwritten(tmp_path: Path) -> None:
    config = _config(tmp_path)
    selected = tmp_path / "h3_training_dataset_config.toml"
    original = b"# user-authored\n[general]\nbatch_size = 1\n"
    selected.write_bytes(original)
    config.h3_full_finetune.dataset_config = str(selected)
    config.h3_full_finetune.h3_training_mode = "ref2va"
    config.h3_full_finetune.h3_multi_timestep_per_clip = True
    config.dataset.datasets[0].target_frames = 33
    config.dataset.datasets[0].batch_size = 8
    config.full_finetune.dataset_manifest = "legacy-ltx-manifest.json"

    command = build_full_finetune_cmd(config)
    assert _parse(command).dataset_config == selected
    assert selected.read_bytes() == original
    assert "--dataset_manifest" not in command
    assert "--dataset_manifest" not in create_parser()._option_string_actions
    assert config.full_finetune.dataset_manifest == "legacy-ltx-manifest.json"
    assert validate_full_finetune_config(config)["ok"]
    config.dataset.datasets = []
    assert validate_full_finetune_config(config)["ok"]
    build_full_finetune_cmd(config)
    assert selected.read_bytes() == original


def test_h3_fft_validates_only_active_shared_validation_rows(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.h3_full_finetune.validate_at_start = True
    config.dataset.validation_datasets = [DatasetEntry(type="video", directory="validation", target_frames=22, batch_size=2)]
    report = validate_full_finetune_config(config)
    assert "dataset.validation_datasets[0].batch_size" in report["field_errors"]
    config.h3_full_finetune.validation_dataset_config = "external-validation.toml"
    assert validate_full_finetune_config(config)["ok"]
    config.h3_full_finetune.validation_dataset_config = ""
    config.h3_full_finetune.validate_at_start = False
    assert validate_full_finetune_config(config)["ok"]


@pytest.mark.parametrize("external_stage", ["training", "validation"])
def test_h3_fft_generated_toml_does_not_overwrite_other_stage_input(tmp_path: Path, external_stage: str) -> None:
    config = _config(tmp_path)
    config.h3_full_finetune.validate_at_start = True
    config.dataset.validation_datasets = [DatasetEntry(type="video", directory="validation", target_frames=22)]
    if external_stage == "training":
        protected = tmp_path / "h3_validation_dataset_config.toml"
        config.h3_full_finetune.dataset_config = protected.name
    else:
        protected = tmp_path / "h3_training_dataset_config.toml"
        config.h3_full_finetune.validation_dataset_config = protected.name
    original = b"# user-authored dataset\n"
    protected.write_bytes(original)
    args = _parse(build_full_finetune_cmd(config))
    assert protected.read_bytes() == original
    generated = args.validation_dataset_config if external_stage == "training" else args.dataset_config
    assert Path(generated).resolve() != protected.resolve()


def test_h3_fft_default_image_sampler_differs_from_explicit_uniform(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.h3_full_finetune.h3_one_frame = True
    for selected, expected in ((None, "krea2_shift"), ("uniform", "uniform")):
        config.h3_full_finetune.h3_timestep_sampling = selected
        command = build_full_finetune_cmd(config)
        index = next(i for i, value in enumerate(command) if value.endswith("minimax_h3_train.py"))
        argv = command[index + 1 :]
        parser = create_parser()
        args = read_config_from_file(parser.parse_args(argv), parser, argv)
        assert ("--timestep_sampling" in argv) == (selected is not None)
        assert _effective_image_timestep_sampling(args) == expected


@pytest.mark.parametrize("mode", ["ref2va", "ref2va_omni"])
def test_h3_fft_reference_sampling_reaches_native_preview(tmp_path: Path, monkeypatch, mode: str) -> None:
    import musubi_tuner.minimax_h3_train_network as training

    config = _config(tmp_path)
    config.h3_full_finetune.h3_training_mode = mode
    config.h3_full_finetune.h3_one_frame = True
    config.caching.h3_task = mode
    config.caching.h3_text_encoder = "qwen.safetensors"
    config.caching.h3_video_vae = "vae.safetensors"
    config.caching.h3_audio_vae = "audio-vae.safetensors"
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("subject --f 1 --w 32 --h 32 --ref subject.png --of target_index=24\n", encoding="utf-8")
    config.h3_full_finetune.sample_prompts = str(prompt_file)
    config.h3_full_finetune.sample_every_n_steps = 10
    args = _parse(build_full_finetune_cmd(config))
    assert validate_full_finetune_config(config)["ok"]
    MiniMaxH3Trainer()._validate_full_finetune_args(args)
    calls = []

    class Encoder:
        def encode_reference_prompt(self, prompt, references):
            calls.append((prompt, references))
            return {"encoded": True}

        def close(self):
            pass

    def create_encoder(**kwargs):
        assert kwargs["task"] == "ref2va"
        return Encoder()

    monkeypatch.setattr(training, "create_conditioning_encoder", create_encoder)
    monkeypatch.setattr(training, "prepare_references", lambda *a: ("prepared-reference",))
    monkeypatch.setattr(training, "encode_reference_media", lambda *a: "encoded-reference")
    monkeypatch.setattr(training, "encode_keyframe_images", lambda *a: [])
    monkeypatch.setattr(training, "clean_memory_on_device", lambda *_: None)
    prepared = MiniMaxH3Trainer().process_sample_prompts(
        args, SimpleNamespace(device=torch.device("cpu"), num_processes=1), str(prompt_file)
    )
    assert calls == [("subject", ("prepared-reference",))]
    assert prepared[0]["_h3_encoded_references"] == "encoded-reference"
    assert prepared[0]["one_frame_target_index"] == 24


def test_h3_fft_finished_status_does_not_override_active_lora_stats(tmp_path: Path, monkeypatch) -> None:
    from musubi_tuner.gui_dashboard.routers import stats

    config = _config(tmp_path)
    config.training.output_name = "active-lora"
    statuses = {"full_finetune": "finished", "training": "running", "slider_training": "idle"}
    manager = SimpleNamespace(get_status=lambda name: {"state": statuses[name]}, get_last_training_process_type=lambda: "training")
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(project_config=config, process_manager=manager)))
    observed = []
    monkeypatch.setattr(stats, "_scan_dataset", lambda _: None)
    monkeypatch.setattr(stats, "_calculate_vram_stats", lambda cfg: observed.append(cfg["training"]["output_name"]) or None)
    asyncio.run(stats.get_project_stats(request))
    assert observed == ["active-lora"]


def test_h3_deferred_writeback_requires_ring(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert "--h3_defer_ring_writeback" not in build_full_finetune_cmd(config)
    config.h3_full_finetune.h3_defer_ring_writeback = True
    assert "h3_full_finetune.h3_defer_ring_writeback" in validate_full_finetune_config(config)["field_errors"]


@pytest.mark.parametrize(
    "name,value",
    [
        ("h3_block_sparse_kv_fraction", 0.5),
        ("h3_block_sparse_threshold", 0.5),
        ("h3_sparse_router", "router.pt"),
        ("h3_sparse_teacher_loss_weight", 0.1),
        ("h3_miowtion_predictor", "predictor.pt"),
        ("h3_int8_attention", "train"),
    ],
)
def test_packing_attention_validation(tmp_path, monkeypatch, name, value):
    from musubi_tuner.gui_dashboard import h3_fft_advanced

    config = _config(tmp_path)
    config.dataset.datasets[0].batch_size = 2
    config.h3_full_finetune.h3_pack_clips = True
    config.h3_full_finetune.h3_advanced_options = f"--{name} {value}"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    # Exercise the packing guard independently of the advanced flag allowlist.
    monkeypatch.setattr(h3_fft_advanced, "parse_h3_fft_advanced", lambda raw: ([], {name: value}))
    assert "h3_full_finetune.h3_pack_clips" in validate_full_finetune_config(config)["field_errors"]


@pytest.mark.parametrize("device", ["cuda", "cuda:0"])
def test_sample_worker_rejects_training_gpu(tmp_path, device):
    config = _config(tmp_path)
    config.h3_full_finetune.h3_async_sample_vae_device = device
    assert "h3_full_finetune.h3_async_sample_vae_device" in validate_full_finetune_config(config)["field_errors"]


def test_sample_worker_options(tmp_path: Path):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    assert "--h3_async_sample_vae_device" not in build_full_finetune_cmd(config)
    t.h3_async_sample_vae_device = "cuda:1"
    command = build_full_finetune_cmd(config)
    assert command[command.index("--h3_async_sample_vae_device") + 1] == "cuda:1"
    t.h3_sample_vae_queue_dir = "shared jobs"
    assert "h3_full_finetune.h3_async_sample_vae_device" in validate_full_finetune_config(config)["field_errors"]
    t.h3_async_sample_vae_device = ""
    t.sample_prompts = "prompts.txt"
    config.caching.h3_audio_vae = config.caching.h3_video_vae = ""
    config.caching.h3_text_encoder = "text"
    command = build_full_finetune_cmd(config)
    assert command[command.index("--h3_sample_vae_queue_dir") + 1] == "shared jobs"
    assert "--vae" not in command and "--audio_vae" not in command
    assert "caching.h3_video_vae" not in validate_full_finetune_config(config)["field_errors"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("h3_quartet2_ffn", False),
        ("h3_checkpoint_keep", "qkv"),
        ("h3_checkpoint_keep", "adaln"),
        ("h3_checkpoint_keep", "mlp"),
        ("h3_bf16_tma_dw", True),
        ("h3_attention_mxfp8", "forward_dx_dw"),
    ],
)
def test_quartet_attention_conflicts(tmp_path, field, value):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_quartet2_ffn = t.h3_quartet2_attention = True
    t.h3_checkpoint_keep = "attention"
    assert validate_full_finetune_config(config)["ok"]
    setattr(t, field, value)
    assert not validate_full_finetune_config(config)["ok"]


def test_dense_preflight_error_attribution(tmp_path):
    config = _config(tmp_path)
    t = config.h3_full_finetune
    t.h3_attention_kernel = "sm120_fp8_hadamard"
    t.h3_checkpoint_keep = "attention"
    report = validate_full_finetune_config(config)
    assert [issue["field"] for issue in report["errors"]] == ["h3_full_finetune.h3_attention_kernel"]

    t.h3_advanced_options = "--h3_caption_dropout_rate 0.1"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]
    t.h3_checkpoint_keep = "none"
    t.h3_advanced_options = "--h3_caption_dropout_rate invalid"
    assert "h3_full_finetune.h3_advanced_options" in validate_full_finetune_config(config)["field_errors"]


def test_dense_attention_warning_and_defaults(tmp_path):
    config = _config(tmp_path)
    command = build_full_finetune_cmd(config)
    assert not {"--h3_attention_kernel", "--h3_quartet2_attention", "--h3_linear_cache_dtype"}.intersection(command)
    assert _parse(command).h3_linear_cache_dtype == "bf16"
    for mode in ("sm120_fp8", "sm120_fp8_hadamard"):
        config.h3_full_finetune.h3_attention_kernel = mode
        assert _parse(build_full_finetune_cmd(config)).h3_attention_kernel == mode
        report = validate_full_finetune_config(config)
        assert report["ok"], report["errors"]
        assert ("h3_full_finetune.h3_attention_kernel" in report["field_warnings"]) == (mode == "sm120_fp8")
