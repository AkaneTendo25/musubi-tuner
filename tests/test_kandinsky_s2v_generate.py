"""Unit tests for Kandinsky S2V streaming generation (CPU by default, CUDA opt-in via KANDINSKY_S2V_CUDA_TESTS=1)."""

import copy
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from test_kandinsky_s2v import config, example  # noqa: F401
from musubi_tuner.kandinsky_s2v_generate import (
    StreamingDiTStage,
    install_streaming_stage,
    offline_config,
    validate_first_chunk_audio,
)
from musubi_tuner.kandinsky_s2v import validate_encoder_runtime


@pytest.mark.parametrize(
    "prefix,version,compatible",
    [
        ("thinker", "5.14.1", True),
        ("thinker", "5.17.0", True),
        ("model", "5.22.1", False),
        (None, "future", False),
    ],
)
def test_encoder_api_guard_checks_class_without_allocating(monkeypatch, prefix, version, compatible):
    class Thinker:
        base_model_prefix = prefix

        def __init__(self, *_args, **_kwargs):
            pytest.fail("Runtime guard must not allocate an encoder")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__=version,
            Qwen2_5OmniThinkerForConditionalGeneration=Thinker,
        ),
    )
    if compatible:
        validate_encoder_runtime()
    else:
        with pytest.raises(RuntimeError, match="Transformers 5.14.1"):
            validate_encoder_runtime()


@pytest.mark.parametrize("entry_point", ["cache", "generate"])
def test_encoder_guard_runs_before_media_or_encoder_allocation(monkeypatch, entry_point):
    import musubi_tuner.kandinsky_s2v_cache as cache
    import musubi_tuner.kandinsky_s2v_generate as generate

    module = cache if entry_point == "cache" else generate
    monkeypatch.setattr(module, "add_source_repo", lambda *_: None)
    monkeypatch.setattr(module, "load_training_config", lambda *_: SimpleNamespace())

    def reject():
        raise RuntimeError("blocked before encoder allocation")

    monkeypatch.setattr(module, "validate_encoder_runtime", reject)
    args = ["--s2v_repo", "unused", "--model_config", "unused"]
    if entry_point == "cache":
        monkeypatch.setattr(cache, "require_local_weights", lambda *_: None)
        monkeypatch.setattr(cache, "read_manifest", lambda *_: pytest.fail("Read media before runtime guard"))
        args += ["--manifest", "unused", "--output_dir", "unused"]
    else:
        monkeypatch.setattr(generate, "offline_config", lambda cfg, *_: cfg)
        args += ["--audio", "unused", "--image", "unused", "--output", "unused", "--blocks_to_swap", "1"]
    with pytest.raises(RuntimeError, match="blocked before encoder allocation"):
        module.main(args)


def test_offline_config_rejects_hub_before_loading(config, tmp_path):  # noqa: F811
    with pytest.raises(FileNotFoundError, match="local dit"):
        offline_config(config)
    (tmp_path / "dit").touch()
    for key in ("vae", "qwen_omni", "clip"):
        (tmp_path / key).mkdir()
    cfg = config.model_copy(
        update={"paths": config.paths.model_copy(update={key: str(tmp_path / key) for key in ("dit", "vae", "qwen_omni", "clip")})}
    )
    result = offline_config(cfg, True)
    assert result.offload.strategy == "module"
    assert result.offload.vae_tiling
    assert result.compile.strategy == "none"


def test_audio_does_not_pad_or_truncate(config, monkeypatch):  # noqa: F811
    import kandinsky_s2v.core.algo.audio_io as audio_io

    expected = 29 / 25
    monkeypatch.setattr(audio_io, "audio_duration", lambda _: expected)
    validate_first_chunk_audio(config, "unused.wav")
    for duration in (expected - 0.1, expected + 0.1):
        monkeypatch.setattr(audio_io, "audio_duration", lambda _, value=duration: value)
        with pytest.raises(ValueError, match="exactly"):
            validate_first_chunk_audio(config, "unused.wav")


@pytest.mark.parametrize("guidance", [1.0, 3.0])
@pytest.mark.parametrize("emulate_ring", [False, True])
def test_native_pipeline_sampler_cfg_and_stage_parity(config, monkeypatch, guidance, emulate_ring):  # noqa: F811
    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V
    import kandinsky_s2v.pipeline.pipeline as native

    # Six visual blocks make a real homogeneous swap group (two stay resident).
    cfg = config.model_copy(
        update={
            "dit": config.dit.model_copy(update={"num_visual_blocks": 6, "audio_inject_layers": (0, 3)}),
            "offload": config.offload.model_copy(update={"strategy": "module"}),
        }
    )
    torch.manual_seed(20261105)
    base = DiffusionTransformer3DS2V(**cfg.dit.model_dump(), attention_engine="sdpa").eval()
    streamed = copy.deepcopy(base)
    sample = example()
    monkeypatch.setattr(native, "audio_duration", lambda _: 29 / 25)
    monkeypatch.setattr(native, "pad_with_silence", lambda *_: None)
    monkeypatch.setattr(native, "select_best_resolution", lambda *_: (64, 64))
    monkeypatch.setattr(native, "encode_reference_image", lambda *_: sample["reference"])
    monkeypatch.setattr(native, "decode_latent", lambda latent, _: latent.permute(3, 0, 1, 2))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    autocast = torch.autocast
    monkeypatch.setattr(torch, "autocast", lambda *_args, **_kwargs: autocast("cpu", dtype=torch.bfloat16))
    events = []

    class FakeOffloader:
        """CPU lifecycle spy, deliberately no simulated GPU-transfer claims."""

        def __init__(self, blocks):
            self.cpu_master = {}
            self.copier = SimpleNamespace(sync=lambda: events.append("sync"))

        def prepare_block_devices_before_forward(self, blocks):
            events.append("prepare")

        def wait_for_block(self, rank):
            events.append(("wait", rank))

        def submit_move_blocks_forward(self, blocks, rank):
            events.append(("submit", rank))

    import musubi_tuner.kandinsky_s2v_generate as integration

    if not emulate_ring:
        monkeypatch.setattr(integration, "create_offloader", lambda _, blocks, *args: FakeOffloader(blocks))
    else:
        # Exercise the actual ring's CPU-master binding, slot reuse and CFG
        # restarts. Only the copy backend/device allocations are emulated.
        # This proves scheduling parity, not CUDA stream/transfer correctness.
        import musubi_tuner.modules.custom_offloading_utils as shared

        class CPUCopier:
            def __init__(self, *_args, **_kwargs):
                pass

            def sync(self):
                events.append("sync")

            def reset(self):
                pass

            def submit(self, key, dst_flat, src_flat, gate_event=None):
                dst_flat.copy_(src_flat)

            def wait(self, key):
                return None

        monkeypatch.setattr(shared, "_StagedCopier", CPUCopier)
        monkeypatch.setattr(shared, "_synchronize_device", lambda *_: None)
        monkeypatch.setattr(shared, "_clean_memory_on_device", lambda *_: None)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: SimpleNamespace(record_event=lambda: None))
        tensor_to, module_to, empty = torch.Tensor.to, torch.nn.Module.to, torch.empty

        def cpu_args(args, kwargs):
            args, kwargs = list(args), dict(kwargs)
            if args and isinstance(args[0], (str, torch.device)) and torch.device(args[0]).type == "cuda":
                args[0] = "cpu"
            if "device" in kwargs and torch.device(kwargs["device"]).type == "cuda":
                kwargs["device"] = "cpu"
            return args, kwargs

        def tensor_cpu(self, *args, **kwargs):
            args, kwargs = cpu_args(args, kwargs)
            return tensor_to(self, *args, **kwargs)

        def module_cpu(self, *args, **kwargs):
            args, kwargs = cpu_args(args, kwargs)
            return module_to(self, *args, **kwargs)

        def empty_cpu(*args, **kwargs):
            if "device" in kwargs and torch.device(kwargs["device"]).type == "cuda":
                kwargs["device"] = "cpu"
            return empty(*args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", tensor_cpu)
        monkeypatch.setattr(torch.nn.Module, "to", module_cpu)
        monkeypatch.setattr(torch, "empty", empty_cpu)
        create = integration.create_offloader

        def actual_ring(*args):
            offloader = create(*args)
            original_prepare = offloader.prepare_block_devices_before_forward

            def prepare(blocks):
                events.append("prepare")
                return original_prepare(blocks)

            offloader.prepare_block_devices_before_forward = prepare
            return offloader

        monkeypatch.setattr(integration, "create_offloader", actual_ring)
    # Keep all arithmetic CPU while exercising the production staging controller.
    original_init = StreamingDiTStage.__init__

    def cpu_init(self, dit, device, *args, **kwargs):
        original_init(self, dit, "cuda", *args, **kwargs)
        self.device = torch.device("cpu")

    monkeypatch.setattr(StreamingDiTStage, "__init__", cpu_init)

    class Pipeline(native.KandinskyS2VPipeline):
        def _encode_text_audio(self, *_):
            return (sample["text"], sample["pooled"], sample["audio"], sample["text"] * -0.3, sample["pooled"] * 0.2)

        @contextmanager
        def _staged(self, *modules):
            events.append("vae" if modules[0] is self.vae else "native_dit")
            yield

    embedder = SimpleNamespace(processor=SimpleNamespace(feature_extractor=SimpleNamespace(n_samples=160000, sampling_rate=16000)))
    resident_pipe = Pipeline(cfg, base, object(), embedder, "cpu")
    streamed_pipe = Pipeline(cfg, streamed, object(), embedder, "cpu")
    original_to = streamed.to
    placement_sizes = []

    def guarded_to(*args, **kwargs):
        placement_sizes.append(len(streamed.visual_transformer_blocks))
        return original_to(*args, **kwargs)

    streamed.to = guarded_to
    install_streaming_stage(streamed_pipe, 2, ring_size=1)
    options = dict(audio="unused.wav", image="unused.png", num_steps=4, guidance_weight=guidance, seed=12, chunks=1)
    with torch.no_grad():
        expected = resident_pipe(**options).frames
        events.clear()
        actual = streamed_pipe(**options).frames
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    forwards = 3 * (2 if guidance != 1 else 1)
    assert events.count("prepare") == 1
    if not emulate_ring:
        assert sum(isinstance(event, tuple) and event[0] == "wait" for event in events) == forwards * 4
    assert events.index("sync") < len(events) - 1
    assert events[-1] == "vae"
    assert "native_dit" not in events
    assert placement_sizes == [0, 6]
    for key, tensor in base.state_dict().items():
        torch.testing.assert_close(streamed.state_dict()[key], tensor, rtol=0, atol=0)
    assert streamed.forward.__func__ is base.forward.__func__
    for actual_block, base_block in zip(streamed.visual_transformer_blocks, base.visual_transformer_blocks):
        assert actual_block.forward.__func__ is base_block.forward.__func__


def test_stage_failure_restores_forward(config, monkeypatch):  # noqa: F811
    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V
    import musubi_tuner.kandinsky_s2v_generate as integration

    cfg = config.dit.model_copy(update={"num_visual_blocks": 6, "audio_inject_layers": (0, 3)})
    dit = DiffusionTransformer3DS2V(**cfg.model_dump(), attention_engine="sdpa")
    stage = StreamingDiTStage(dit, "cuda", 2)
    stage.device = torch.device("cpu")
    events = []

    def fail(*_):
        raise RuntimeError("allocation failed")

    monkeypatch.setattr(integration, "create_offloader", fail)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    original = dit.forward
    with pytest.raises(RuntimeError, match="allocation failed"), stage.staged():
        pass
    assert dit.forward == original
    assert not stage.active
    assert len(dit.visual_transformer_blocks) == 6
    assert events == ["sync"]


@pytest.mark.parametrize("inference_buffers", [False, True])
def test_pageable_copier_thread_can_update_inference_buffers(monkeypatch, inference_buffers):
    """Run the actual worker on CPU; mock only its CUDA stream/event backend."""
    from musubi_tuner.modules.custom_offloading_utils import _StagedCopier

    events = []

    class Event:
        def synchronize(self):
            events.append("staging_free")

    class Stream:
        def wait_event(self, event):
            events.append("compute_gate")

        def record_event(self):
            return Event()

        def synchronize(self):
            events.append("copy_sync")

    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    copier = object.__new__(_StagedCopier)
    copier.num_staging, copier.debug, copier._rr = 1, False, 0
    copier.copy_stream = Stream()
    copier._pool = ThreadPoolExecutor(max_workers=1)
    copier._futures, copier._xfer = {}, {}
    with torch.inference_mode(inference_buffers):
        source = torch.arange(16, dtype=torch.uint8)
        destination = torch.zeros_like(source)
        copier._staging = [torch.empty_like(source)]
    copier._staging_free = [Event()]
    original_version = None if inference_buffers else destination._version
    try:
        # The real background thread starts outside the main thread's mode.
        assert not copier._pool.submit(torch.is_inference_mode_enabled).result()
        for key in range(2):
            with torch.inference_mode(inference_buffers):
                source.add_(1)
                copier.submit(key, destination, source, gate_event=Event())
            assert copier.wait(key) is not None
            torch.testing.assert_close(destination, source)
        copier.sync()
        assert events.count("staging_free") == 2
        assert events.count("compute_gate") == 2
        if original_version is not None:
            # Normal training buffers retain their version counters; copying
            # frozen weights must still advance them for checkpoint semantics.
            assert destination._version == original_version + 2
    finally:
        copier._pool.shutdown(wait=True)


@pytest.mark.skipif(os.environ.get("KANDINSKY_S2V_CUDA_TESTS") != "1", reason="opt-in CUDA synthetic test")
@pytest.mark.parametrize("pinned", [False, True])
def test_cuda_native_sampler_cfg_nonzero_lora_streaming_parity(config, monkeypatch, record_property, pinned):  # noqa: F811
    """Actual CUDA ring/streams, native Euler+CFG, random mixed-dtype weights.

    Encoders and VAE arithmetic are mocked; their real stage transitions are
    retained. This is a sampler/streaming regression, not a media-quality test.
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("BF16-capable CUDA is required")
    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V
    import kandinsky_s2v.pipeline.pipeline as native
    from musubi_tuner.networks.lora_kandinsky_s2v import create_arch_network

    cfg = config.model_copy(
        update={
            "dit": config.dit.model_copy(
                update={
                    "num_visual_blocks": 12,
                    "audio_inject_layers": (0, 2, 4, 6, 8, 10),
                }
            ),
            "offload": config.offload.model_copy(update={"strategy": "module"}),
        }
    )
    torch.manual_seed(27011)
    template = DiffusionTransformer3DS2V(**cfg.dit.model_dump(), attention_engine="sdpa")
    base_state = {
        key: value.to(torch.float32 if "time_embeddings" in key or "norm" in key else torch.bfloat16)
        for key, value in template.state_dict().items()
    }
    del template

    def create():
        dit = DiffusionTransformer3DS2V(**cfg.dit.model_dump(), attention_engine="sdpa")
        dit.load_state_dict({key: value.clone() for key, value in base_state.items()}, assign=True)
        dit.requires_grad_(False).eval()
        network = create_arch_network(1.0, 2, 2.0, None, [], dit)
        network.apply_to([], dit, apply_text_encoder=False)
        return dit, network

    resident, resident_adapter = create()
    streamed, streamed_adapter = create()
    for parameter in resident_adapter.parameters():
        if parameter.ndim >= 2:
            torch.nn.init.normal_(parameter, std=0.05)
    streamed_adapter.load_state_dict(resident_adapter.state_dict(), strict=True)
    for network in (resident_adapter, streamed_adapter):
        network.to(device="cuda", dtype=torch.bfloat16).requires_grad_(False).eval()
        assert all(torch.count_nonzero(parameter) for parameter in network.parameters() if parameter.ndim >= 2)
    assert {parameter.dtype for parameter in streamed.parameters()} == {torch.bfloat16, torch.float32}
    resident.to("cuda")
    original_state = {key: value.clone() for key, value in streamed.state_dict().items()}
    sample = {key: value.to(device="cuda", dtype=torch.bfloat16) for key, value in example().items()}

    class Pipeline(native.KandinskyS2VPipeline):
        def _encode_text_audio(self, *_):
            return (sample["text"], sample["pooled"], sample["audio"], sample["text"] * -0.3, sample["pooled"] * 0.2)

    embedder = SimpleNamespace(processor=SimpleNamespace(feature_extractor=SimpleNamespace(n_samples=160000, sampling_rate=16000)))
    resident_vae = torch.nn.Linear(1, 1).to("cuda")
    streamed_vae = torch.nn.Linear(1, 1)
    resident_cfg = cfg.model_copy(update={"offload": cfg.offload.model_copy(update={"strategy": "none"})})
    resident_pipe = Pipeline(resident_cfg, resident, resident_vae, embedder, "cuda")
    streamed_pipe = Pipeline(cfg, streamed, streamed_vae, embedder, "cuda")
    stage = install_streaming_stage(streamed_pipe, 8, ring_size=2, pinned=pinned)
    assert [count for _, count in stage.groups] == [4, 4]  # Both rings reuse two slots for four blocks.

    monkeypatch.setattr(native, "audio_duration", lambda _: 29 / 25)
    monkeypatch.setattr(native, "pad_with_silence", lambda *_: None)
    monkeypatch.setattr(native, "select_best_resolution", lambda *_: (64, 64))

    def encode(_image, _resolution, vae, *_args):
        assert vae.weight.device.type == "cuda"
        return sample["reference"].clone()

    monkeypatch.setattr(native, "encode_reference_image", encode)
    decode_calls = []

    def decode(latent, vae):
        assert vae.weight.device.type == "cuda"
        if vae is streamed_vae:
            # CPU masters and all resident weights must be parked before decode.
            assert all(parameter.device.type == "cpu" for parameter in streamed.parameters())
            assert not stage.active
            decode_calls.append("streamed")
        return latent.permute(3, 0, 1, 2).float()

    monkeypatch.setattr(native, "decode_latent", decode)

    placement_sizes = []
    original_to = streamed.to

    def guarded_to(*args, **kwargs):
        count = len(streamed.visual_transformer_blocks)
        placement_sizes.append(count)
        if args and torch.device(args[0]).type == "cuda":
            assert count == 0, "Whole-DiT CUDA placement defeats block streaming"
        return original_to(*args, **kwargs)

    monkeypatch.setattr(streamed, "to", guarded_to)
    forwards = []
    handle = streamed.register_forward_pre_hook(lambda *_: forwards.append(1))
    options = dict(audio="unused.wav", image="unused.png", num_steps=4, guidance_weight=3.0, seed=27011, chunks=1)
    try:
        with torch.inference_mode():
            expected = resident_pipe(**options).frames
            resident_repeat = resident_pipe(**options).frames
            actual = streamed_pipe(**options).frames
            streamed_repeat = streamed_pipe(**options).frames
        assert torch.isfinite(actual).all()
        scale = max(1.0, expected.abs().max().item())
        eps = torch.finfo(torch.bfloat16).eps
        repeat_error = (resident_repeat - expected).abs().max().item()
        # Bound the repeatability calibration itself: an unstable resident
        # control must fail instead of making the streaming tolerance unbounded.
        assert repeat_error <= 4 * eps * scale
        atol = repeat_error + 2 * eps * scale
        record_property("resident_repeat_max_abs", repeat_error)
        record_property("streaming_max_abs", (actual - expected).abs().max().item())
        record_property("bf16_atol", atol)
        torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
        torch.testing.assert_close(streamed_repeat, expected, rtol=0, atol=atol)
        assert len(forwards) == 12  # Three Euler updates x two CFG branches x two stage lifetimes.
        assert decode_calls == ["streamed", "streamed"]
        assert placement_sizes == [0, 12, 0, 12]
        assert all(parameter.device.type == "cuda" for parameter in streamed_adapter.parameters())
        for key, value in streamed.state_dict().items():
            torch.testing.assert_close(value, original_state[key], rtol=0, atol=0)
    finally:
        handle.remove()


def test_streaming_stage_releases_embedder_before_lazy_dit_load(monkeypatch):
    """Ensure Qwen2.5-Omni/CLIP are freed before DiT weights are loaded into CPU RAM."""
    from contextlib import contextmanager
    from musubi_tuner.kandinsky_s2v_generate import _LazyDiTSentinel

    events = []

    class FakeModule:
        def __init__(self, name):
            self.name = name

    class FakeStage:
        def __init__(self, dit, device, blocks_to_swap, ring_size, pinned):
            events.append(("stage_init", dit.name, blocks_to_swap, ring_size, pinned))

        @contextmanager
        def staged(self):
            events.append(("dit_enter",))
            try:
                yield
            finally:
                events.append(("dit_exit",))

    monkeypatch.setattr("musubi_tuner.kandinsky_s2v_generate.StreamingDiTStage", FakeStage)

    embedder = FakeModule("embedder")
    vae = FakeModule("vae")
    sentinel = _LazyDiTSentinel()
    cfg = SimpleNamespace(compile=SimpleNamespace(strategy="none"))

    class FakePipe:
        def __init__(self):
            self.cfg = cfg
            self.offload = True
            self.sequence_parallel = None
            self.device = torch.device("cpu")
            self.embedder = embedder
            self.vae = vae
            self.dit = sentinel

        @contextmanager
        def _staged(self, *modules):
            events.append(("native_enter", [m.name for m in modules]))
            try:
                yield
            finally:
                events.append(("native_exit", [m.name for m in modules]))

    pipe = FakePipe()

    def load_dit():
        # Embedder MUST already be gone before DiT weights are allocated.
        assert pipe.embedder is None
        events.append(("dit_load",))
        return FakeModule("real_dit")

    install_streaming_stage(
        pipe,
        blocks_to_swap=4,
        ring_size=2,
        pinned=True,
        release_embedder=True,
        dit_loader=load_dit,
        release_dit_after_stage=True,
    )

    with pipe._staged(pipe.vae):
        assert pipe.embedder is embedder
        assert pipe.dit is sentinel
    with pipe._staged(pipe.embedder):
        assert pipe.embedder is embedder
    assert pipe.embedder is None
    assert pipe.dit is sentinel

    with pipe._staged(pipe.dit):
        assert pipe.dit.name == "real_dit"
        assert pipe.embedder is None
    assert pipe.dit is None

    with pipe._staged(pipe.vae):
        assert pipe.dit is None

    assert events == [
        ("native_enter", ["vae"]),
        ("native_exit", ["vae"]),
        ("native_enter", ["embedder"]),
        ("native_exit", ["embedder"]),
        ("dit_load",),
        ("stage_init", "real_dit", 4, 2, True),
        ("dit_enter",),
        ("dit_exit",),
        ("native_enter", ["vae"]),
        ("native_exit", ["vae"]),
    ]
