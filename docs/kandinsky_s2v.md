# Kandinsky S2V LoRA training

Kandinsky S2V is a separate speech-to-video model, not the Kandinsky 6 joint
audio/video model. Use the separate `kandinsky_s2v_cache.py` and
`kandinsky_s2v_train_network.py` entry points. Existing K6 commands and caches
remain independent.

This integration supports the **native base Lite 2B and Pro 21B checkpoints**.
Distilled pi-Flow checkpoints are rejected: their policy output is not the base
velocity objective. Diffusers-format weights are not accepted by the native
loader. No model weights are bundled or downloaded by tests.

## Runtime and weights

The adapter uses the model, encoders, memory layout, and positional grids from
[kandinskylab/kandinsky-s2v](https://github.com/kandinskylab/kandinsky-s2v), inspected
at commit `904f984c77b3b6284b7b4546834d2964f540b077` (MIT). It does not copy the model
source into this repository. Keep that source checkout available:

```bash
git clone https://github.com/kandinskylab/kandinsky-s2v.git /path/to/kandinsky-s2v-source
git -C /path/to/kandinsky-s2v-source checkout 904f984c77b3b6284b7b4546834d2964f540b077
```

Use this tuner's environment, with its normal CUDA PyTorch installation and the
`kandinsky6` optional dependencies (`uv sync --extra kandinsky6` plus your normal
CUDA extra). S2V needs pydantic 2, PyYAML and librosa in addition to the ordinary
tuner dependencies. Do not install the upstream project's environment over the
tuner: upstream pins a different Python/PyTorch/FlashAttention stack. `--s2v_repo`
adds its `src` directory to the import path. The pinned source supports the paths
used here without requiring its CLI or hard-pinned FlashAttention dependency.

The native Qwen encoder path requires a Transformers release whose Thinker wrapper
exposes the root `audio_tower` hook (`base_model_prefix == "thinker"`, such as
**Transformers 5.14.1**). Transformers 5.22.1 changes the Thinker wrapper layout
and is incompatible with the pinned embedder hook. Cache and generation check
`base_model_prefix` before allocating encoders and reject incompatible layouts
with an actionable error. Use an isolated S2V environment with Transformers 5.14.1
when running caching or generation; training from an existing cache does not
allocate these encoders.

Start from upstream `src/kandinsky_s2v/configs/s2v_lite.yaml` or `s2v_pro.yaml`.
The YAML's `paths` specify the native DiT, HunyuanVideo VAE,
Qwen2.5-Omni-7B, and CLIP ViT-L/14. Cache, training and streaming generation
require existing local assets; unresolved Hub references fail before loading.
Download missing components separately. Caching loads the encoders
and VAE in separate passes and never loads the DiT. Training loads only the DiT
and adapters. `--dit` overrides the YAML DiT path for training.

## Prepare synchronized examples

Write one JSON object per line. Paths are relative to the JSONL file:

```json
{"video":"clips/001.mp4","audio":"speech/001.wav","image":"references/001.png","prompt":"A person speaking naturally to the camera."}
{"video":"clips/002.mp4","audio":"speech/002.wav","image":"references/002.png","prompt":"A person speaking with subtle head movement."}
```

For the stock configs, each example must contain **exactly 125 video frames at
constant 25 fps and exactly 5 seconds of synchronized speech**. Use lossless WAV
audio to avoid codec delay. The video and audio must start at the same instant.
The reference image depicts the subject whose appearance should be preserved.
Each video/reference pair is center-cropped to the configured bucket nearest the
reference image's aspect ratio. No temporal sampling, audio padding, or hidden
truncation takes place: incorrect lengths/rates are rejected before loading
encoder weights. Prepare long recordings as explicit synchronized clips.

This version trains **first chunks**: the clean reference is conditioned on, and
the three FramePack history streams are zeroed exactly as at the beginning of an
upstream generation. It does not train continuation chunks using a preceding
video's history. This supports appearance/style and speech-conditioned motion
adaptation; continuation behavior and long-video consistency need separate
evaluation. Dataset TOML files and K6 latent caches are not interchangeable with
this manifest/cache format.

```bash
python kandinsky_s2v_cache.py \
  --s2v_repo /path/to/kandinsky-s2v-source \
  --model_config /path/to/kandinsky-s2v-source/src/kandinsky_s2v/configs/s2v_lite.yaml \
  --manifest /path/to/dataset/train.jsonl --output_dir /path/to/dataset/s2v-cache \
  --vae_tiling
```

The destination must be empty. Caches contain scaled video/reference latents,
Qwen text and speech tokens, and CLIP pooled text. Architecture/timeline metadata
is checked before training. Recache when changing model architecture, chunk
length, reference data, or conditioning encoders.

## Train

```bash
accelerate launch kandinsky_s2v_train_network.py \
  --s2v_repo /path/to/kandinsky-s2v-source \
  --model_config /path/to/kandinsky-s2v-source/src/kandinsky_s2v/configs/s2v_lite.yaml \
  --cache_dir /path/to/dataset/s2v-cache --output_dir /path/to/outputs/avatar \
  --output_name avatar --network_dim 16 --network_alpha 16 \
  --learning_rate 1e-4 --optimizer_type AdamW8bit \
  --max_train_steps 1000 --gradient_accumulation_steps 4 \
  --gradient_checkpointing --blocks_to_swap 20 \
  --block_swap_h2d_only --use_pinned_memory_for_block_swap \
  --save_every_n_steps 100 --save_state
```

The tests use tiny randomly initialized models and do not download pretrained
weights. Validate real checkpoints and training memory requirements on a suitable
GPU before starting a full run.

Supported K6-style controls:

- BF16 autocast with FP32 trainable adapter parameters; native mixed base dtypes
  (including FP32 norms/time layers) are preserved.
- Existing Musubi LoRA projections in text, audio, and visual transformer blocks,
  including speech cross-attention. Modulation and output heads are excluded.
- Shared optimizer and scheduler implementations: `--optimizer_type`,
  `--optimizer_args`, `--lr_scheduler`, warmup and other scheduler options. Default
  optimizer is AdamW; AdamW8bit needs a working bitsandbytes installation.
- Non-reentrant `--gradient_checkpointing`, including frozen-input gradients;
  `--gradient_checkpointing_cpu_offload` additionally transfers saved input
  activations to pinned CPU memory using K6's asynchronous copy-stream/event
  pattern. Performance and memory requirements depend on the checkpoint and clip size.
- Shared CPU/GPU block swapping, pinned swap memory, and the frozen H2D-only ring
  (`--block_swap_h2d_only`, requires checkpointing; `--block_swap_ring_size`, default
  2). Audio-injection and plain visual blocks use separate homogeneous groups,
  leaving at least two resident blocks per group. Stock Lite supports up to 28
  swapped blocks, Pro up to 56. Swapping currently requires a single CUDA training process.
  When pinned swap memory or activation CPU offload is enabled on a compatible
  PyTorch runtime, S2V automatically caps power-of-two pinned host allocation
  rounding via `pinned_max_round_threshold_mb:128` (preserving any existing
  `PYTORCH_ALLOC_CONF` / `PYTORCH_CUDA_ALLOC_CONF` entries and user overrides)
  to avoid inflating large 287–584 MiB pinned buffers to 512–1024 MiB.
- SDPA by default, or explicit `--flash_attn` / `--flash3`. Missing explicitly
  requested kernels fail clearly. Upstream frame-aligned speech cross-attention
  uses SDPA even when dense attention uses FlashAttention.
- Streamed ConvRot INT8 frozen base loading (`--convrot_int8`,
  `--convrot_int8_bwd bf16|int8`, plus automatic detection of ComfyUI
  `int8_tensorwise` checkpoints exported by `kandinsky_s2v_prequantize.py`).
  This halves DiT host RAM and H2D swap bandwidth (~21.5 GB for Pro 21B instead
  of ~42.7 GB BF16) while preserving FP32 norms/time layers and BF16/FP32 LoRA.
- Gradient accumulation/clipping, adapter initialization via `--network_weights`,
  periodic adapter export, and Accelerate optimizer/RNG/cursor resume.

This script does not implement K6 FP8 loading, full fine-tuning,
fused optimizer backward, training-time video previews, or tensor/sequence
parallelism. Batch size is one clip per device; accumulation increases effective
batch size. Without block swapping, standard Accelerate data parallelism is
available for single-node multi-GPU runs.

### ConvRot INT8 prequantization (Lite / Pro)

Export a native S2V DiT checkpoint once to ComfyUI ConvRot INT8 format so
subsequent training, evaluation, and streaming generation runs load directly
without re-quantizing:

```bash
python kandinsky_s2v_prequantize.py \
  /path/to/kandinsky-s2v-pro/kandinsky_s2v_pro.safetensors \
  /path/to/kandinsky-s2v-pro/kandinsky_s2v_pro-convrot-int8.safetensors \
  --quant-device cuda
```

Pass the prequantized file via `--dit` (auto-detected) or supply `--convrot_int8`
directly on a BF16 checkpoint for on-the-fly quantization.

Adapters are written as `avatar-000100.safetensors`. `--save_state` additionally
writes `avatar-000100-state/` with FP32 adapter, optimizer, scheduler, RNG and exact
data cursor; it never saves the frozen base model. Resume with the same command
and `--resume /outputs/avatar/avatar-000100-state`. Dataset content/order, base
path, seed, total steps, accumulation, optimizer/scheduler settings, world size,
and execution options must match. Output destination and save cadence may change.
To start a different schedule/run, use `--network_weights` instead of `--resume`.
Restoring the data cursor and RNG does not guarantee bitwise GPU results with
default kernels. Bitwise comparisons require deterministic CUDA algorithms.

## Fixed denoising evaluation

`kandinsky_s2v_evaluate.py` evaluates a fixed seeded denoising bank from a cache.
Use the same model/cache paths and swap options as training, optional `--adapter`,
a fresh `--output results.json`, `--uniform 0.1 0.5 0.9`, and `--seed 27011`.
Keep the bank separate from training draws and identical between checkpoints.
Its loss measures denoising on the selected cache; it does not establish generated
video quality, lip-sync or generalization.

Cache can write inspectable media evidence with `--audit_dir`: a seeded VAE
roundtrip, contact sheets and receipts alongside the normal cache. The recorded
VAE seed allows reproducing the stochastic encoding. Inspect this evidence before
using loss comparisons as evidence that the real media path is correct.

## Apply an adapter for upstream inference

In an environment that can import this tuner and the pinned upstream checkout:

```python
from musubi_tuner.kandinsky_s2v import add_source_repo, apply_lora

add_source_repo("/path/to/kandinsky-s2v-source")
from kandinsky_s2v.pipeline.factory import get_s2v_pipeline

pipe = get_s2v_pipeline(
    "/path/to/kandinsky-s2v-source/src/kandinsky_s2v/configs/s2v_lite.yaml",
    device="cuda", attention_engine="sdpa",
)
adapter = apply_lora(pipe.dit, "/path/to/outputs/avatar/avatar-001000.safetensors", multiplier=1.0, device=pipe.device)
pipe(audio="speech.wav", image="reference.png", save_path="avatar.mp4")
```

Keep `adapter` alive, use the same base checkpoint, and attach it before compiling
the DiT (`compile.strategy: none` in the upstream config). Native adapter keys
target native module names and are not a Diffusers PEFT export. With upstream
module offload, the adapter stays on the execution GPU while the frozen DiT moves
between CPU/GPU.

Upstream module offload places the complete DiT on CUDA during sampling. Use
the standalone streaming command below for Pro on memory-limited cards; attaching
an adapter alone does not enable block swapping.

## Verification and objective

### Standalone streaming inference (Lite / Pro)

`kandinsky_s2v_generate.py` keeps the native sampler, joint text/audio CFG,
reference encoder and VAE. It runs encoders first and releases Qwen2.5-Omni and
CLIP from host RAM before lazily loading the DiT (BF16 or `--convrot_int8`),
then releases the DiT before VAE decode so encoders and Pro DiT never overlap
in CPU RAM. It replaces DiT module staging with the shared frozen
H2D ring: block groups are prepared once when entering the DiT stage, keeping
asynchronous wrap-around prefetch active across CFG steps;
copy workers and CUDA compute are synchronized and CPU masters restored before
VAE decode. The whole DiT is never placed on CUDA. Visual blocks are grouped by
audio-injection layout, as in training. The command forces module offload,
disables compilation and uses SDPA. It supports only one CUDA process and one
first chunk; the audio must exactly cover that chunk (stock configs: 5 seconds).

All four model paths must already exist locally (`dit` file, VAE/Qwen/CLIP
directories). Hub identifiers and missing assets fail before loading; offline
environment settings prevent implicit downloads. Obtain missing components
separately. No new quantization is applied.

```bash
python kandinsky_s2v_generate.py \
  --s2v_repo /path/to/kandinsky-s2v-source \
  --model_config /path/to/local-s2v-pro.yaml \
  --audio /path/to/speech.wav --image /path/to/reference.png \
  --prompt "A person speaking naturally to the camera." \
  --blocks_to_swap 56 --block_swap_ring_size 2 \
  --use_pinned_memory_for_block_swap --vae_tiling \
  --num_steps 50 --guidance_weight 3 --seed 5 \
  --output /path/to/outputs/avatar/baseline.mp4
```

For an adapter, add `--network_weights /path/to/outputs/avatar/avatar-001000.safetensors`
and optionally `--multiplier 1.0`. The output path must not already exist.
Generation writes a matching `.mp4.json` receipt with the effective config,
input/source hashes, elapsed time and peak CUDA memory. Cache `--audit_dir DIR`
saves original/decoded VAE contact sheets and reconstruction receipts for inspection.
Up to 28 Lite or 56 Pro visual blocks may be swapped; at least two blocks of
each audio layout stay resident, and the ring itself also consumes VRAM.

Unit tests compare the complete native sampler/CFG pipeline against the
streaming stage integration with random DiT weights and mocked encoders/VAE,
verifying stage lifecycle and failure cleanup. Set `KANDINSKY_S2V_CUDA_TESTS=1`
to also run CUDA ring/stream parity tests.

```bash
KANDINSKY_S2V_SOURCE=/path/to/kandinsky-s2v-source python -m pytest tests/test_kandinsky_s2v_generate.py
```

The fine-tuning objective samples uniform time, applies the config's rational
schedule shift, mixes `(1-sigma)*clean + sigma*noise`, and targets `noise-clean`.
The velocity target matches the upstream base objective. Timestep sampling is a
fine-tuning choice: it uses the inference config's shift (10 in the stock configs).
The [published pretraining recipe](https://arxiv.org/html/2610.19290v1#S4.SS1)
uses logit-normal sampling with shift 5, an auxiliary face-weighted loss, and
memory-conditioned examples. This trainer uses uniform sampling, plain MSE, and
zero-history first chunks. Native `dit_forward` supplies the `sigma*1000` model
timestep, reference, zero memory, positional grids and audio alignment.

Run CPU tests with the source checkout visible:

```bash
KANDINSKY_S2V_SOURCE=/path/to/kandinsky-s2v-source python -m pytest tests/test_kandinsky_s2v.py
```

These cover flow endpoints/sign, cache contracts, sparse-audio swap grouping,
tiny native DiT forward/backward, checkpoint gradient parity and adapter reload.
Set `KANDINSKY_S2V_CUDA_TESTS=1` to also check asynchronous activation transfers
and standard/ring swapping against resident-weight outputs and gradients on CUDA.
