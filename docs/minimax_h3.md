# MiniMax H3

MiniMax H3 supports adapter training, BF16 full fine-tuning and joint video/audio generation.

The standard video pipeline uses 24 fps and frame counts of `17k+5`. Video latents have 24 channels, 16× spatial compression and a `(1, 2, 2)` patch size.
Stereo audio uses 32 kHz and 32 latent channels at 40 latent frames per second. The default video and audio shifts are 12 and 3.

Two released transformers, with different conditioning contracts:

| Checkpoint | Covers |
| --- | --- |
| **FL2VA** | text-to-video, first-frame I2V, first+last keyframes, last-frame L2V, video-only, audio-only, still images |
| **Ref2VA** | arbitrary image, video, and audio references |

## Contents

- [Quick start](#quick-start)
- [Workflow chooser](#workflow-chooser)
- [Model download](#model-download)
- [Train FL2VA](#train-fl2va)
  - [Choose an FL2VA task](#choose-an-fl2va-task)
  - [Prepare an FL2VA dataset](#prepare-an-fl2va-dataset)
  - [Cache FL2VA latents](#cache-fl2va-latents)
  - [Cache FL2VA text embeddings](#cache-fl2va-text-embeddings)
  - [Start FL2VA training](#start-fl2va-training)
- [Train Ref2VA](#train-ref2va)
  - [Prepare a Ref2VA dataset](#prepare-a-ref2va-dataset)
  - [Cache Ref2VA latents](#cache-ref2va-latents)
  - [Cache Ref2VA text embeddings](#cache-ref2va-text-embeddings)
  - [Start Ref2VA training](#start-ref2va-training)
- [Inference](#inference)
  - [Use a learned context](#use-a-learned-context)
  - [FL2VA sampling methods and schedules](#fl2va-sampling-methods-and-schedules)
- [Dataset](#dataset)
  - [External aligned video guides](#external-aligned-video-guides)
  - [Qwen control visuals](#qwen-control-visuals)
  - [Loss masks](#loss-masks)
  - [Target modalities](#target-modalities)
  - [Reference and target matrix](#reference-and-target-matrix)
- [Pre-caching](#pre-caching)
- [Training](#training)
  - [Optimizers](#optimizers)
  - [LoRA targets](#lora-targets)
  - [SDS-LoRA](#sds-lora)
  - [LoKr and LoHa](#lokr-and-loha)
  - [Regional compilation](#regional-compilation)
  - [Key options](#key-options)
  - [Saving and resuming](#saving-and-resuming)
  - [Memory and speed](#memory-and-speed)
  - [Training modes](#training-modes)
  - [Auxiliary objectives](#auxiliary-objectives)
  - [Validation](#validation)
  - [Sampling during training](#sampling-during-training)
  - [Diagnostics](#diagnostics)
  - [Train a learned context](#train-a-learned-context)
  - [Train a slider LoRA](#train-a-slider-lora)
  - [VA-Judger LoRA post-training](#va-judger-lora-post-training)
- [Full-parameter BF16 training](#full-parameter-bf16-training)
  - [Full-parameter BF16 options](#full-parameter-bf16-options)
  - [Full-FT constraints and incompatibilities](#full-ft-constraints-and-incompatibilities)
- [Training a guidance-distilled model](#training-a-guidance-distilled-model)
  - [Recommended: training adapter](#recommended-training-adapter)
  - [Training a guidance-restoring adapter](#training-a-guidance-restoring-adapter)
  - [Experimental alternatives](#experimental-alternatives)
  - [Metrics](#metrics)
  - [Experimental recipe examples](#experimental-recipe-examples)
- [One-frame images and ordered FL2VA controls](#one-frame-images-and-ordered-fl2va-controls)
  - [One-frame images with several target slots](#one-frame-images-with-several-target-slots)
- [Training dashboard](#training-dashboard)

## Quick start

> [!TIP]
> Upstream [Musubi Tuner](https://github.com/kohya-ss/musubi-tuner) also supports MiniMax H3. Try the upstream implementation first unless you specifically need this fork's H3 extensions or dashboard.

1. Follow the upstream Musubi Tuner [installation instructions](https://github.com/kohya-ss/musubi-tuner#installation), including its Python and PyTorch requirements.
2. Download the checkpoints in [Model download](#model-download).
3. Configure Accelerate as described in the upstream [usage guide](https://github.com/kohya-ss/musubi-tuner#configuration-of-accelerate).
4. Follow one complete workflow: [Train FL2VA](#train-fl2va) or [Train Ref2VA](#train-ref2va). Each starts with a TOML dataset and includes both cache commands and the matching training command.
5. Use [Dataset](#dataset), [Key options](#key-options), and [Memory and speed](#memory-and-speed) as reference material after the basic workflow works. The optional [training dashboard](#training-dashboard) generates and runs these commands from a form; its dataset form covers the common target and source directories, TOML covers the complete modality matrix.

This page documents only the MiniMax H3 files, contracts, and commands that differ from upstream Musubi Tuner.

## Workflow chooser

Each training objective has a dataset and conditioning-cache contract. The transformer column lists the default checkpoint family;
FL2VA conditioning also accepts an explicitly selected Ref2VA checkpoint. `--task` is passed to
`minimax_h3_cache_text_encoder_outputs.py`; the final column lists any additional required cache or trainer arguments.
“None” means that no additional arguments are required.

| Training objective | Example and dataset contract | Transformer | Cache `--task` | Additional required arguments |
| --- | --- | --- | --- | --- |
| Text-to-image | [`image_fl2va.toml`](../examples/minimax_h3/image_fl2va.toml): `target_image_directory` or `image_jsonl_file`, with `target_modalities = ["image"]` | FL2VA | `t2va` | None |
| First-image-conditioned image editing | [`image_fl2va_first.toml`](../examples/minimax_h3/image_fl2va_first.toml): one basename-matched control per target | FL2VA | `fl2va` | Both cache commands: `--h3_image_mode first` |
| First+last-conditioned image editing | [`image_fl2va_first_last.toml`](../examples/minimax_h3/image_fl2va_first_last.toml): two ordered controls per target | FL2VA | `fl2va` | Both cache commands: `--h3_image_mode first_last` |
| Text-to-video+audio | [`t2va.toml`](../examples/minimax_h3/t2va.toml): `target_video_directory` or `video_jsonl_file`, with `target_modalities = ["video", "audio"]` | FL2VA | `t2va` | None |
| Text-to-video only | [`video_only.toml`](../examples/minimax_h3/video_only.toml): `target_modalities = ["video"]` | FL2VA | `t2va` | None |
| Text-only identity from privileged video or subject references | Video targets for `first,last`/`ref`; image JSONL or reference directories for `subject_ref` | FL2VA | `t2va` | Text cache: `--teacher_conditions KIND`; trainer: `--h3_teacher_matching --h3_teacher_conditions KIND` (see [Teacher matching](#teacher-matching)) |
| Text-to-audio only | [`audio_only.toml`](../examples/minimax_h3/audio_only.toml): `target_audio_directory` or `audio_jsonl_file`, with `target_modalities = ["audio"]` | FL2VA | `t2va` | None |
| Video-to-audio | [`av.toml`](../examples/minimax_h3/av.toml): `target_modalities = ["video", "audio"]` | FL2VA | `t2va` | `--h3_observed_modality video` |
| Audio-to-video | [`av.toml`](../examples/minimax_h3/av.toml): `target_modalities = ["video", "audio"]` | FL2VA | `t2va` | `--h3_observed_modality audio` |
| First-frame image-to-video+audio | [`i2va.toml`](../examples/minimax_h3/i2va.toml): video source; first frame comes from the target | FL2VA | `i2va` | None |
| First+last-frame-to-video+audio | [`fl2va.toml`](../examples/minimax_h3/fl2va.toml): video source; keyframes come from the target | FL2VA | `fl2va` | None |
| Last-frame image-to-video+audio | [`l2va.toml`](../examples/minimax_h3/l2va.toml): video source; last frame comes from the target | FL2VA | `l2va` | None |
| Fixed arbitrary references, video target | [`ref2va.toml`](../examples/minimax_h3/ref2va.toml): `source_*_directory` references; an audio target may carry references too | Ref2VA | `ref2va` | `--h3_training_mode ref2va` |
| Fixed arbitrary references, image target | [`image_ref2va.toml`](../examples/minimax_h3/image_ref2va.toml) | Ref2VA | `ref2va` | `--h3_training_mode ref2va` |
| References plus target-derived timeline guides | [`ref2va_guides.toml`](../examples/minimax_h3/ref2va_guides.toml) | Ref2VA | `ref2va` | `--h3_training_mode ref2va`; `--h3_guide_specs` or target-derived keyframes |
| References plus an external aligned video guide | [`ref2va_aligned_guide.toml`](../examples/minimax_h3/ref2va_aligned_guide.toml) | Ref2VA | `ref2va` | `--h3_training_mode ref2va`; `aligned_guide_indices` |
| Zero-or-more arbitrary references | [`ref2va_omni.toml`](../examples/minimax_h3/ref2va_omni.toml): set `target_modalities` for the JSONL target; rows may omit references or use numbered `control_path_N` | Ref2VA | `ref2va_omni` | `--h3_training_mode ref2va_omni` |

For observed-modality objectives, the option names the modality supplied as clean **conditioning**, not the prediction target:
`--h3_observed_modality video` defines video-to-audio training. See [Training modes](#training-modes) for the corresponding
noise and loss contracts.

## Model download

Python 3.10–3.12. All files come from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3):

| File | Needed for |
| --- | --- |
| [`diffusion_models/minimax_h3_fl2va_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_bf16.safetensors) | Default for FL2VA conditioning |
| [`diffusion_models/minimax_h3_ref2va_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_bf16.safetensors) | Ref2VA conditioning; also accepts FL2VA conditioning when explicitly selected |
| [`text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors) | Conditioning cache |
| [`vae/minimax_h3_video_vae_fp16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_fp16.safetensors) | Video latents |
| [`vae/minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) | Audio latents |
| [`text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | Optional pre-quantized conditioner |
| [`diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | Optional pre-quantized transformer |
| [`diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | Optional pre-quantized Ref2VA transformer |

```shell
hf download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_bf16.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir /models/MiniMax-H3
```

Add any of the other files to the same command, for example the Ref2VA transformer:

```shell
hf download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_ref2va_bf16.safetensors \
  --local-dir /models/MiniMax-H3
```

Resulting layout:

```text
/models/MiniMax-H3/
├── diffusion_models/
│   ├── minimax_h3_fl2va_bf16.safetensors
│   ├── minimax_h3_fl2va_pruned_int8_convrot.safetensors  # optional
│   ├── minimax_h3_ref2va_bf16.safetensors                # Ref2VA weights
│   └── minimax_h3_ref2va_pruned_int8_convrot.safetensors # optional, pre-quantized Ref2VA
├── text_encoders/
│   ├── qwen3vl_32b_minimax_h3_bf16.safetensors
│   └── qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors      # optional
└── vae/
    ├── minimax_h3_video_vae_fp16.safetensors
    └── minimax_h3_audio_vae_fp32.safetensors
```

The tokenizer and processor metadata ship with the package, so `--tokenizer` is not needed. A checkpoint of the wrong variant is
rejected.

To list a checkpoint's components, shards, tensor and parameter counts without allocating tensor storage:

```shell
python minimax_h3_generate_video.py \
  --model /models/MiniMax-H3 \
  --prompt "unused" --output unused.mp4 \
  --inspect
```

## Train FL2VA

Use this workflow with `minimax_h3_fl2va_bf16.safetensors`, or pass an explicit Ref2VA checkpoint file to `--dit` to train directly on Ref2VA weights. FL2VA conditioning covers text-only generation, target-derived first/last-frame conditioning, image targets, video targets, and audio targets. It does **not** accept arbitrary external media references; use [Train Ref2VA](#train-ref2va) for those.

For T2VA or I2VA training on Ref2VA, cache text with `--task t2va` or `--task i2va` and train with
`--h3_training_mode fl2va --dit /models/MiniMax-H3/diffusion_models/minimax_h3_ref2va_bf16.safetensors`.
The training mode selects conditioning, not the checkpoint family. The same selection works for `fl2va` and `l2va` caches,
and for an explicit Ref2VA INT8 ConvRot file with the usual `--int8_convrot_base` option.
Passing a model directory still selects the FL2VA checkpoint for this mode, so use the full Ref2VA file path.
In the dashboard, select training mode `fl2va`, the desired cache task, and the Ref2VA model file.
This enables training on Ref2VA weights; concept quality and reference retention need evaluation on the trained adapter.

### Choose an FL2VA task

Text caching checks for missing or blank captions before loading Qwen and reports the affected files.

The text-cache `--task` selects the conditioning presentation; the latent-cache command does not take `--task`. Pick the
FL2VA row for your objective in the [Workflow chooser](#workflow-chooser).

The image-editing rows use separate basename-matched source images and require the shown `--h3_image_mode` on both cache
commands. The video `i2va`, `fl2va`, and `l2va` rows take their keyframes from the target itself; they are not Ref2VA
reference directories. Train on the cache made with the selected task; a mismatched cache is rejected.

### Prepare an FL2VA dataset

Create `dataset.toml`. This minimal example trains text-to-video with the video's embedded audio:

```toml
[general]
resolution = [1344, 768]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true

[[datasets]]
target_video_directory = "/data/targets"
target_modalities = ["video", "audio"]
cache_directory = "/data/cache/fl2va"
source_fps = 24.0
target_frames = [124]
frame_extraction = "uniform"
```

Place `clip.mp4` and `clip.txt` together in `/data/targets`. For video-only training use `target_modalities = ["video"]`. For a separate synchronized soundtrack, also set `target_audio_directory`; files are matched by basename. Image and audio-only layouts are shown in the linked examples. H3 video frame counts must follow the `17k+5` grid.

### Cache FL2VA latents

```shell
python minimax_h3_cache_latents.py \
  --dataset_config dataset.toml \
  --vae /models/MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors \
  --device cuda \
  --skip_existing
```

- Keep `--audio_vae` when any target or reference includes audio; omit it for image-only and video-only data.
- To reduce convolution memory for long audio, set `MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS=auto` (200 latent steps per encoder chunk, 256 per decoder chunk) or set one positive chunk size for both. Encoder attention still spans the full clip.
- To decode and resize Ref2VA references on the CPU while the GPU encodes target videos, set `MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS=auto` (up to four workers) or specify a positive worker count. One-frame targets encode after prefetch.
- Omit `--vae` only for audio-only targets with no visual references.
- `--skip_existing` validates and reuses compatible caches. On a large, unchanged dataset add `--faster_check`; it fully validates `--faster_check_samples` items (default 8) first, but cannot detect a source file replaced in place.
- `--vae_dtype` defaults to `float32` for H3 and sets the default stored latent dtype; the VAE retains its checkpoint precision. `--latent_cache_dtype {float32,float16,bfloat16}` overrides the stored dtype. A mismatch makes `--skip_existing` recache into the same filename.
- `--num_shards N --shard_index I` runs deterministic shard `I` (`0 <= I < N`). Use the same pair for latent and text caching and run every index to complete the cache.

### Cache FL2VA text embeddings

Set `--task` to the value chosen in [Choose an FL2VA task](#choose-an-fl2va-task). This example uses `t2va`:

```shell
python minimax_h3_cache_text_encoder_outputs.py \
  --dataset_config dataset.toml \
  --text_encoder /models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --text_encoder_quantization nvfp4_awq \
  --h3_text_encoder_blocks_to_stream 50 \
  --task t2va --device cuda \
  --skip_existing
```

This example uses the optional pre-quantized conditioner from [Model download](#model-download).

- With only the BF16 conditioner, `--text_encoder_quantization nvfp4` quantizes its Linear weights to block-16 NVFP4 while
  loading. Activations and GEMMs stay BF16, so this W4A16 path also works on pre-Blackwell CUDA GPUs.
- `--h3_text_encoder_blocks_to_stream 50` streams all 50 frozen language blocks and minimizes their GPU residency. Smaller
  values cost less transfer and keep more blocks resident. Streaming works with BF16 and both NVFP4 modes, not with the
  bitsandbytes `int8` or `nf4` loaders.
- If the full BF16 conditioner fits, use `--text_encoder_quantization none` without streaming.
- `--text_encoder_dtype bfloat16` is the required compute dtype for text-cache generation and the default.
- Add `--cache_guidance_empty` if training will use caption dropout or guidance distillation.

### Start FL2VA training

> [!NOTE]
> MiniMax H3 checkpoints are guidance-distilled. Plain LoRA training without a training adapter
> removes that amplification and can produce soft, low-contrast results; see
> [Training a guidance-distilled model](#training-a-guidance-distilled-model).

```shell
accelerate launch minimax_h3_train_network.py \
  --dit /models/MiniMax-H3/diffusion_models/minimax_h3_fl2va_bf16.safetensors \
  --dataset_config dataset.toml \
  --network_module networks.lora_minimax_h3 \
  --network_dim 16 --network_alpha 16 \
  --sdpa --mixed_precision bf16 --gradient_checkpointing \
  --blocks_to_swap 40 --block_swap_h2d_only --block_swap_ring_size 2 \
  --optimizer_type AdamW8bit --learning_rate 1e-4 \
  --max_train_epochs 10 --save_every_n_epochs 1 \
  --save_state --autoresume \
  --output_dir output --output_name h3_fl2va \
  --logging_dir logs --log_with tensorboard --log_grad_metrics
```

The example swaps 40 of the 50 main blocks.

- Increase `--blocks_to_swap` if the weights still do not fit; remove all three block-swap options when the frozen base
  fits. Transfers can overlap computation. Measure step time on the target workload.
- `--block_swap_h2d_only` is valid because a LoRA keeps the base frozen; it requires `--gradient_checkpointing`.
- `--use_pinned_memory_for_block_swap` enables direct transfers and locks the swapped weights in host RAM. If RAM runs
  out during setup, omit this flag to stage transfers through smaller pinned buffers. For direct pinned transfers
  with block-level `--block_swap_h2d_only`, H3 automatically splits a block into two transfers when that reduces
  power-of-two allocation padding. With this rounding, 38 standard BF16 blocks use 47.5 GiB of pinned memory.
  Explicit `--block_swap_pin_pool_blocks 3` keeps one transfer per block and uses 52 GiB. Allow additional RAM
  for the trainer and OS. On an RTX 5090 with 38 swapped blocks, splitting changed median LoRA step time
  by less than 0.01% at 448×256×22 and 864×480×56. Each layout used 20 timed steps with allocator rounding disabled.
- [Memory and speed](#memory-and-speed) lists the quantization and kernel options.

**Next.** Track the run with [Validation](#validation) and, once a checkpoint exists, generate with [Inference](#inference); FL2VA also supports [sampling during training](#sampling-during-training). [Memory and speed](#memory-and-speed) lists what to reach for when the run does not fit or is too slow.

## Train Ref2VA

Use this workflow with `minimax_h3_ref2va_bf16.safetensors`. Ref2VA adds clean image, video, and audio references to the conditioning side. Targets may independently be image, image+audio, video, video+audio, or audio. Different source/target mappings can coexist as separate `[[datasets]]` entries in one TOML.

### Prepare a Ref2VA dataset

This example trains image-reference → video+audio. Files in the target and source directories are matched by basename:

```toml
[general]
resolution = [1344, 768]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true

[[datasets]]
target_video_directory = "/data/targets"
target_modalities = ["video", "audio"]
source_image_directory = "/data/references"
source_modalities = ["image"]
cache_directory = "/data/cache/ref2va"
source_fps = 24.0
target_frames = [124]
frame_extraction = "uniform"
```

For example, `/data/targets/clip.mp4`, `/data/targets/clip.txt`, and `/data/references/clip.png` form one item. Use `source_video_directory` and/or `source_audio_directory` for other reference modalities. Set `source_video_audio_embedded = true` when each source video's own soundtrack is part of the reference, or `source_video_audio_paired = true` when separate video and audio source directories form one synchronized AV reference. See [`ref2va_modality_matrix.toml`](../examples/minimax_h3/ref2va_modality_matrix.toml) for image, video, AV, and audio targets in one config.

Use `--task ref2va` when every record must have references. Use `ref2va_omni` only when records may intentionally have zero references. Audio-only references are supported for training, though released inference requires reference audio to accompany an image or video.

### Cache Ref2VA latents

```shell
python minimax_h3_cache_latents.py \
  --dataset_config dataset.toml \
  --vae /models/MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors \
  --device cuda \
  --skip_existing
```

The VAE encodes both targets and DiT-side references. Keep `--audio_vae` if a target or reference has audio. Keep `--vae` even for an audio-only target when it has an image or video reference. Reference-video sizing options change cache identity. Pass the same `--reference_video_short_edge`, `--reference_video_max_pixels`, and `--reference_video_fps` values to both cache commands, training, and inference.

### Cache Ref2VA text embeddings

```shell
python minimax_h3_cache_text_encoder_outputs.py \
  --dataset_config dataset.toml \
  --text_encoder /models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --text_encoder_quantization nvfp4_awq \
  --h3_text_encoder_blocks_to_stream 50 \
  --task ref2va --device cuda \
  --skip_existing
```

The memory trade-off stated in [Cache FL2VA text embeddings](#cache-fl2va-text-embeddings) applies here too: native NVFP4/AWQ plus 50 streamed blocks minimizes simultaneous conditioner weight residency. BF16 without streaming avoids quantization and block transfers when it fits. Do not combine block streaming with bitsandbytes `int8` or `nf4`. If `source_modality_probabilities` is configured, the text cache records the probability vector and the presentations it enables; `--skip_existing` re-encodes any item whose cache no longer matches the config.

### Start Ref2VA training

> [!NOTE]
> MiniMax H3 checkpoints are guidance-distilled. Plain LoRA training without a training adapter
> removes that amplification and can produce soft, low-contrast results; see
> [Training a guidance-distilled model](#training-a-guidance-distilled-model).

```shell
accelerate launch minimax_h3_train_network.py \
  --dit /models/MiniMax-H3/diffusion_models/minimax_h3_ref2va_bf16.safetensors \
  --dataset_config dataset.toml \
  --h3_training_mode ref2va \
  --network_module networks.lora_minimax_h3 \
  --network_dim 16 --network_alpha 16 \
  --sdpa --mixed_precision bf16 --gradient_checkpointing \
  --blocks_to_swap 40 --block_swap_h2d_only --block_swap_ring_size 2 \
  --optimizer_type AdamW8bit --learning_rate 1e-4 \
  --max_train_epochs 10 --save_every_n_epochs 1 \
  --save_state --autoresume \
  --output_dir output --output_name h3_ref2va \
  --logging_dir logs --log_with tensorboard --log_grad_metrics
```

For a `ref2va_omni` text cache, change the trainer option to `--h3_training_mode ref2va_omni`. Ref2VA reference rows lengthen the packed sequence, so it normally needs more activation memory than an otherwise identical FL2VA run. Reduce reference resolution or frame sampling first, then increase block swap if model-weight residency is still the problem; block swapping does not reduce attention activations.

**Next.** Track the run with [Validation](#validation) and, once a checkpoint exists, generate with [Inference](#inference) or use [training previews](#sampling-during-training). [Memory and speed](#memory-and-speed) lists what to reach for when the run does not fit or is too slow.

## Inference

Custom non-default conditioning layouts (see [One-frame images and ordered FL2VA controls](#one-frame-images-and-ordered-fl2va-controls) and [Use a learned context](#use-a-learned-context)) require `minimax_h3_generate_video.py` rather than stock ComfyUI.

```shell
python minimax_h3_generate_video.py \
  --model /path/to/minimax_h3_fl2va_bf16.safetensors \
  --text_encoder /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --vae /path/to/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  --prompt "A traveler walks through a sunlit mountain valley while birds sing." \
  --duration 5 --ratio 16:9 --steps 20 --seed 42 \
  --output output.mp4
```

| Option | Purpose |
| --- | --- |
| `--first_frame` / `--last_frame` | Keyframe conditioning at the ends. |
| `--keyframe INDEX:PATH` | Image guide at an arbitrary latent frame, repeatable; negative indices count from the end. With the Ref2VA checkpoint it may be combined with ordinary image/video/audio references. |
| `--guide_image PIXEL_FRAME:PATH` / `--guide_video PIXEL_FRAME:PATH` / `--guide_audio PIXEL_FRAME:PATH` | Comfy-style Ref2VA guides on the decoded 24-fps pixel timeline. Repeat them; image/video and audio entries with the same origin form one AV guide. Negative origins count from the end. Videos are cropped to the remaining target and to a valid `17k+5` length (batches shorter than five frames use their first image); audio is cropped to the remaining audio timeline. Ordinary references may be present or omitted. |
| `--reference_image` / `--reference_video` / `--reference_audio` | Ref2VA references; audio must accompany an image or video. A reference video's own soundtrack is included automatically, so do not also pass it as `--reference_audio`. Requires the Ref2VA checkpoint. |
| `--reference_image_size_mode` | Ref2VA image sizing: `short_edge` keeps the released behavior; `target_area` preserves aspect ratio and uses approximately the target output area. |
| `--reference_image_short_edge` | Reference-image short edge in `short_edge` mode (default 2048). |
| `--reference_image_max_pixels` | Optional pixel-area cap in `target_area` mode; `0` uses the target output area. |
| `--reference_video_short_edge` | Reference-video short edge (default 768, minimum 32). Lower values reduce Ref2VA reference rows, speed cost, and VRAM. |
| `--reference_video_max_pixels` | Maximum pixels per reference-video frame after aspect-preserving resize (default 768×1344, minimum 1024). The cap is enforced on the final 32-aligned dimensions, so extreme aspect ratios are downscaled rather than rounded back over it. |
| `--reference_video_fps` | Subsample every reference video to this many frames per **source** second so the clip conditions the model beyond only its opening span. `0` (default) truncates the reference to the target's frame count. Frame `k` is source frame `floor(k × source_fps / F + 0.5)`, and the result is snapped to the nearest legal reference length (`1` or `17n+5`) within the target's frame budget, truncating or padding with the final frame to reach it. The paired soundtrack still covers only the clip's opening span. Match this value at both cache stages, training, and inference. |
| `--h3_reference_video_stride_rope` | Optional in training and inference; match the setting used by the adapter. Space reference-video positions by `24 / min(reference_video_fps, source_fps)`, preserving audio and target cadence. Requires positive FPS. Older nonzero-FPS latent caches lack source-rate metadata and must be rebuilt before enabling it; leaving it off preserves their original contiguous RoPE geometry. |
| `--lora_weight` / `--lora_multiplier` | Attach saved adapters. ComfyUI key names are converted; incompatible module keys are rejected. |
| `--compile_backend` / `--compile_mode` | Inference compiler backend and mode when `--compile` is enabled. Defaults are `inductor` and `max-autotune-no-cudagraphs`. |
| `--compile_dynamic` / `--compile_cache_size_limit` | Set dynamic-shape handling (`true`, `false`, or `auto`) and the Dynamo graph cache limit. |
| `--h3_learned_context` | Prepend a post-Qwen H3 learned context; multimodal composition uses our inference, while text-only composition can use stock Load Conditioning. Repeat the option to concatenate contexts in command-line order. It composes with all attached LoRAs. |
| `--h3_learned_context_multiplier` | Scale the corresponding learned context; omitted entries default to `1`. A value of `0` removes that context completely. Negative values are allowed for experimentation but are not a mathematically guaranteed inverse because context tokens influence nonlinear attention rather than adding a direction directly to the latent. |
| `--steps` | Sigma grid points including terminal zero, so `20` runs 19 evaluations. |
| `--latent_upscaler` / `--latent_upscale_scale` | Apply a trained latent upscaler before decoding. The default scale `1.0` leaves the latent unchanged. |
| `--first_pass_scale` / `--first_pass_steps` | Denoise first at this canvas scale, then refine at full size. `0` disables the first pass; its step count otherwise defaults to `--steps`. |
| `--second_pass_strength` | Fraction of the denoising schedule used by the full-size refinement; default `0.5`. |
| `--first_pass_lora` | Apply attached LoRAs to the first pass as well as the refinement; off by default. |
| `--h3_null_guidance_scale 0.0` | Classifier-free guidance at sampling time against the base checkpoint's empty-prompt branch: the prompted forward runs with the adapters, the null-prompt forward with them off, combined as `null + scale * (prompted - null)`. Restores the amplification a plainly trained adapter lost (its field settles near `1/w` of the base's, so a scale near `w`, measured at 4-5, brings it back). Two forwards per step. Needs `--lora_weight`; skipped on a first pass that runs without the adapters. |

The `--reference_video_*` values enter the cache identity: pass the same value to `minimax_h3_cache_latents`,
`minimax_h3_cache_text_encoder_outputs` and training, and re-cache both stages when one changes. The sizing values
(`--reference_image_short_edge` and the max-pixel caps) and `--reference_video_fps` must match at inference too. With
source-time RoPE, rebuild older latent caches without `--skip_existing` so their reference source rates are recorded;
the option changes positions, not cached latent values. When the requested FPS exceeds a source's FPS, the Qwen reference
presentation retains its existing requested-rate timestamps while the optional DiT RoPE uses the source's effective rate.
Training previews accept image, video, and audio `--ref` media.

Reference-video FPS sampling and source-time RoPE are native H3 options. Stock ComfyUI does not automatically reproduce
this preprocessing and timing; use native inference for an adapter trained with these settings.

For a conditioned still image, select `--h3_image_mode first` with `--first_frame`, or `first_last` with both endpoint
images, and use an image extension for `--output`. The default 5-frame grid is decoded through the video VAE and
`--h3_select_frame` chooses the saved frame; the audio VAE is not required for image-file output.

`--fp8_base`, `--int8_convrot_base`, and the block-swap options are available here too. Output is a synchronized H.264/AAC MP4
with a JSON sidecar recording prompt, geometry, schedule, LoRA names, timings, and memory peaks.

The released weights are CFG-distilled: inference runs one evaluation per step with no negative-prompt branch.

For `minimax_h3_generate_video.py`, `--dtype` selects `bfloat16` (default), `float16` or `float32`.
`--tokenizer` overrides the bundled tokenizer path and `--lora_multiplier` sets adapter strengths in load order.
For memory limits, see [Memory and speed](#memory-and-speed). H3 inference accepts `--block_swap_h2d_only`
with `--blocks_to_swap` and does not require gradient checkpointing.

### Use a learned context

Pass the saved file to `minimax_h3_generate_video.py`:

```shell
python minimax_h3_generate_video.py \
  --model /path/to/minimax_h3_fl2va_bf16.safetensors \
  --text_encoder /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --vae /path/to/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  --prompt "a person in a studio" --seed 42 \
  --h3_learned_context output/my_context.safetensors \
  --output context.mp4
```

Repeat `--h3_learned_context` to prepend multiple learned contexts in command-line order. Repeat
`--h3_learned_context_multiplier` to scale the corresponding files; omitted multipliers default to `1`, and `0` disables that
context. Learned contexts can be used together with `--lora_weight`.

New context files contain a post-Qwen `conditioning` tensor shaped `[1, tokens, 5120]`.
For a **text-only** prompt, stock ComfyUI can load this file using **Load Conditioning** (`ConditioningLoader`), then
prepend it with **Conditioning (Concat)**: context on `conditioning_to`, encoded prompt on `conditioning_from`.
For text-only replace, use the loaded conditioning alone. Nonzero multipliers can use **Conditioning (Multiply)**; at zero,
omit the prefix entirely rather than leaving zero-valued tokens. Concatenate multiple contexts in CLI order.
Do not use `embedding:my_context`: textual inversion inserts values before Qwen, whereas these contexts are trained after Qwen.
Context files stored under the `qwen3vl_32b` tensor key remain readable locally.

**Multimodal context composition requires our inference/sampling implementation.** Stock Concat does not combine the
H3 token tags and reference metadata needed for multimodal reference-conditioned prompts.

In the dashboard's H3 Inference page, a prompt file runs batch generation into the selected output directory;
clear the single-prompt field when using it. Generation controls expose the sampler and schedule, while advanced
output controls accept ordered learned-context files and composition. Reference routing and shared target noise are
custom H3 conditioning modes and require our inference implementation for matching behavior.

### FL2VA sampling methods and schedules

Choose `--sampler euler|sde|res_2s|res_2m` and `--base_schedule linear|beta|beta57`.
Defaults are Euler and linear. `--video_shift` and `--audio_shift` default to 12 and 3;
custom values must be finite and positive.

SDE noise is controlled by `--sde_eta` in `[0, 1]`; zero is deterministic.
RES 2S adds model evaluations. `--res_c2` sets its interior node in `(0, 1]` (default 0.5).
Equivalent hyphenated names are `--base-schedule`, `--video-shift`, `--audio-shift`, `--sde-eta` and `--res-c2`.
Step count includes the terminal zero, so model-call counts differ between samplers.
These options support FL2VA only. Ref2VA requires Euler, linear, and default shifts.
Compare alternatives on your data; they do not guarantee better quality.

## Dataset

H3 uses the explicit source/target schema below. A target video's embedded soundtrack is the audio target unless `target_audio_directory` supplies a separate basename-matched track; a video with
no audio stream trains as video-only with its audio loss masked. `source_*_directory` fields hold references whose basename matches
each target: controls for target `X` are `X.<ext>` or `X_<n>.<ext>`. A target whose own name ends in `_<n>` and that has no
direct match falls back to the shared prefix, but only over controls no other target claims; contested files are an error.
Relative `control_path`, `control_path_N`, `control_video_path_N`, and `control_audio_path_N`
values in a JSONL always resolve against that JSONL's directory. To combine separately stored video and audio as one
synchronized AV reference, use matching directories:

```toml
[[datasets]]
target_video_directory = "/data/targets"
target_modalities = ["video", "audio"]
source_video_directory = "/data/reference_video"
source_audio_directory = "/data/reference_audio"
source_modalities = ["video", "audio"]
source_video_audio_paired = true
cache_directory = "/data/cache"
target_frames = [39]
```

The three directories must contain basename-matched files. A source directory may contain numbered same-modality
references such as `X_0.png` and `X_1.png`.

- Video reference without audio: declare only `source_video_directory`.
- Audio reference only: declare only `source_audio_directory`.
- Separate video and audio files as one synchronized AV reference: declare both and set
  `source_video_audio_paired = true`.
- The soundtrack embedded in each source video: declare `source_video_directory`, set
  `source_modalities = ["video", "audio"]` and `source_video_audio_embedded = true`; `source_modalities = ["audio"]`
  keeps only that soundtrack. Do not also declare `source_audio_directory`.
- Audio-only reference set (a voice clip and a caption, no image or video reference): accepted for training
  only. The released inference always pairs reference audio with an image or video, so such a LoRA runs off
  the base model's reference statistics; validate it carefully. Inference guards are unchanged: `--reference_audio`
  still requires `--reference_image` or `--reference_video`.

`source_video_audio_mode = "video"`, `"av"`, or `"audio"` explicitly selects the contribution of every matched video in `source_video_directory`. Image sources remain independent. This option requires a video directory and cannot be combined with the embedded/paired flags or the reference-role options below. AV and audio modes cannot also declare a separate source-audio directory. Keep `source_modalities` consistent with the selected contribution: audio mode contributes audio, AV contributes video and audio.

Use `source_reference_modality = "av"`, `"video"`, or `"audio"` for one role across the complete reference bundle, or `source_reference_modalities = ["video", "audio"]` for ordered roles. The fixed and ordered forms are mutually exclusive. Unpaired bundle order is all image matches, then video matches, then audio matches; paired video/audio is one asset after any images. Within a directory, the unnumbered basename comes first, followed by numeric suffix order. An ordered list must match every target's resolved reference count exactly. AV requires a video; visual roles accept images or videos; audio roles accept videos or audio. Audio from a paired asset uses its paired audio file; visual-only selection removes that audio contribution.

Fixed or ordered reference roles cannot combine with `source_modality_probabilities` or per-record `control_modality_N` overrides. Aligned-guide indices refer to the final bundle and must select video assets. Dataset values override `general` values; conflicting inherited fixed/list choices are rejected. An embedded-video project without an explicit contribution mode retains its AV meaning; select audio mode for soundtrack-only references.

Aligned guides always contribute video only, including references explicitly assigned `av`: their embedded or paired audio is ignored with a warning. Use a separate unaligned reference to retain audio conditioning. The dashboard requires an audio VAE only when another target or unaligned reference contributes audio.

If a dashboard project defines both `control_modality` and `control_modalities`, the ordered list takes precedence with a warning and both older fields are cleared. Invalid ordered roles or conflicts with already configured source-reference roles are rejected.

Both caches record which reference files and roles produced them, so swapping, reordering, or editing a reference rebuilds that item under
`--skip_existing`. Changing contribution modes, reference roles, or aligned-guide indices also changes cache identity; rerun both cache commands before training.

Existing video-reference caches require re-encoding. Older embedded-video settings retain AV behavior; select audio contribution explicitly for soundtrack-only references.

A dataset may read its latents from another dataset's cache: `latent_cache_directory` points at that directory while
`cache_directory` keeps the dataset's own text-encoder outputs. It exists for rollout-teacher datasets that share the
student's clips; see [Building the teacher dataset](#building-the-teacher-dataset).

### External aligned video guides

To train a LoRA with an external video aligned to the target timeline, select one or more source-video references with
`aligned_guide_indices`. The selected video is sampled on H3's 24-fps timeline, padded or cropped to the target duration,
and resized to the target bucket before VAE encoding. Its latent rows are packed as clean video conditioning with sigma
`0.999`; they are not included in the loss. The guide is omitted from the Qwen3-VL input, so it contributes only DiT-side
video rows.

```toml
[[datasets]]
target_video_directory = "/data/targets"
target_modalities = ["video"]
source_image_directory = "/data/reference_images" # reference index 0: ordinary Ref2VA reference
source_video_directory = "/data/aligned_guides"   # reference index 1: aligned guide
source_modalities = ["image", "video"]
aligned_guide_indices = [1]
cache_directory = "/data/cache"
target_frames = [124]
```

For directory datasets, indices follow the packed source order: images, then videos, then audio; numbered basename matches
retain their order within each modality. For JSONL datasets, indices follow `control_path_N` order. An aligned entry must
select a visual-only video; its soundtrack is ignored. After VAE encoding, its `(frames, height, width)` latent geometry must
equal the target latent geometry exactly. Re-cache both latents and text outputs after changing the list.
`source_modality_probabilities` is incompatible with aligned guides because the latent and text cache presentations must carry
the same aligned-guide count.

Ordinary video references start at the current reference-media RoPE time and advance that clock. An aligned guide does not
advance the reference clock. Instead, every guide latent at `(t, y, x)` receives the same three-dimensional position ID as the
target latent at `(t, y, x)`. Token values, token tags, conditioning timesteps, and the attention graph are otherwise unchanged.
Relative to packing the same video as an ordinary reference, this removes only the positional offset between the two streams;
it does not add a loss term or expose additional target data. Measure its effect against an ordinary-reference run with the
same data and training parameters. The equivalent inference layout is a full-length guide beginning at pixel frame zero:
`--guide_video 0:/path/to/guide.mp4`.

For modality dropout, provide probabilities in `[av, video, audio]` order:

```toml
source_modality_probabilities = [0.5, 0.25, 0.25]
```

The text cache stores every enabled presentation and training draws one mode per item. The same draw is reused by the trainable,
guidance, and preservation forwards. Video-only removes reference soundtracks; audio-only retains image references as visual
anchors and uses the audio from paired or embedded AV references. Recache text outputs after changing the probabilities. Under `--skip_existing`
the change is detected automatically and the affected caches are rebuilt. Latent caches do not
need to be rebuilt. Every enabled mode must leave at least one reference of some kind, checked when the dataset config is parsed:
a nonzero `video` weight needs an image or video reference. A nonzero `audio` weight needs an image, an audio source, or a video
explicitly declared as paired or embedded AV; a plain `source_video_directory` is visual-only. Audio-only survivors are permitted; the
off-distribution limitation above applies to them. On a reference set that is already audio-only the `audio` mode is the identity — it selects exactly
the same references as `av` — so dropout between those two weights has no effect there.

Reference audio is cropped or zero-padded to a canonical sample count (`temporal_shape`): audio paired with a video reference is
sized to that video's span, while a standalone audio reference is sized to the target's frame count. Reference rows carry no
validity mask, so padding added to a short reference track is
indistinguishable from silence to the model; keep reference audio at least as long as its reference video.

### Qwen control visuals

`qwen_control_directory`, `qwen_control_path`, and `qwen_control_path_N` attach control imagery — pose, depth, edges, sketch —
shown to the Qwen3-VL conditioner as visual context. Matching follows the source-directory rule (`X.<ext>` or `X_<n>.<ext>`);
relative JSONL paths resolve against the JSONL's directory. Images and videos only; at most 9 images and 3 videos per item.
The dashboard dataset row exposes **Qwen Control Directory**. A row may use this directory or per-record
`qwen_control_path[_N]` entries, but not both.

```toml
[[datasets]]
target_video_directory = "/data/targets"
target_modalities = ["video", "audio"]
qwen_control_directory = "/data/pose"
cache_directory = "/data/cache"
target_frames = [39]
```

```json
{"video_path": "clip.mp4", "caption": "a dancer", "qwen_control_path_0": "pose/clip.mp4", "qwen_control_path_1": "depth/clip.png"}
```

| Field | Who sees it | Cost |
| --- | --- | --- |
| `source_*_directory` or JSONL `control_path_N` | pixel-space Ref2VA references: encoded by the VAE and packed as extra **reference rows in the DiT** | latent cache + longer packed sequence |
| `qwen_control_path`, `qwen_control_directory`, … | **only the text conditioner**; carried inside the Qwen presentation as vision-span tokens | text cache only; DiT input layout untouched |

Control spans close the visual prefix — after any keyframes or references, before the caption — continuing the existing
`<Picture N>` / `<Video N>` numbering. `--h3_text_visual_max_pixels` caps their size; control videos sample at
`--reference_video_fps` when set, otherwise at 2 fps, with no VAE preparation or soundtrack, within the 32768-token budget.
Every task accepts them, `t2va` included, and they compose with real Ref2VA references. The text cache fingerprints the control
files (`qwen_control_fingerprint`): any change rebuilds it under `--skip_existing`; latent caches are unaffected.

For CFG-style control dropout, cache with `--h3_qwen_control_dropout` — every item that carries controls also stores a
control-free presentation — and train with `--h3_qwen_control_dropout_rate P`, one synchronized draw per step that feeds the
same presentation to the guidance and base-preservation branches. The twin doubles the text-encoding work and the cached
presentations for those items; a rate above 0 refuses a cache written without the flag.

Note: the released H3 was not trained on control imagery in this channel, so verify control adherence against a prompt-only
baseline before relying on the recipe.

### Loss masks

To restrict video or image loss to selected regions, set `loss_mask_directory` to a directory of masks with matching target
basenames, or set `default_loss_mask_path` as a fallback. A JSONL item may override either with `loss_mask_path` (alias
`video_loss_mask_path`).

- A mask may be a still image, a video, or a frame directory. Still images repeat across the clip; shorter mask
  sequences repeat their last frame. Mask images with alpha use that channel; `loss_mask_use_alpha = true` uses the
  target image's alpha when no external mask exists; `loss_mask_invert = true` reverses the mask.
- White pixels count at full strength, black pixels not at all, grayscale gives weights between 0 and 1. The loss is
  normalized by the sum of mask weights, so softening a mask changes the spatial emphasis, not the effective
  learning rate. `--h3_loss_mask_normalization full` divides by the full latent element count instead, so less
  coverage also means less total gradient.
- During latent caching `--h3_loss_mask_pooling max|average|nearest` reduces pixel weights to the latent grid: `max`
  keeps small regions, `average` keeps their fractional coverage, `nearest` samples without mixing. Changing the
  pooling mode invalidates matching masked latent caches. Masks are aligned with the target crop during caching and
  pooled over H3's 5/17-frame latent windows.

```toml
[general]
resolution = [1344, 768]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true

[[datasets]]
target_video_directory = "/path/to/videos"
target_modalities = ["video", "audio"]
cache_directory = "/path/to/cache"
target_frames = [124, 175, 243, 294, 362]
frame_extraction = "uniform"
```

### Target modalities

`target_modalities` selects which modalities are packed and scored:

| Value | Effect |
| --- | --- |
| `["image"]` | one-frame visual target |
| `["image", "audio"]` | one-frame visual target plus basename-matched `target_audio_directory`; uses `target_frames` for audio duration |
| `["video", "audio"]` | video and embedded audio, or basename-matched `target_audio_directory` |
| `["video"]` | video only; omits audio decoding, caching, and rows |
| `["audio"]` | audio only; needs `target_audio_directory` or `audio_jsonl_file`, and reuses `target_frames` for duration |

An audio-only dataset needs **exactly one** `target_frames` value, and it must be on the `17k+5` grid — the multi-value list in
the example above is video-only. `target_audio_directory` takes same-stem `.txt` captions; `audio_jsonl_file` takes records with
`audio_path` and `caption`.

An audio target may also declare Ref2VA references with `source_image_directory`, `source_video_directory`, and/or
`source_audio_directory`, or with per-record `control_path_N` / `control_video_path_N` +
`control_audio_path_N` / `control_modality_N` in the audio JSONL. That trains video-to-audio with an **arbitrary** conditioning
video (Foley), or audio generation from a reference voice clip plus a visual anchor. Reference composition follows the rule
above. Cache with `--task ref2va` and train with
`--h3_training_mode ref2va`; the packed sequence is `[text | references | target audio]` and no target video rows are emitted.
Reference video length follows the target's `target_frames`, and the RoPE spatial grid comes from the dataset `resolution` (the
same geometry an audio-only cache already records). With visual references, `--vae` is then required for latent
caching even though the target has no video. Audio-target caches are named `<stem>_audio<hash>_…`, where the hash covers the absolute source
path, so an audio file never overwrites a video cache of the same stem and two same-stem audio files from different directories
stay apart in one `cache_directory`.

By default, audio-only training emits no spatial target rows. Add `--h3_audio_only_spatial_tokens` to insert one
zero-initialized spatial DiT token per latent frame and disable loss on those tokens. They still participate in joint attention,
so the packed sequence contains spatial rows without introducing a video target. This changes the training layout and is opt-in;
it is not a memory switch. No video or cache rebuild is needed; temporal length is
derived from the cached audio and `target_frames` geometry.

For an audio-specialized LoRA, include the audio input/output projections as well as attention:

```shell
accelerate launch minimax_h3_train_network.py ... \
  --network_module networks.lora_minimax_h3 \
  --h3_audio_only_spatial_tokens \
  --h3_lora_targets "attention;audio"
```

The ordinary H3 LoRA default covers block attention and MLP projections but not the top-level `audio_patch_proj` and
`final_layer.audio_out`. Add the `audio` target when those input/output projections must be trainable. Selecting only `audio`
produces an endpoint-only adapter. `attention;audio` additionally trains cross-token attention while leaving the MLP projections
frozen.

### Reference and target matrix

Ref2VA reference and target modalities can be mixed across separate `[[datasets]]` entries in one config; see
[`ref2va_modality_matrix.toml`](../examples/minimax_h3/ref2va_modality_matrix.toml). The supported matrix is:

| Reference conditioning | Image | Image+audio | Video | Video+audio | Audio |
| --- | --- | --- | --- | --- | --- |
| image | yes | yes | yes | yes | yes |
| video without soundtrack | yes | yes | yes | yes | yes |
| audio only | training only | training only | training only | training only | training only |
| image + audio | yes | yes | yes | yes | yes |
| paired video + audio | yes | yes | yes | yes | yes |

This is bidirectional across H3's media spaces: any image/video/audio conditioning subset (or text alone under T2VA/Ref2VA
Omni) can train any target column, and different mappings may share one run as separate `[[datasets]]` entries. H3 has one
visual output stream, so image and video are alternative visual target carriers rather than two simultaneous output heads; an
image target uses the one-frame visual latent path. Text remains conditioning rather than a predicted media target.

“Yes” means the cache and packed training layout support the combination (“training only” marks layouts not exposed in released inference); neither implies that every combination was
represented in the released checkpoint.

The released target canvas is a 768-pixel short edge with a 1344×768 area cap; reference videos are sized the same way
(`--reference_video_short_edge`, `--reference_video_max_pixels`), reference images default to a 2048-pixel short edge
(`--reference_image_short_edge`). Other 32-pixel-aligned sizes work but sit outside the released canvas distribution.

## Pre-caching

Both caches are required before training; the trainer never loads a VAE or the conditioner to rebuild a missing one. The two
commands, the `--vae`/`--audio_vae` rules and `--skip_existing` are in [Cache FL2VA latents](#cache-fl2va-latents) and
[Cache FL2VA text embeddings](#cache-fl2va-text-embeddings). This section covers the remaining cache options.

`--task` must match how you intend to train: `t2va` (text only), `i2va` (first frame), `fl2va` (first+last), `l2va`
(last frame), `ref2va`, or `ref2va_omni`. Keyframe tasks take their frames from the target video itself, not from control fields; the exception is conditioned-image
mode (`--h3_image_mode`, below), where the endpoints come from the control images.

For FL2VA conditioned-image training, pass the same `--h3_image_mode first` or `--h3_image_mode first_last` to both cache
commands and use `--task fl2va` for text caching. `h3_image_frame_count` in the dataset, or the CLI override
`--h3_image_frame_count`, selects a `17k+5` target grid and defaults to 5. A still target repeats across that grid;
`multiple_target = true` instead resamples an ordered target-image sequence. The latent and text caches carry the same
source fingerprint, so changed/reordered targets or controls are rebuilt under `--skip_existing` and mismatched cache pairs
are rejected during training. `--h3_text_visual_max_pixels` limits only the images presented to Qwen3-VL.
`--h3_max_caption_tokens N` optionally truncates only the caption while retaining every structural image/video token. Its
default `0` leaves captions unchanged; pass the same nonzero value to text caching and training.

A conditioned-image target may also use a basename-matched `target_audio_directory` with
`target_modalities = ["image", "audio"]`. Set its single `target_frames` value equal to `h3_image_frame_count` so the repeated
visual target and audio target share one temporal grid.

```shell
# First-frame I2V
python minimax_h3_cache_text_encoder_outputs.py \
  --dataset_config dataset.toml \
  --text_encoder /models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --task i2va --device cuda

# First+last frame
python minimax_h3_cache_text_encoder_outputs.py \
  --dataset_config dataset.toml \
  --text_encoder /models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --task fl2va --device cuda

# Last-frame L2V
python minimax_h3_cache_text_encoder_outputs.py \
  --dataset_config dataset.toml \
  --text_encoder /models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --task l2va --device cuda
```

> [!IMPORTANT]
> Regenerate both caches with the same checkout used for training. An `i2va`/`fl2va`/`l2va` run rejects a cache without keyframe rows
> rather than silently training as `t2va`.

Conditioner memory: `--text_encoder_quantization int8`, `nf4` or `nvfp4` quantizes the BF16 checkpoint while loading
(`nvfp4` is calibration-free block-16 W4A16 with BF16 activations); `nvfp4_awq` loads the released pre-quantized file. All
of them reduce GPU residency only: the BF16 checkpoint is still memory-mapped into host address space while weights are
converted. `--h3_text_encoder_blocks_to_stream N` keeps `N` of the 50 frozen language layers in CPU memory and moves them
through a two-layer GPU ring during encoding; requires CUDA, works with BF16, `nvfp4` and `nvfp4_awq`, not with the
bitsandbytes `int8` or `nf4` loaders. The workflow sections show the combination in use.

On a Blackwell GPU with PyTorch 2.10 or newer, `--h3_nvfp4_scaled_mm` additionally quantizes Qwen activations to FP4 and
uses the hardware W4A4 matrix kernel. It applies only to a native `nvfp4_awq` conditioner and fails early on unsupported
hardware. Leave it off when conditioning fidelity matters most: the default path
keeps BF16 activations and uses NVFP4 only for stored weights.

#### Cache controls

| Scope | Options |
| --- | --- |
| Latents and text | `--batch_size` caps the configured batch size. `--num_workers` controls dataset workers. `--keep_cache` retains cache files outside the current dataset. |
| Latents | `--debug_mode` previews dataset items. `--console_width`, `--console_back` and `--console_num_images` control console previews. `--disable_cudnn_backend` disables cuDNN. |
| DINO features | `--dino_batch_size` sets frames per feature extraction batch (default 8). `--num_workers` sets dataset workers. |
| Qwen | `--nvfp4_scaled_mm` is an alias for `--h3_nvfp4_scaled_mm` in text caching, sampling and inference. |

## Training

LoRA reference sections first, followed by specialized LoRA/context/slider/reward trainers. For full-parameter BF16 training, see [Full-parameter BF16 training](#full-parameter-bf16-training); for guidance-distilled checkpoints, see [Training a guidance-distilled model](#training-a-guidance-distilled-model).

### Optimizers

`--optimizer_type` takes any musubi optimizer. AI Toolkit's Automagic v3 is bundled as `Automagic3`:

```shell
accelerate launch minimax_h3_train_network.py ... \
  --optimizer_type Automagic3 --learning_rate 1e-4 --lr_scheduler constant --max_grad_norm 0
```

It adapts the rate itself, so `--learning_rate` is a starting
point and schedulers, warmup and decay are ignored; the adapted rate stays within two decades of it unless `min_lr`/`max_lr` are
passed in `--optimizer_args`. Weight decay defaults to `1e-4`. State costs about one byte per parameter.

For LoRA, `--optimizer_type CAdamW` selects [Cautious AdamW](https://arxiv.org/abs/2411.16085). It applies an
agreement mask between each tensor's current gradient and Adam momentum, normalized by the active fraction; the Adam
moments and decoupled weight decay remain unmasked. Defaults match PyTorch AdamW (`betas=(0.9,0.999)`, `eps=1e-8`,
`weight_decay=0.01`), and can be overridden with `--optimizer_args`. This is a regular, non-fused optimizer and keeps
two Adam moment tensors in the parameter dtype. Use the same optimizer when resuming its saved state.

`--optimizer_type AdamWCWD` is a separate AdamW option with [cautious weight decay](https://arxiv.org/abs/2510.12402):
it applies decay only where the pre-step parameter and Adam update direction agree or either is zero. The Adam update
and moments are unchanged. It has the same defaults and non-fused implementation limits as `CAdamW` above; set
`weight_decay=0` in `--optimizer_args` to disable decay. Resume with the same optimizer selection.

### LoRA targets

Without target-selection options, adapters target attention and feed-forward projections; norms and timestep/modality
calibration stay frozen. Named targeting selects modules without regular expressions:

| Target | Modules selected |
| --- | --- |
| `attention` | QKV and output projections in transformer attention |
| `mlp` | `fc1` and `fc2` in transformer MLPs |
| `audio` | `audio_patch_proj` and `final_layer.audio_out` |
| `video` | `video_patch_proj` and `final_layer.video_out` |
| `token_refiner` | the two text token-refiner blocks |

Pass all targets in one quoted expression, separated by semicolons. A name without a range selects the complete group:

```shell
--h3_lora_targets "attention;mlp;audio"
```

Add `:BLOCKS` to give attention and MLP independent block selections:

```shell
--h3_lora_targets "attention:0-7,24-31;mlp:8-15,32-49;audio"
```

H3 has blocks `0` through `49`. Only `attention` and `mlp` accept ranges. To train both on the last 30 blocks,
use `--h3_lora_targets "attention:20-49;mlp:20-49"`. In a raw exclusion regex, `[0-19]` matches only the single
digits 0, 1 and 9. Named targets deliberately cannot be mixed with raw `include_patterns` or
`exclude_patterns`, which avoids ambiguous precedence. Advanced users may omit the named options and continue using the raw
regex network arguments; those patterns are matched against complete module paths with `fullmatch`, and an include pattern is
an exception to exclusions rather than a universal standalone allow-list.

NoRA (Normalized Low-Rank Adaptation, [Kang et al. 2026, arXiv:2608.31036](https://arxiv.org/abs/2608.31036)) is available
through `--network_args`. `nora=forward` normalizes the columns of `lora_down` for each forward (the saved adapter is an
ordinary LoRA and needs no NoRA code to merge or infer), `nora=init` normalises once at initialisation, and `init=bimi` gives
`lora_down` a block-identity start; set `--network_alpha` equal to `--network_dim`. The default is `nora=off`. When continuing from exported weights, pass `nora=forward` again to continue normalizing on each forward.

### SDS-LoRA

Enable [SDS-LoRA](https://arxiv.org/abs/2606.16454v2) through `--network_args`:

```bash
--network_dim 16 --network_alpha 4 \
    --network_args "sds=True" "sds_warmup_steps=10" "sds_update_phases=5"
```

| Argument | Default | Effect |
| --- | --- | --- |
| `sds` | `False` | Enable SDS-LoRA. |
| `sds_warmup_steps` | `10` | Ordinary LoRA updates before switching to SDS. |
| `sds_update_phases` | `5` | Basis-refresh phases; intervals increase from 1 to this value. |

Uses scale `alpha / sqrt(rank)`. `--max_train_steps` includes warmup and must exceed it.

**Choose rank for the exported size:** lossless standard-LoRA export doubles the training rank after warmup: 16 -> 32, 32 -> 64. No compression or inference-code changes; larger adapters cost more to store and apply. Save dtype rounding still applies.

Resume with `--save_state` and `--resume`, retaining rank, alpha, and SDS arguments. Extending `--max_train_epochs` / `--max_train_steps` on resume is supported (with a warning; the basis-refresh schedule is re-stretched to the new total steps), while shrinking total steps below the checkpoint value is rejected. Exported `--network_weights` cannot resume SDS training.

Linear adapters only. Incompatible with NoRA, `init=bimi`, split adapters, dropout options, `--dim_from_weights`, `--scale_weight_norms`, `--fused_backward_pass`, H3 adapter EMA, `--h3_lora_fused_bf16` and `--h3_convrot_int8_lora_fused`.

### LoKr and LoHa

**Full-matrix LoKr** trains two matrices per selected Linear layer. For attention and MLP in the last 30 blocks, use

```bash
--network_module networks.lora_minimax_h3 \
    --h3_lora_targets "attention:20-49;mlp:20-49" \
    --network_args algo=lokr factor=8
```

`factor` (alias `fraction`, default 8) sets the upper bound for each dimension of the smaller matrix. Each axis uses
the largest divisor within that bound. Both matrices are dense and the update has unit scale, so `--network_dim`
and `--network_alpha` have no effect. `--network_module networks.lokr` also selects this mode.
If preview decoding exhausts host RAM, use `--h3_sample_keep_dit_resident` when the GPU has room for the decoder.
Omit NoRA, LoRA+, SDS, dropout, weight-norm scaling and LoRA-specific fusion flags.
Use `--lora_weight` for H3 inference. To start from an adapter, use `--network_weights FILE --dim_from_weights`
and omit `factor` and `fraction`. To resume optimizer state, use `--resume` with the original settings.

**LoHa** uses the same block ranges and reload options as LoKr. For example, use

```bash
--network_module networks.loha --network_dim 8 --network_alpha 8 \
    --h3_lora_targets "attention:20-49;mlp:20-49"
```

Alternatively, use `networks.lora_minimax_h3` with `--network_args algo=loha`.
LoHa scales the update by alpha divided by rank. Doubling the rank quadruples the number of factor pairs.
Omit `factor`, `fraction`, NoRA, LoRA+, SDS, dropout, custom initialization, weight-norm scaling and LoRA-specific fusion flags.

### Regional compilation

Regional `torch.compile` covers all 50 main blocks and both text-refiner blocks; use `--compile` and optionally
`--compile_auto_cache_size_limit`, `--compile_fallback_to_eager`, or `--inductor_config KEY=VALUE ...`. GPU compilation requires
a working Triton installation; on Windows, install a `triton-windows` build compatible with the installed PyTorch and Python
versions.

### Key options

#### Attention and sparse routing

| Option | Default | Purpose |
| --- | --- | --- |
| `--sdpa`, `--flash_attn`, `--flash3`, `--flash4` | required | Select one attention backend. SDPA needs no additional package; FlashAttention requires its corresponding installation and compatible GPU. Unsupported padded batches fall back to SDPA. |
| `--h3_attn_auto_dispatch` | off | Prefer cuDNN SDPA for large maskless workloads. Requires `--sdpa`. Changes rounding; benchmark first. |
| `--h3_attn_autotune` | off | Time available unmasked attention backends once per exact shape and use the fastest. Requires `--sdpa`; incompatible with `--h3_attn_auto_dispatch`. Masked, block-sparse, and INT8 calls are unchanged. Kernel choice can change rounding. |
| `--h3_int8_attention {off,aux,train}` | `off` | Native INT8-QK forward with BF16/FP16 P×V and an optimized training backward. `aux` affects only the auxiliary forwards — guidance, base-preservation, teacher-matching, and the rollout prefix plus fused teacher/floor/anchor arms — while the trainable forward stays dense; `train` also affects the trainable forward. Requires CUDA, Triton, and head width 128; masked or padded batches use the selected regular backend. Incompatible with `--compile`. |
| `--h3_block_sparse_kv_fraction F` | `0.0` | Block-sparse attention over the packed sequence. Rows are grouped into 128-row blocks, and each query block attends to the top-scoring key blocks by the dot product of their means plus its own block. `0` disables it, `1.0` keeps every block and reproduces dense attention. Requires CUDA (`flex_attention`); the first steps pay a one-time compilation. Masked or padded batches fall back to the dense SDPA path. Selection is an approximation, so results differ from dense attention; validate before a long run. Incompatible with `--h3_int8_attention` and `--compile`. |
| `--h3_block_sparse_threshold F` | `0.0` | Alternative selection rule: keep the highest scoring key blocks until they hold this share of the score mass, instead of a fixed count. Takes precedence over `--h3_block_sparse_kv_fraction`; `1.0` keeps every block. |
| `--h3_miowtion_predictor PATH` | off | Use a frozen Miowtion predictor for learned sparse training attention. Requires positive `--h3_block_sparse_kv_fraction`; incompatible with threshold/manual tile selection. |
| `--h3_block_sparse_start_block N` | `0` | Index of the first main block to run block-sparse; earlier blocks stay dense, keeping their full-sequence mixing exact. |
| `--h3_block_sparse_block_shape T,H,W` | off | Reorder target-video rows into 3D lattice tiles before block-sparse selection, then restore their original order. `T*H*W` must equal the 128-row block size; text, audio, and reference context remains dense. Has no effect without `--h3_block_sparse_kv_fraction` or `--h3_block_sparse_threshold`. |
| `--h3_sparse_router PATH` | off | Use a frozen learned router to sparsify visual-reference self-attention during Ref2VA concept LoRA training. The router is not saved in the LoRA. Requires CUDA, Triton, batch size 1, and an unpadded `ref2va` or `ref2va_omni` batch. |
| `--h3_sparse_exact_blocks N` | `64` | Number of learned 128-row reference blocks kept for each reference query block and head, before temporal neighbours are added. |
| `--h3_sparse_temporal_radius N` | `2` | Always retain reference blocks whose exact per-reference frame spans lie within this temporal radius. |
| `--h3_sparse_data_path {packed,mapped_int64}` | `packed` | Sparse data layout: `packed` favors speed; `mapped_int64` avoids packed Q/K/V copies. |

#### Compilation, kernels, and adapters

Set `MUSUBI_TUNER_H3_PERF_WARN=1` to log unexpected fused-kernel fallbacks once per operation and reason.

| Option | Default | Purpose |
| --- | --- | --- |
| `--compile` | off | Regionally compile all H3 blocks with the selected backend/mode. Compatible with full or partial gradient checkpointing and with block swap; swapped Linear calls stay eager. |
| `--h3_compile_attention {inline,auto,opaque}` | `inline` | With `--compile`, how the attention kernel call is presented to Dynamo. `inline` (the default) traces the kernel call and leaves graph partitioning as without this flag. Details below. |
| `--h3_fused_qk_norm_rope` / `--no_h3_fused_qk_norm_rope` | auto | Use the custom Triton Q/K RMSNorm+RoPE kernel when available outside compiled graphs; the negative flag opts out. It changes BF16 rounding. |
| `--h3_fused_indexed_adaln` / `--no_h3_fused_indexed_adaln` | auto | Fuse main-block RMSNorm with token-indexed AdaLN shift/scale for an eligible frozen LoRA base when Triton is available; the negative flag opts out. Unsupported cases use the regular path. It changes BF16 rounding. |
| `--h3_fused_swiglu` / `--no_h3_fused_swiglu` | auto | Fuse the SwiGLU activation in main and token-refiner feed-forward layers when Triton is available; the negative flag opts out. Unsupported layouts and compiled blocks use the regular path. It changes BF16 rounding. |
| `--h3_fused_elementwise` | off | Apply each main block's AdaLN modulation (`shift + normalized * (1 + scale)`), its two gated residual adds (`hidden + gate * branch`) and the LoRA delta add as single `addcmul` / `add(alpha=)` kernels. Eager mode only (compiled blocks fuse on their own). Details below. |
| `--h3_lora_fused_bf16` | off | Fold the LoRA delta add into eligible bias-free BF16 Linear GEMM epilogues. Dropout, split, biased, quantized, non-BF16, NoRA-forward, and compiled calls use the regular path. BF16 reassociation can change rounding; measure quality and speed before a long run. |
| `--h3_lora_owned_2d` | off | Accumulate unit-scale standard LoRA into its 2-D up-projection output on eligible contiguous 3-D calls, including adapters restored with `--network_weights --dim_from_weights`. Supports BF16 autocast with FP32 adapter weights. Different output dtypes, dropout, split adapters, NoRA, compiled calls and Linear hooks use the regular path; incompatible with SDS-LoRA. |
| `--h3_lora_triton_up_add` | off | Fuse BF16 LoRA up-projection and residual add (`org + (lx @ B^T) * scale`) in a single Triton custom op. Compatible with `--compile`, `--h3_frozen_nvfp4`, biased bases, NoRA-forward, and FP32 adapter weights under BF16 autocast (`rank <= 256`); split adapters, unsupported dtypes, and Linear hooks fall back to the regular path. Incompatible with SDS-LoRA, LoKr/LoHa, and full fine-tuning. |
| `--h3_lora_token_refiner` | off | Also place LoRA adapters on the two text token-refiner blocks, adding eight adapter modules. |
| `--h3_token_refiner_lr_scale SCALE` | `1.0` | Multiply the learning rate of trainable `token_refiner` adapter parameter groups by `SCALE` (must be finite and `> 0`; non-unit values require `--h3_lora_token_refiner`). Preserves per-group ratios such as LoRA+ and weight decay. |
| `--h3_lora_lr_multipliers SPEC` | off | Comma- or semicolon-separated `REGEX=MULT` rules applied to trainable LoRA module names (`lora_unet_blocks_<idx>_...`, `lora_unet_token_refiner_blocks_<idx>_...`). Every rule must match at least one trainable module, no module may match more than one rule, unmatched modules keep `1.0x`, and per-group attributes (LoRA+, weight decay, cosine/warmup scheduler ratios) are preserved. Mutually exclusive with `--h3_token_refiner_lr_scale != 1.0`. |
| `--h3_varlen_padding` | off | Pack key-validity-padded batches into one FlashAttention variable-length call; falls back for unsupported devices or dtypes, unavailable FlashAttention, and pairwise masks. |
| `--fused_backward_pass` | off | LoRA retains accumulated gradients until the final backward of each update. Requires Adafactor, `--max_grad_norm 0`, a single process and no FP16 GradScaler. |
| `--adafactor_triton` | off | Use the Triton BF16 Adafactor fast path with `--fused_backward_pass` and manual learning rate. |

#### Activation checkpointing and offload

| Option | Default | Purpose |
| --- | --- | --- |
| `--h3_swiglu_chunk_rows N` | `0` | Split main-block feed-forward layers into chunks of N sequence rows to reduce peak VRAM. Start with `2048`. Set `MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE=1` to trade extra backward computation for lower activation memory. Incompatible with `--compile`. |
| `--h3_gradient_checkpointing_cpu_offload_pin_memory` | off | Pin CPU-offloaded checkpoint activations to speed up transfers. Requires `--gradient_checkpointing --gradient_checkpointing_cpu_offload` and substantial free system RAM. |
| `--h3_reusable_activation_offload` | off | Reuse pinned CPU checkpoint buffers and prefetch them for backward. Requires `--gradient_checkpointing --gradient_checkpointing_cpu_offload` and sufficient system RAM. |
| `--h3_activation_offload_growth_mib` | `0` | With reusable offload, `4` or `8` bounds buffer growth in MiB; for physical savings above 16 MiB on PyTorch 2.13, add `pinned_max_cached_size_mb:16` to `PYTORCH_CUDA_ALLOC_CONF` before startup (affects pinned-memory caching process-wide). |
| `--gradient_checkpointing_cpu_offload_dtype` | `none` | Wire dtype of the offloaded activations. `fp8_e4m3` quantizes each large bf16/fp16 activation on the GPU (per-tensor scale) before the D2H copy, halving PCIe traffic and pinned host memory. Recomputation then consumes a lossy activation, so gradients differ from an exact run deterministically but not bit-identically. Payloads under 1 MiB, integer/boolean saves, and fp32 activations pass through unquantized. Requires `--gradient_checkpointing --gradient_checkpointing_cpu_offload --h3_reusable_activation_offload`; keep `none` for exactness-sensitive runs. |
| `--h3_gradient_checkpointing_blocks N` | all 50 | Checkpoint only the last N main blocks. This explicit speed/VRAM trade-off requires `--gradient_checkpointing` and resident eager blocks. It can be combined with `--compile` (the eager blocks add one extra compiled variant) but not with block swap, whose streamed weights are only safe to reuse at recompute time. Each eager block retains its full activations, which at video sequence lengths costs several GB per block. Enabling `--h3_fused_qk_norm_rope`, `--h3_fused_indexed_adaln`, and `--h3_fused_swiglu` roughly halves each eager block's retained activation memory. |
| `--h3_gradient_checkpointing_swapped` | off | Checkpoint only streamed blocks and leave resident blocks eager. Requires gradient checkpointing and block swap; incompatible with `--h3_gradient_checkpointing_blocks`. Uses more VRAM to reduce recomputation. |

#### Sampling, timesteps, and loss schedule

| Option | Default | Purpose |
| --- | --- | --- |
| `--h3_shift_video` / `--h3_shift_audio` | `12.0` / `3.0` | Released per-modality flow shifts. Both derive from one shared coordinate; keep the defaults. |
| `--timestep_sampling` | `uniform` | Shape of the shared unshifted schedule. An explicit CLI or TOML selection also applies to image batches when `--h3_image_timestep_sampling auto`; omitting it keeps the automatic image schedule (`krea2_shift`) below. Keep `uniform` unless deliberately testing a different distribution. `sigmoid`, `logsnr`, and `sigma` are non-default alternatives; `shift` with H3's required `--discrete_flow_shift 1` is equivalent to sigmoid sampling. Model-specific dynamic-shift modes are rejected because H3 applies its own video/audio shifts afterward. |
| `--weighting_scheme` | `none` | Optional loss weighting. H3 bounds `sigma_sqrt` inverse-square weighting so that a near-zero draw cannot dominate a batch-1 optimizer step; `cosmap` is intrinsically bounded. |
| `--h3_sigma_sqrt_max_weight` | `10` | Maximum per-sample weight used by `sigma_sqrt`. It preserves extra emphasis at low sigma without the generic unbounded spike and has no effect with the default `none` scheme. |
| `--discrete_flow_shift` | `1.0` | Must stay at the default; H3 applies its own shifts. |
| `--h3_image_timestep_sampling` | `auto` | Image-batch distribution. `auto` uses an explicitly supplied global `--timestep_sampling`, including `uniform`, and otherwise uses the resolution-aware shifted logit-normal (`krea2_shift`) image schedule. `inherit` always uses the global value; a named mode overrides it for images. |
| `--h3_image_flow_shift` | auto | Optional fixed exponential shift applied once to the selected image distribution. When `--h3_image_timestep_sampling` is `auto` with no explicit `--timestep_sampling`, it replaces the resolution-aware shift using the exponential `shift` sampler, preserving the existing ordering relative to min/max timestep bounds. With an explicitly selected distribution such as `uniform`, bounds select the base coordinate and the fixed shift is applied afterward. Omit it for no additional shift; `krea2_shift` otherwise includes its own resolution-aware shift. |
| `--h3_timestep_focus_probability` | `0` | Optional video/AV curriculum: draw this fraction of the uniform base schedule from `--h3_timestep_focus_min` through `--h3_timestep_focus_max` (defaults `0.4` and `0.8`) while retaining full-range samples. It does not alter the image sampler. Requires `uniform` and cannot be combined with min/max timestep clipping. |
| `--num_timestep_buckets` | off | Stratifies base timesteps across an epoch to reduce sampling imbalance. Incompatible with `--timestep_sampling sigma`. |
| `--h3_video_loss_weight` / `--h3_audio_loss_weight` | `1.0` | Weights for video and audio loss. |
| `--h3_loss_balance` | `token` (CLI), `modality` (dashboard) | `token` weights individual elements. `modality` averages each modality separately before applying its weight. |
| `--h3_null_anchor_reuse_empty` | off | Reuse the guidance step's frozen empty-prompt prediction for the null anchor, saving one transformer pass. Requires guidance distillation, `--h3_guidance_null_source frozen`, and positive null-anchor weight; inert otherwise. |
| `--h3_null_anchor_shared_draws` | off | Replay the student's RNG for the frozen null-anchor reference so both use the same conditioning-noise draw. Requires positive null-anchor weight; unused with `--h3_null_anchor_reuse_empty`. |

#### Checkpointing and sample decoding

| Option | Default | Purpose |
| --- | --- | --- |
| `--h3_sample_keep_dit_resident` | off | Keep the DiT on GPU during training-sample decoding to avoid moving its weights to CPU and back. Needs enough VRAM for the decoder beside the model; decode OOM retries with the normal evacuation path. |
| `--async_checkpoint_save` | off | Snapshot periodic checkpoints on CPU, then hash and write them on a background thread. Writes are serialized. The final checkpoint and `--save_state` remain synchronous. |

**Miowtion.** Download the released
[T2VA predictor bundle](https://huggingface.co/Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview), then add the three training flags:

```bash
hf download Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview \
  minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors \
  --local-dir weights/veda
```

```bash
--sdpa \
  --h3_block_sparse_kv_fraction 0.10 \
  --h3_miowtion_predictor weights/veda/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors
```

The released bundle accepts exact 16:9, 9:16, 4:3, and 1:1 grids at latent
lengths 37, 72, or 102. Benchmark step time and VRAM on your target shape; peak VRAM can increase, and the
first run compiles sparse kernels. The predictor stays frozen and is not saved
in or required by the trained LoRA. Its weights remain on CPU and are staged one layer at a time.

**Learned reference sparse attention.** Use a frozen router while training a Ref2VA concept LoRA:

```shell
--h3_training_mode ref2va --h3_sparse_router path/to/h3_sparse_router.pt \
--h3_sparse_exact_blocks 64 --h3_sparse_temporal_radius 2
```

Only attention between visual-reference tokens becomes sparse. Other attention stays dense.
The router must match the transformer and is excluded from the saved LoRA; dense inference needs no router.
Requires CUDA/Triton, batch size 1, and `ref2va` or `ref2va_omni` caches.
Padded/masked sequences, compilation, INT8 attention, Miowtion, mean-scored block-sparse attention,
selective checkpoint keep, and additional visual guides are unsupported.
`--h3_sparse_data_path packed|mapped_int64` selects the sparse data path.

Train a router from compatible precomputed dense-attention records:

```shell
python scripts/train_minimax_h3_sparse_router.py \
  --cache-dir path/to/dense_teacher_records --output models/h3_sparse_router.pt
```

This fitter consumes layer-specific dot-product-router records; it does not collect them.
Records are `sample_NNNNNN.pt`, numbered as `source_index * num_layers + layer_index`, with every layer present.
Each contains `layer`, `query_summary`, `key_summary`, and `teacher_mass`; these are attention records, not ordinary latent caches.
Query/key summaries use `[1, blocks, heads, summary_width]`; teacher mass uses `[heads, query_blocks, key_blocks]`.
Use normalized, rotary-applied Q/K summaries from 128-row blocks, with the configured summary-subblock count.
It saves the best validation checkpoint; `--initial` continues from an existing router.

Alternatively, train directly from paired Ref2VA latent/text caches:

```shell
python scripts/train_minimax_h3_sparse_router_online.py \
  --cache-dir path/to/h3_cache --dit path/to/minimax_h3_transformer.safetensors \
  --output models/h3_sparse_router.pt
```

Use `--validation-cache-dir` for separate validation caches; otherwise a seeded subset is held out.
`--base-precision fp8|bf16` defaults to FP8 and must remain unchanged on resume.
`--resume-state` restores training state but does not select the next records:
use `--train-offset`, `--shard-index`, or `--exclude-shard-index` for a non-overlapping continuation.

For concept-LoRA compensation, add `--h3_sparse_teacher_loss_weight 1.0` to match dense-model predictions.
`--h3_sparse_teacher_only` replaces the ordinary objective; otherwise the loss is additive.
`--h3_sparse_teacher_budgets 8,16,24,32` cycles budgets; use `--h3_sparse_teacher_budget_offset`
when restarting the step count. `--h3_sparse_teacher_eval_only` measures the loss without training.
Compensation adds one dense frozen-model pass and inherits the sparse-path restrictions above.

**`--h3_fused_elementwise`.** The product stays in the fp32 accumulator and is rounded once, so results can differ from the default operation order by BF16 rounding; validate before a long run. Precedence with `--h3_fused_indexed_adaln`: when that Triton kernel accepts the layout it handles the norm+modulation itself and the `addcmul` AdaLN path is bypassed for that call; the gated residual and LoRA fusions of this option remain active.

**`--h3_compile_attention`.** `opaque` wraps the kernel call in `torch.compiler.disable`, so each block compiles to exactly one graph before the kernel and one after it; use it when the compile log shows graph breaks inside the attention call (a FlashAttention binding without `torch.library` fake kernels), which otherwise cascade into small unfusable fragments around every block's kernel. `auto` chooses `opaque` for `--flash_attn`/`--flash3` and `inline` for `--sdpa`. Not combinable with `--compile_fullgraph`, which forbids any graph break; `auto` falls back to `inline` there. Numerics are unchanged: the wrapped call is the same eager kernel and autograd.

#### Shared trainer options

These options supplement the H3 settings above. Run the relevant script with `--help` for accepted values.
Options inherited by a specialized script can be restricted by its training mode.

| Task | Options |
| --- | --- |
| Configuration | `--config_file` reads a TOML file. `--gradient_accumulation_steps` sets microbatches per optimizer update. `--network_dropout` sets neuron dropout for ordinary LoRA. |
| Timestep selection | `--min_timestep` and `--max_timestep` bound the draw on the 0–1000 scale. `--preserve_distribution_shape` uses rejection sampling where supported. `--show_timesteps console` or `image` previews the distribution and exits. |
| Distribution | `--sigmoid_scale` scales sigmoid draws. `--logit_mean` and `--logit_std` parameterize normal draws for samplers such as `logsnr`. `--mode_scale` controls the shared mode distribution. These are sampling controls. H3's shifted-sigma loss weights are `sigma_sqrt` and `cosmap`. |
| Learning rate | `--lr_scheduler` selects the schedule. `--lr_warmup_steps` and `--lr_decay_steps` take step counts or fractions. For compatible schedulers, `--lr_scheduler_num_cycles` controls restarts, `--lr_scheduler_power` the polynomial exponent, `--lr_scheduler_timescale` the inverse-square-root timescale and `--lr_scheduler_min_lr_ratio` the minimum LR fraction. |
| Custom scheduler | `--lr_scheduler_type` names a scheduler class. `--lr_scheduler_args` passes its `key=value` arguments. |
| CUDA | `--cuda_allow_tf32` allows TF32 on supported hardware. `--cuda_cudnn_benchmark` lets cuDNN benchmark algorithms. `--log_cuda_memory_every_n_steps N` logs synchronized step timing and peak memory, which can affect throughput. |
| Compilation | `--compile_backend` and `--compile_mode` select the regional compiler and mode. `--compile_dynamic` controls dynamic shapes and `--compile_cache_size_limit` sets the graph cache limit. `--dynamo_backend`, `--dynamo_mode`, `--dynamo_fullgraph` and `--dynamo_dynamic` configure Accelerate's separate Dynamo integration. |
| Distributed training | For modes that allow multiple processes, `--ddp_timeout` sets minutes, `--ddp_gradient_as_bucket_view` uses gradient bucket views and `--ddp_static_graph` assumes a fixed graph. Full fine-tuning requires one process. |
| Logging | `--log_prefix` prefixes log directories. `--log_tracker_name` names the tracker and `--log_tracker_config` supplies its configuration. `--log_config` records training settings. `--wandb_run_name` names a W&B run. Prefer local authentication over putting `--wandb_api_key` in a shared command. |
| Preview and validation | `--sample_prompts` supplies the prompt file. `--sample_at_first` requests an initial sample. `--sample_every_n_epochs` takes precedence over `--sample_every_n_steps`. `--validate_every_n_epochs` sets the epoch interval for validation. |
| Files | `--save_precision` sets the export dtype. `--save_last_n_checkpoints` limits retained periodic checkpoints and matching states. `--training_comment` adds a note. `--no_metadata` limits metadata to the required fields. |
| Model metadata | `--metadata_title`, `--metadata_author`, `--metadata_description`, `--metadata_license`, `--metadata_tags`, `--metadata_arch` and `--metadata_reso` describe the export. They do not change the model or training resolution. |
| Hub uploads | `--huggingface_repo_id`, `--huggingface_repo_type`, `--huggingface_path_in_repo` and `--huggingface_repo_visibility` configure the destination. `--async_upload` uploads in the background. `--save_state_to_huggingface` includes training state. `--resume_from_huggingface` reads a remote `--resume` location. Keep `--huggingface_token` out of shared configs. |

**Shared parser limits.** H3 training rejects `--split_attn` and `--sage_attn`. The H3 transformer does not
implement `--xformers`. Use `--sdpa` or a supported FlashAttention backend. `--guidance_scale`,
`--img_in_txt_in_offloading` and `--disable_numpy_memmap` are inherited settings for other architectures.

### Saving and resuming

Add `--save_state` alongside `--save_every_n_steps N` or `--save_every_n_epochs N` to give every periodic checkpoint a resumable
`*-state` directory. Resume by pointing `--resume` at that directory, not at its neighboring `.safetensors` LoRA file:

```shell
--resume output/h3_style-step00001000-state
```

`--resume` restores the optimizer, scheduler, dataloader position, RNG streams, epoch, and displayed global step.
The sparse auxiliary objectives (rollout selection and stop sigma, sparse preservation, DOP, guidance probability) draw
from private streams that are not saved; on resume they are reseeded from the restored global stream, so a resumed run
selects a different subset of steps than an uninterrupted one.
`--network_weights output/h3_style-step00001000.safetensors` only initializes LoRA weights for a new run; its optimizer,
scheduler, and step start at zero. ComfyUI and Diffusers key formats are converted, and a file with modules the run does
not target (for example the token refiner without `--h3_lora_token_refiner`) is rejected. `--dim_from_weights` takes the
ranks from that file. Use `--save_state_on_train_end` if only the final state is needed. An incomplete state is
rejected instead of silently restarting at step zero. Add `--autoresume` to select the highest-step complete state matching
`--output_name` in `--output_dir`; an explicit `--resume` path takes priority.

For stock H3 LoRA, `--network_args loraplus_lr_ratio=2` gives the B/up weights twice the A/down learning rate.
In the H3 Training dashboard's Advanced mode, enter `loraplus_lr_ratio=2` in **Extra network args**.
Omit the ratio for one optimizer group or use `1` for separate groups at the same rate. Ratios must be finite and
non-negative. Use `0` only with existing nonzero B weights to train A alone. A zero-initialized, frozen B blocks
gradients to A. Keep the same ratio and network construction arguments when resuming.
Older states created with `--network_weights --dim_from_weights` ignored this argument;
omit it when resuming those states, even if it appeared in the original command, to preserve their optimizer groups.

Experimental fixed-rank [EVA](https://arxiv.org/abs/2410.07170) initializes LoRA A from centered activation SVD and
leaves B zero. Use matching H3 checkpoint, targets, caches and an ordinary single-forward config (batch size 1, no
adapter weights, resume, sampling or validation). For Ref2VA include representative refs, 15–20% zero-ref and varied
sigma. Capture into a new directory, then build standard LoRA weights:

```shell
python minimax_h3_capture_eva.py --config_file calibration.toml \
  --eva_capture_dir output/eva_rows --eva_forwards 40 --eva_rows_per_forward 16 --seed 42 \
  --output_dir output/eva_scratch --output_name eva_capture
python minimax_h3_build_eva.py output/eva_rows output/eva_init.safetensors \
  --rank 64 --alpha 64 --max-rows 640
```

Capture skips updates, excludes padding, and records sigma/reference provenance; inspect the manifest to confirm the mix.
Rows contain training data. Each projection needs more than `rank` independent centered rows; `--max-rows` bounds SVD
memory per projection. Only standard block attention/MLP adapters are supported; fused or bypassed adapters fail capture.
Start training with the same targets and `--network_weights output/eva_init.safetensors --dim_from_weights`.

Add `--async_checkpoint_save` to keep periodic saves off the training thread; see [Key options](#key-options).

For an external save trigger, provide one or both request paths:

```shell
--save_request_file /workspace/save-now.flag \
--save_and_stop_request_file /workspace/save-and-stop.flag
```

Creating the first file (for example, `touch /workspace/save-now.flag`) saves a step checkpoint after the current optimizer
step and continues training. Creating the second finishes the current optimizer step and uses the normal final save path before
exiting. Rank zero detects each request and broadcasts it to the other workers; the file is removed only after a successful save.
With `--save_state`, either request also writes resumable optimizer, scheduler, RNG, and dataloader state; otherwise it saves only
the model checkpoint. Requests received during gradient accumulation wait for the next completed optimizer step.

### Memory and speed

#### LoRA base-weight precision chooser

| Option | Stored weights | Compute / math | Requirements & incompatibilities | When to pick |
| --- | --- | --- | --- | --- |
| Default BF16 | BF16 | BF16 | Highest weight residency | When the BF16 base fits in VRAM or for exact reference numerics |
| `--fp8_base` | FP8 (`block`, `channel`, or `tensor` scale via `--h3_fp8_quantization_mode`) | Dequantized to BF16 by default | Incompatible with `--int8_convrot_base`, `--h3_convrot_int8`, `--h3_frozen_nvfp4` | When you need ~half weight footprint while keeping BF16 compute |
| `--fp8_base --h3_fp8_quantization_mode tensor --h3_fp8_scaled_mm` | Per-tensor scaled FP8 | FP8 tensor cores (`torch._scaled_mm`) with dynamic FP8 input quantization | Requires `--fp8_base` and `--h3_fp8_quantization_mode tensor`; rejected with `block`/`channel` | When your GPU supports FP8 tensor cores and you want FP8 GEMMs instead of BF16 dequantization |
| `--h3_convrot_int8` or `--int8_convrot_base` | ConvRot INT8 (online from BF16 or pre-quantized file) | INT8 (`int8` fwd default) or BF16 (`--h3_convrot_int8_fwd bf16`) | Incompatible with `--fp8_base`, `--h3_frozen_nvfp4`, `--block_swap_granularity layer`; `--h3_adaln_rank 16` applies only to online `--h3_convrot_int8` | When you want INT8 weight residency (~half BF16) with rotated quantization; pre-quantized files skip load-time conversion and shrink AdaLN |
| `--h3_frozen_nvfp4` | Block-16 NVFP4 (AdaLN stays BF16) | Decoded to compute dtype (BF16) for fwd and input grad | Requires `--blocks_to_swap`, `--block_swap_h2d_only`, `--block_swap_granularity block`; incompatible with FP8, ConvRot INT8, and layer streaming | Experimental: lowest frozen weight footprint when using whole-block H2D streaming |

#### Block swap and activation checkpointing chooser

| Mechanism | Scope | Requirements & constraints | Trade-off |
| --- | --- | --- | --- |
| LoRA H2D-only swap (`--blocks_to_swap N --block_swap_h2d_only --block_swap_ring_size 2`) | Frozen base weights (LoRA, learned context, slider, VA-Judger) | Requires `--gradient_checkpointing`; `N` up to 48 for `block` granularity; add `--use_pinned_memory_for_block_swap` when pinned host RAM fits | Streams base weights H2D only without D2H writeback |
| Layer granularity (`--block_swap_granularity layer`) | Frozen base `Linear` layers | LoRA only; allows all 50 blocks; incompatible with `--h3_convrot_int8`, `--int8_convrot_base`, `--h3_frozen_nvfp4`, `--h3_checkpoint_keep` | Fits tighter VRAM budgets at the cost of finer-grained transfers |
| Full-FT trainable ring (`--block_swap_trainable_ring --use_pinned_memory_for_block_swap --block_swap_ring_size 2`) | Trainable BF16 weights | Full-FT only; requires `--blocks_to_swap`, `--gradient_checkpointing`, `--fused_backward_pass`, pinned host RAM; do not pass `--block_swap_h2d_only` | Coalesced bidirectional transfers with pinned CPU masters |
| `--h3_gradient_checkpointing_swapped` | Checkpoints only swapped blocks; keeps resident blocks eager | Requires `--gradient_checkpointing` and `--blocks_to_swap > 0`; incompatible with `--h3_gradient_checkpointing_blocks` | Uses extra VRAM on resident blocks to skip their backward recomputation |
| `--h3_reusable_activation_offload` (+ optional `--h3_activation_offload_growth_mib {4,8}` and `--gradient_checkpointing_cpu_offload_dtype fp8_e4m3`) | Reuses pinned CPU buffers and prefetches offloaded activations in reverse block order | Requires `--gradient_checkpointing` and `--gradient_checkpointing_cpu_offload`; incompatible with `--h3_checkpoint_keep`, `--h3_audio_preservation_loss_weight`, `--h3_attention_cache_blocks` | Reduces allocator churn and D2H/H2D wait on long video sequences (`fp8_e4m3` halves host RAM/PCIe at lossy recompute) |

The following options reduce different parts of model-weight residency. They are not all required, and some combinations are
mutually exclusive.

```shell
  --h3_convrot_int8 --h3_convrot_int8_fwd bf16 --h3_adaln_rank 16
```

| Option | Purpose |
| --- | --- |
| `--h3_frozen_nvfp4` | Quantize each block attention QKV/output and MLP FC1/FC2 frozen weight to NVFP4 while loading a dense checkpoint; AdaLN remains BF16. Requires H2D-only whole-block LoRA streaming (`--blocks_to_swap`, `--block_swap_h2d_only`, `--block_swap_granularity block`); layer streaming and FP8/ConvRot INT8 are unsupported. Forward and input gradients decode weights to the compute dtype. |
| `--h3_convrot_int8` | Quantize the released BF16 checkpoint to ConvRot INT8 at load. Rejects `--fp8_base` and `--int8_convrot_base`. |
| `--h3_convrot_int8_fwd bf16` | Default `int8`. `bf16` evaluates the matmul in BF16 without changing stored weights; benchmark both on the target GPU. |
| `--h3_convrot_int8_bwd int8` | Default `bf16`. INT8 input-gradient path; incompatible with `--h3_convrot_int8_fwd bf16`, which leaves no rotated activations. With `--h3_convrot_int8` it requires Triton; on a pre-quantized `--int8_convrot_base` it falls back to `torch._int_mm` and then to a dense matmul. |
| `--h3_convrot_int8_fused_bf16_dequant` | Opt-in fused INT8-to-BF16 dequantization for input gradients. Requires online `--h3_convrot_int8`, INT8 forward and BF16 backward. Uses the regular dequantization for unsupported tensors or without CUDA/Triton. |
| `--h3_convrot_int8_lora_fused` | Fuse LoRA application into supported ConvRot INT8 linear calls. Requires an INT8 ConvRot base (online or pre-quantized), `--h3_convrot_int8_fwd int8`, `--h3_convrot_int8_bwd int8`, and triton. |
| `--fp8_base` | Scaled FP8. `--h3_fp8_quantization_mode` selects `block` (default, finest), `channel`, or `tensor`. |
| `--h3_fp8_scaled_mm` | Compute FP8-base `Linear` forwards on FP8 tensor cores via `torch._scaled_mm` with per-tensor scales and dynamic input quantization, instead of dequantizing weights to BF16. Requires `--fp8_base` and `--h3_fp8_quantization_mode tensor` (`block` and `channel` modes dequantize to BF16 and are rejected). |
| `--int8_convrot_base` | Load the released pre-quantized checkpoint instead of quantizing at load (see below). |
| `--h3_adaln_rank 16` | Replace full AdaLN projections with rank-16 factors. Incompatible with a pre-quantized `--int8_convrot_base`. |
| `--h3_checkpoint_keep {none,attention,qkv,adaln,mlp}` | Trade activation memory for recompute under `--gradient_checkpointing`. The default `none` uses plain checkpointing. The supported speed recipe is `--sdpa --h3_checkpoint_keep attention`, which retains fused SDPA outputs. `qkv`, `adaln`, and `mlp` retain additional projections. Details below. |

**`--h3_checkpoint_keep`.** Use `--sdpa --gradient_checkpointing --h3_checkpoint_keep attention` for attention-only selective activation checkpointing. It retains more activation memory than plain checkpointing. Higher modes retain the outputs named in the option table and include the lower modes. Selective checkpointing requires a visible fused attention kernel and is incompatible with checkpoint CPU offload, `--compile`, `--h3_int8_attention train`, block-sparse attention, layer-granularity swap, and fused ConvRot LoRA for `qkv`, `adaln`, or `mlp`.

**`--h3_attention_cache_blocks N`.** Caches dense attention output/LSE for the first `N` checkpointed main blocks to skip attention recomputation with `--sdpa` or `--flash4` (default `0`, disabled; works with trainable ring too). Requires `--gradient_checkpointing` without `--gradient_checkpointing_cpu_offload` or `--h3_checkpoint_keep`; incompatible with `--compile_fullgraph`, `--h3_int8_attention train`, `--h3_attn_autotune`, sparse attention, and (with `--flash4`) `--h3_varlen_padding` or `--h3_attn_auto_dispatch`.

**`--h3_linear_cache_blocks N` (`--h3_linear_cache_mode {out_fc2,fc1,ffn_out,all}`, `--h3_linear_cache_max_ram_gib G`).** Opt-in checkpoint-owned linear output cache for BF16 full fine-tuning (`minimax_h3_train.py` only; default `0`, disabled). Offloads selected linear projection outputs for the first `N` checkpointed main blocks to reusable pinned host slabs on an async D2H stream during forward and prefetches them one block ahead into a two-slot GPU staging ring during backward, skipping recompute GEMMs with exact BF16 backward math. `--h3_linear_cache_mode` selects `out_fc2` (`out_proj` + `fc2`, lowest host RAM), `fc1`, `ffn_out` (`out_proj` + `fc1` + `fc2`, default), or `all` (`qkv_proj` + `out_proj` + `fc1` + `fc2`). `--h3_linear_cache_max_ram_gib` (default `0`, unlimited) caps per-pass offloaded bytes so excess projections fall back cleanly to normal recomputation. Requires `--gradient_checkpointing` without `--gradient_checkpointing_cpu_offload` or `--h3_checkpoint_keep`; incompatible with LoRA, `--compile_fullgraph`, chunked FFN/SwiGLU, and `--h3_quartet2_ffn` (with `--h3_attention_mxfp8`, only `--h3_linear_cache_mode fc1` is supported).

**`--h3_bf16_tma_dw`.** Opt-in SM120 BF16 TMA weight-gradient kernel (`128x128x32`, `minimax_h3_train.py` only; default off). Accelerates backward weight gradients (`dW`) for eligible main-block BF16 projections (`qkv_proj`, `out_proj`, `fc1`, `fc2`) on token lengths `>= 1808` (automatically falling back to standard cuBLAS `matmul` on smaller token counts) and composes with `--h3_linear_cache_blocks`, `--h3_attention_mxfp8`, and `--h3_quartet2_ffn` (accelerating BF16 tail blocks). Incompatible with `--compile_fullgraph` and `--h3_checkpoint_keep qkv/adaln/mlp`.

To train against the released pre-quantized transformer instead, pass it with `--int8_convrot_base`:

```shell
accelerate launch minimax_h3_train_network.py \
  --dit /models/MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --int8_convrot_base --sdpa --mixed_precision bf16 \
  --dataset_config dataset.toml \
  --network_module networks.lora_minimax_h3 \
  --network_dim 16 --network_alpha 16
```

`--h3_convrot_int8_fwd {int8,bf16}`, `--h3_convrot_int8_bwd`, and the fused ConvRot LoRA path also apply to this
pre-quantized base, whose compact AdaLN projections are already baked in.

Generic LoRAs passed through `--base_weights` are merged into the frozen base at load, including a pre-quantized ConvRot base.
With `--h3_frozen_nvfp4`, this load-time merge happens before packing. Merging directly into already packed NVFP4
weights is unsupported; use a load-time merge or attach the adapter as a separate runtime module.

`--h3_overlay_weights` applies a LoRA as a separate frozen module instead of merging it: base weights are not modified, so
it also works on an INT8 ConvRot base. The overlay is excluded from the optimizer and from saved checkpoints, and is active
on all forwards by default, including previews and the base-preservation reference. Add `--h3_overlay_training_only`
to disable it during previews while retaining the learned LoRA. Training and data-loss validation keep it active;
`--h3_validate_without_overlay` (requires `--h3_overlay_training_only`) also disables it for the whole validation pass.
`--h3_overlay_weights_multiplier` (default `1.0`, negative allowed) scales its delta. Incompatible with full fine-tuning.

`--h3_adaln_rank` excludes the reduced AdaLN projections from quantization, so it composes with FP8 and with ConvRot INT8.

Block swapping streams frozen weights from host memory. It is valid only while the base is frozen:

```shell
  --blocks_to_swap 40 \
  --block_swap_h2d_only \
  --block_swap_ring_size 2
```

With pinned block-level H2D-only swap, H3 splits weights automatically when this reduces allocation padding.
See [Start FL2VA training](#start-fl2va-training) for host RAM estimates. If RAM is limited, omit `--use_pinned_memory_for_block_swap`.
`--block_swap_granularity layer` streams individual Linear layers and supports all 50 blocks at the cost of more transfers. It

cannot be combined with `--h3_convrot_int8` or `--int8_convrot_base`. Add
`--gradient_checkpointing_cpu_offload` when sequence length would otherwise exceed VRAM, and set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation (on torch builds that warn it is deprecated,
also set the alias `PYTORCH_ALLOC_CONF` — some builds read only one spelling, so setting both is the safe form). On hosts whose CPU also stages block-swap
transfers, `KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE` keeps idle worker threads from spinning against the loader threads.

For limited VRAM on a host with enough RAM for the BF16 checkpoint and swapped blocks, the loader can reduce and quantize
weights while placing swapped blocks on CPU:

```shell
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True accelerate launch minimax_h3_train_network.py \
  --dit /models/MiniMax-H3/diffusion_models/minimax_h3_fl2va_bf16.safetensors \
  --dataset_config dataset.toml \
  --network_module networks.lora_minimax_h3 \
  --network_dim 16 --network_alpha 16 \
  --sdpa --mixed_precision bf16 --gradient_checkpointing \
  --h3_adaln_rank 16 \
  --h3_convrot_int8 --h3_convrot_int8_fwd bf16 \
  --blocks_to_swap 48 --block_swap_h2d_only --block_swap_ring_size 2 \
  --optimizer_type AdamW8bit --learning_rate 1e-4 \
  --max_train_epochs 10 --save_every_n_epochs 1 --save_state --autoresume \
  --output_dir output --output_name h3_style
```

If this configuration exceeds available VRAM, keep `--blocks_to_swap 48` — the maximum without layer granularity, which is
rejected here because it bypasses the ConvRot INT8 forward — and use `--block_swap_ring_size 1`, trading throughput for lower
device residency. Block-swap loading materializes CPU-master copies only for swapped blocks, so `--blocks_to_swap` affects both
host and device residency.

For CPU-offloaded checkpoint activations, `--h3_reusable_activation_offload --gradient_checkpointing_cpu_offload_dtype fp8_e4m3`
uses one byte per converted element instead of two for BF16. Total RAM also depends on buffer capacity, scales and unconverted tensors.

DataLoader tuning affects cache delivery, not transformer compute. Increase `--max_data_loader_n_workers` only when storage or
CPU loading leaves the GPU idle; `--persistent_data_loader_workers` avoids restarting those workers each epoch, and
`--dataloader_prefetch_factor N` controls queued batches per worker. `--dataloader_pin_memory` enables pinned batch buffers and
non-blocking device copies, but consumes locked host RAM.

**`--h3_batched_microbatch`.** Run the plain data objective for a multi-item batch through one shared forward: each
item's text block is padded to the batch maximum (pad rows are attention-masked and excluded from every loss), the packed
rows are stacked on the batch axis, and the per-item losses average into one backward. The per-dataset `batch_size` is the
micro-batch size. Best suited to image datasets with uniform or batched shapes. Long video batches are
grouped by exact text token count: each group runs without padding and keeps the fast attention kernels, while
items whose lengths all differ run one forward each. Steps that are not the plain objective (auxiliary branches, caption dropout, per-frame sigma jitter) and batches with
incompatible packed layouts automatically use the ordinary per-item loop.

### Training modes

Extension, keyframes, and masking add or pin conditioning rows. Keyframes, masking, and `per_row_sigma` extension also combine
with `--h3_training_mode ref2va` / `ref2va_omni` and their reference caches; other target-derived conditioning needs a `t2va`
cache. Observed-modality training and the two jitters place no
conditioning rows and work with any cache. For observed-modality training,
`target_modalities = ["video", "audio"]` is required and each target video must contain its synchronized soundtrack — an audio-only dataset has no
video rows to observe, so `--h3_observed_modality` cannot be used with it. Conditioning an audio target on video is still
possible through Ref2VA references instead, which supply an arbitrary conditioning video rather than the target's own track; see
[Dataset](#dataset). The observed modality remains in the packed attention sequence but its
loss weight is forced to zero, so only the trained modality receives direct supervision; the two modalities still share
H3's attention parameters.

| Option | Trains |
| --- | --- |
| `--h3_observed_modality {video,audio,random}` | Video-to-audio, audio-to-video, or one adapter covering both plus joint |
| `--h3_extension_video_frames N` / `--h3_extension_audio_latents N` | Continuation from an observed prefix. Counts are in **latent** units and each must be shorter than its target; the two are independent, so setting one leaves the other generated in full. Under Ref2VA only the `per_row_sigma` route is supported |
| `--h3_extension_probability P` | Train the extension recipe on a synchronized random fraction of steps; the rest train the plain objective. Requires the extension flags. `1` (default) applies it every step |
| `--h3_keyframe_anchors first,11,last` / `--h3_keyframe_random_count N` | Interpolation from arbitrary target-frame guides. Supports FL2VA/`t2va` and Ref2VA/Ref2VA-Omni caches with video targets |
| `--h3_guide_specs "0:2:4;21:0:8"` | Ref2VA target-derived video/audio guides as `pixel_start:video_latents:audio_latents`. Separate guides with `;`; negative starts count from the end. Visual starts must lie on a cached video VAE-window boundary and audio starts must be multiples of 3 pixel frames. Guide rows are pinned and excluded from loss |
| `--h3_mask_mode {off,box,border,segment,dataset}` | Inpainting, outpainting, temporal infilling from a procedural mask, or the region the dataset authored. `off` is the default. Also available under Ref2VA |
| `--h3_mask_probability P` | Train the masked recipe on a synchronized random fraction of steps; the rest train the plain objective. Requires `--h3_mask_mode` or `--h3_mask_audio`. `1` (default) applies it every step |
| `--h3_frame_sigma_jitter 0.2` | Spreads target-frame noise levels across the schedule in one step. Supported by native T2VA/I2VA/FL2VA/L2VA/Ref2VA caches, including guidance-consistent loss, and skipped for images; cannot be combined with in-target observed-row options or sigma-dependent loss weighting; `0` disables it |
| `--h3_spatial_density_jitter 0.2` | Perturbs the area normalization of the spatial RoPE grids each step, drawn log-uniformly from `[1/1.2, 1.2]`, so fixed-resolution data still trains a range of token spacings. One factor covers every grid in the packed sequence; `0` disables it |
| `--h3_caption_dropout_rate 0.1` | Trains the unconditional branch; requires `--cache_guidance_empty` |

Extension, keyframes, and masking all claim the observed rows, so **only one may be active on a step**.

**Mixing recipes.** `--h3_mask_probability` and `--h3_extension_probability` turn the choice into one categorical draw per
optimizer step. The draw is shared by every item of the batch, by the guidance and preservation branches, and across distributed
ranks. Setting both allows masking and extension in the same run, provided the two probabilities sum to at most `1`; the draw
selects at most one of them per step and the remainder trains the plain objective. No loss is rescaled by its probability.
`h3/recipe_mask_active` and `h3/recipe_extension_active` are logged only once a probability below `1` is set.

**Observed modality.** The observed side is pinned to the noise level the release already uses for conditioning of that kind.
Datasets must cache both modalities. `random` redraws the task each step; validation then reports `val/joint`, `val/v2a`, and
`val/a2v` separately.

**Extension.** `--h3_extension_route` chooses the presentation: `condition_rows` (default) duplicates the context as clean rows,
matching the released keyframe contract but costing sequence length; `per_row_sigma` pins it in place with no extra tokens, at the
cost of intra-block noise levels the released weights have not seen. The observed span is removed from the loss. Under
`--h3_training_mode ref2va` / `ref2va_omni`, `condition_rows` is rejected: duplicating the context needs packer support the
Ref2VA layout does not have, so pass `--h3_extension_route per_row_sigma`.

**Keyframes.** Entries are `first`, `last`, or a latent frame index; negative indices count backward from the final latent
window. Anchors stay in the loss, matching the released contract.
`last` is the final *pixel* frame, not the same anchor as the integer `frames - 1`. A `t2va` cache is text-only, so the
conditioner never sees the frames those anchors pin; cache with `--h3_keyframe_visuals first,11,last` (opt-in, `--task
t2va` only, entries are decoded *target-video* frames) to present them to Qwen3-VL as picture spans ahead of any Qwen control
spans, restoring the visibility the released `i2va`/`fl2va`/`l2va` presentations have. The list is part of the text-cache
identity, so changing it rebuilds the cache under `--skip_existing`; latent caches and DiT rows are untouched, and a run whose
anchors name other frames than the cache presents is only warned about, once.
Under Ref2VA/Ref2VA-Omni, target-derived guide rows follow the ordinary reference rows and share the target timeline, while
Qwen3-VL continues to see the cached ordinary references. This combines global references with timeline anchors without
re-caching. It requires a video target; audio-only targets cannot supply guide frames.

**Video/audio guides.** `--h3_guide_specs` extends the same Ref2VA layout to a short video span, an audio span, or both at one
pixel-frame origin. In `0:2:4`, `0` is the decoded target frame, `2` is the number of clean target video latents, and `4` is the
number of clean target audio latents. Use zero for an absent stream. Multiple `;`-separated guides are packed in order after
ordinary references; visual rows use conditioning sigma `0.999`, audio rows use `1.0`, and only the original target rows are
returned to the loss. A negative origin counts backward from the decoded target end. Since training reads pre-cached target
latents rather than decoding and re-encoding a new subclip, a visual origin must be one of H3's VAE-window boundaries
(`0,1,5,9,...`); an audio span must start on its cached 40-Hz boundary, which occurs every three 24-fps pixel frames. The total span must fit the target. This option requires AV caches
when its audio length is non-zero and currently applies to `ref2va` / `ref2va_omni`, not FL2VA.

`--h3_guide_specs` extracts sparse video and/or audio spans from the cached target. `aligned_guide_indices` instead reads an
external visual-only video, normalizes it to the complete target geometry, and assigns it the complete target position grid.
Aligned external guides currently begin at target frame zero and cannot carry audio.

**Masking.** Masks are drawn per step, so the occlusion distribution changes without re-caching. Masks combine with `t2va` and
`ref2va`/`ref2va_omni` caches; `i2va`/`fl2va`/`l2va` caches reject observed rows. Under Ref2VA the observed rows are pinned
inside the target block, the reference rows keep their own conditioning noise level, and neither is scored.
`--h3_mask_min_fraction` and `--h3_mask_max_fraction` bound the generated fraction of **each masked axis**, defaulting to `0.25`
and `0.75`; `--h3_mask_audio` also hides a run of audio latents. Masks are reduced to the
`(1, 2, 2)` patch grid and a patch counts as generated when any latent inside it is, so at small latent resolutions a wide
fraction range can leave nothing observed.

A conditioning mask is not a loss mask: it says which pixels the model *observes* as clean context, while `loss_mask_directory`
and friends say which pixels are *scored*. Both may be set; the effective loss is their intersection.

**Dataset masks.** `--h3_mask_mode dataset` reads the observed region from the dataset instead of drawing one, for segmentation
maps, mattes, or hand-drawn regions.

| Field | Behavior |
| --- | --- |
| `conditioning_mask_directory` | Directory of mask images matched to targets by basename, exactly one per target |
| `conditioning_mask_path` | Per-record alternative in an image or video JSONL, resolved against the JSONL's directory; setting it together with the directory is an error |

Masks are still images (`png`, `jpg`, …), read as luma: pixels above `127` are **observed context**, everything else is the
region to generate. The same plane applies to every frame; video masks are not supported. The mask is resized to the
item's bucket resolution with nearest-neighbour sampling and no antialiasing (aspect ratio is not preserved, since a mask is
authored against its target), then reduced to latent cells: a cell is observed only when every pixel inside it is, which keeps
the region boundary on the generated side just as the patch reduction does. Masks are applied to the packed rows at train time,
so adding, editing, or removing one needs no re-cache.

Downstream the behavior is identical to a procedural mask, with four differences. `--h3_mask_min_fraction` /
`--h3_mask_max_fraction` do not apply. A mask that reduces to all-observed or all-generated is warned about once, naming the
item. `--h3_mask_audio` stays procedural: dataset masks are video-only, and declaring one on an audio dataset is an error. The
observed rows are shared by the whole batch, so a batch whose items carry different masks is rejected; use `batch_size = 1`. A
config that declares masks under a procedural mode, or selects `dataset` without them, is rejected when the dataset config is
parsed.

```toml
[[datasets]]
target_video_directory = "/data/clips"
target_modalities = ["video", "audio"]
conditioning_mask_directory = "/data/masks"   # clip_01.mp4 -> clip_01.png, white = observed
batch_size = 1
```

### Auxiliary objectives

Guidance distillation and active base preservation add no-gradient transformer forwards over the packed sequence, so their cost
grows with sequence length and is larger for reference-conditioned batches. Rollout supervision adds both: no-gradient forwards
to reach the state, and one gradient-carrying forward per supervised state. CREPA reuses features from the main forward and does
not add a complete H3 forward.

Every objective here is off unless its flag is given; a run that names none of them trains the plain objective.

| Option | Purpose |
| --- | --- |
| `--h3_guidance_distillation_scale S` | Guidance-consistent objective using cached empty-text conditioning at scale `S`. `--h3_guidance_loss_form` selects `normalized` or `contrastive`; for the same predictions and scale, the contrastive form is `S²` larger. |
| `--h3_guidance_scale_range 2.5,3.5` | Draw the distillation scale uniformly in `[LOWER, UPPER]`, once per micro-batch sample and step, instead of pinning one value; the adapter then learns a family of guidance strengths rather than a single point. Replaces `--h3_guidance_distillation_scale` and is rejected alongside it. Details below. |
| `--h3_guidance_distillation_probability 0.5` | Evaluate the empty-conditioning branch on a synchronized random fraction of batches, skipping its extra forward on the rest, and scale the guidance correction by `1 / probability`. `1` (default) applies the objective every batch; smaller values preserve the expected loss, but rare larger corrections are not optimizer-equivalent to applying the dense objective every step. |
| `--h3_guidance_loss_schedule {sigma,constant}` | `sigma` (default) scales guidance from `1` at the clean endpoint to the configured value at maximum noise, independently for video and audio. `constant` retains the configured scale everywhere. |
| `--h3_guidance_null_source {live,frozen}` | `live` (default) evaluates the null-conditioning branch with the trainable adapter active, so that branch drifts along with training. `frozen` disables the adapter for that forward only, giving the guidance correction a fixed base-model anchor. Requires a network that supports runtime disabling; it replaces the existing empty forward rather than adding one. |
| `--h3_fuse_frozen_teachers` | Opt-in for runs that use both `--h3_guidance_null_source frozen` and base preservation. It batches the active empty-guidance and preservation teachers into one forward when their cached text layouts match, otherwise it safely uses the sequential path. It may increase transient teacher memory. |
| `--h3_guidance_cfg_zero` | CFG-Zero* rescale of the null branch before the guidance form is applied: per sample and per modality, `alpha = <conditional, null> / (‖null‖² + 1e-8)` projects the null field onto the conditional one, so a null branch orthogonal to the conditional field collapses instead of being extrapolated away from. |
| `--h3_base_preservation_loss_weight 0.02` | Starting value. Penalizes drift from the frozen base's prediction and anchors to whichever base is loaded, quantized or not. |
| `--h3_base_preservation_probability 1.0` | Evaluate preservation on a synchronized random fraction of batches and scale active losses by `1 / probability`. `1` applies the objective every batch; `0.25` evaluates it on a quarter of them at four times the weight. |
| `--h3_audio_preservation_loss_weight 0.0` | Data-free `[text \| audio]` base-preservation MSE weight for image-only or silent LoRA training; `0` disables it. Runs one trainable and one frozen synthetic audio arm fused with the primary forward (or in a separate fused pass after rollout/fused-teacher steps). Incompatible with `--h3_reusable_activation_offload` and `--h3_sparse_teacher_eval_only`; combining with `--h3_fuse_frozen_teachers` or `--h3_rollout_supervision` under `--blocks_to_swap` requires `--block_swap_h2d_only`. |
| `--h3_audio_preservation_probability 1.0` | Evaluate the audio preservation arm on a synchronized random fraction of batches and scale active losses by `1 / probability`. |
| `--h3_audio_preservation_frames 56` | Valid `17k+5` frame count sizing the synthetic audio window (`56` gives 93 audio latents). |
| `--h3_guidance_null_anchor_weight 0.0` | Penalizes movement of the EMPTY-prompt prediction away from the frozen base's, weighted by this value, and leaves the prompted prediction free; unlike `--h3_base_preservation_loss_weight` it does not pull the prompted branch and so does not fight the data term directly. Details below. |
| `--h3_guidance_null_anchor_probability 1.0` | Evaluate the null anchor on a synchronized random fraction of prompted steps and divide the active term by it, so the expected gradient is the dense anchor's at a fraction of its two forwards a step. Reported as `h3/null_anchor_active`. |
| `--h3_guidance_null_anchor_sigma_min 0.0` | Evaluate the null anchor only on prompted steps whose shifted video sigma (batch mean, and the mean over frames under `--h3_frame_sigma_jitter`) is at least this value; below it the anchor forwards are skipped. Not rescaled. Reported as `h3/null_anchor_active`. Needs the anchor weight above `0`. |
| `--h3_soar_weight 0.0` | SOAR correction loss; `0` disables it. Uses one detached step of the current model and extra trainable forwards at re-noised states. See [SOAR correction training](#soar-correction-training). |
| `--h3_soar_aux_points 1` | Number of re-noised correction states per data step. Each adds a trainable forward. |
| `--h3_soar_rollout_steps 20` | One detached Euler step descends by `1 / N` in the shared unshifted sigma coordinate. |
| `--h3_rollout_supervision` | Supervise the adapter at states reached by its own sampler, against a privileged frozen teacher. Requires `--h3_rollout_teacher_config`. See [Rollout supervision](#rollout-supervision). |
| `--h3_rollout_teacher_config teacher.toml` | Dataset config for the teacher: the same clips and captions as the training set, with extra information about each clip in its cache. Its privilege channel is validated before the model loads. |
| `--h3_rollout_steps 2` | No-gradient Euler steps taken from pure noise to reach the supervised state. Default `2`. |
| `--h3_rollout_window 1` | Supervised states taken from the stop sigma onward, on the same step size. Each one adds a gradient-bearing student forward and a no-gradient teacher forward, so this is the parameter that governs cost. Default `1`, maximum `3`. Above `1`, a window whose stride exceeds the drawn stop sigma puts several sub-steps on the same floor value, which supervises one state repeatedly. |
| `--h3_rollout_probability 0.5` | Fraction of steps that take the rollout path; the rest train normally. `1` applies it every step. Default `0.5`. |
| `--h3_rollout_inactive_supervision {off,teacher_velocity,teacher_gap,teacher_match}` | Optional supervision for prompted video steps where the on-policy rollout is inactive. `teacher_velocity` matches the privileged teacher's video prediction. `teacher_gap` matches the student's prompt-minus-empty field to the teacher's prompt-minus-empty field and requires guidance-empty teacher caches. `teacher_match` replaces the data objective with a decomposed video teacher target plus the ordinary audio target. Default `off`. |
| `--h3_rollout_inactive_weight 1.0` | Positive weight for inactive supervision. It scales the additive video term in velocity/gap modes and the whole joint replacement, including its ordinary-audio component, in teacher-match mode. It is not divided by either branch probability. |
| `--h3_rollout_inactive_probability 1.0` | Independent probability in `(0, 1]` for applying inactive supervision after an on-policy rollout step has not been selected. |
| `--h3_teacher_ema_decay 0` | Fixed EMA decay in `(0, 1)` for a frozen copy of the trainable LoRA used only by privileged depth-zero inactive teacher arms. `0` disables it. |
| `--h3_rollout_teacher_match_sigma_max 0.75` | Highest unshifted base sigma that uses the privileged teacher in `teacher_match`. Above it, the frozen teacher uses the student's own presentation as a preservation target. |
| `--h3_rollout_teacher_match_dc_weight 1.0` | Weight of the per-channel DC residual on privileged teacher-match steps. Preservation steps always use `1`. |
| `--h3_rollout_teacher_match_mag_weight 1.0` | Weight of the field-magnitude term on privileged teacher-match steps; direction weight remains `1`. Preservation steps always use `1`. |
| `--h3_rollout_teacher_match_preservation_weight 1.0` | Additional weight for high-sigma preservation steps, applied with density compensation for timestep-focus sampling. |
| `--h3_rollout_teacher_privilege {auto,qwen,reference,keyframe,caption}` | `auto` (default) reads the caches and resolves the channel. Every channel is a difference between the teacher's cache and the student's for the same item: a teacher whose Qwen assets or endpoint task the student also carries is not privileged. Only the resolved channel's presentation reaches the teacher, so pin one to measure a particular channel on a corpus that carries several. |
| `--h3_rollout_stop_shifted` | Draw the stop sigma uniformly on the shifted video schedule instead of the shared unshifted one. Video and audio stay synchronized either way. |
| `--h3_rollout_fused_teacher` | Compute the student and teacher predictions for one supervised state in a single pass over the blocks, so each swapped block is streamed once per state instead of once per arm. May increase transient memory. `--h3_int8_attention aux` composes with it -- each frozen arm's own context selects the INT8 kernel around its block calls while the student stays dense. Rejected together with block-sparse attention (`--h3_block_sparse_kv_fraction` or `--h3_block_sparse_threshold` above `0`), whose per-sequence attention plan the fused pass cannot keep separate per arm. |
| `--h3_rollout_field_floor 0.0` | Length floor on a frozen-null proxy of the guidance field at the supervised rollout states: `W * relu(1 - ‖g' - e‖ / ‖g - e‖)^2` with the frozen base's prompted `g` and empty `e` and the student's prompted `g'` at the same state. Details below. |
| `--h3_rollout_teacher_magnitude_weight 1.0` | Below `1` the rollout teacher term is split in field space against the frozen empty branch: direction (the student's field rescaled to the teacher's field length, matched to the teacher's field; no gradient on the length) plus `M *` a separate magnitude term. `0` takes the teacher's direction only and leaves the field's length to the floor, so the two terms do not oppose each other. Needs `--h3_rollout_field_floor` above `0`. See [Field length floor](#field-length-floor). |
| `--h3_rollout_field_floor_direction {self,teacher}` | Which direction the floor measures the student's field along. `self` (default) floors the plain length, whose gradient lengthens the field along the student's own current direction. `teacher` floors the projection of the student's field onto the privileged teacher's field at the same state, so lengthening in a wrong direction earns nothing and the gradient turns the field toward the teacher as it lengthens it. No extra forward. Needs the floor above `0`. |
| `--h3_rollout_field_floor_sigma_max 1.0` | Apply the floor only at supervised states whose shifted video sigma is at most this value; states above it drop out of the floor's mean. Needs the floor above `0`. |
| `--h3_rollout_field_floor_sigma_min 0.0` | Apply the floor only at supervised states whose shifted video sigma is at least this value; states below it drop out of the floor's mean. Must lie below `--h3_rollout_field_floor_sigma_max`. Needs the floor above `0`. |
| `--h3_rollout_field_cap 0.0` | Upper bound on the field-length ratio the floor scores: adds `relu(ratio - cap)^2` under the floor's weight, holding the field in a band `[1, cap]`. An over-long field shows as burnt colour and contrast, and once co-adapted into the weights it is not undone by an inference multiplier. Under `--h3_rollout_field_floor_direction teacher` the ratio is the signed projection onto the teacher's direction and the cap bounds that projection, not the field's total length. Needs the floor above `0` and a value above `1`. |
| `--h3_rollout_null_anchor_weight 0.0` | The null anchor at the supervised rollout states: the student's empty-prompt prediction there (adapter on, gradient) is held to the frozen base's, weighted by this value. One graded forward per supervised state on rollout steps only, against the frozen empty arm the floor already evaluates; the data-step anchor can then be dropped to move the anchor onto the states generation walks. Requires `--cache_guidance_empty`; rejected with `--h3_adapter_prompt_only`. |
| `--h3_rollout_prefix {student,teacher}` | Who walks the no-gradient prefix of the rollout. `student` (default) is on-policy. `teacher` walks it with the frozen privileged teacher and the student's window refines the states it reaches -- a hybrid policy that keeps the teacher off states the student built from a conditioning it does not share. Same forward count. |
| `--h3_rollout_stop_min 0.0` | Lower bound of the rollout stop draw, on the coordinate the draw is made on (unshifted base, or the shifted video sigma under `--h3_rollout_stop_shifted`). Without the shifted stop, `--h3_timestep_focus_max` at or below it gives the data term and the rollout term disjoint base-sigma bands. `0` draws the whole range. |
| `--h3_adapter_prompt_only` | Run every empty-prompt forward with the adapter off, so the student's empty branch is the frozen checkpoint's by construction. A guidance-distilled checkpoint never evaluates its empty branch at inference. Makes the live-null degeneracy impossible and `--h3_guidance_null_anchor_weight` redundant (the two are rejected together, as is `--h3_caption_dropout_rate` above `0`). See [Stability](#stability-controls). |
| `--h3_measured_variance_weighting curve.json` | Weight each sample's loss by the inverse of the target dispersion proxy measured at its shifted sigma, read off a `probe_g_curve` report (`raw^2 - g^2` per bucket and modality; a proxy, not a variance), normalised to mean 1 and capped by `--h3_measured_variance_weight_max` (default `4.0`). A heuristic sigma reweighting that changes the objective; composes multiplicatively with `--weighting_scheme`. See [Stability](#stability-controls). |
| `--h3_guidance_scale_sigma_max 1.0` | Cap on the guidance target's schedule: above this shifted sigma the distillation scale is `1` and the step trains on the plain data target. The checkpoints' implied scale runs to 11-16 above sigma 0.9, where the data are nearly noise. `1.0` applies the schedule everywhere. |
| `--h3_guidance_audio_scale` | Distillation scale for the audio half of the guidance target; unset uses the configured video scale (including a per-sample `--h3_guidance_scale_range` draw) for both. At exactly `1` the audio target is the plain data target bit for bit. The released checkpoints' audio field is not a clean amplification (its implied scale is not constant across sigma and the residual is nearly all systematic at the top), so `1.0` keeps the audio target plain while the video keeps the guidance form. At least `1`. |
| `--h3_validation_multipliers 0.75,1.25` | Repeat validation's data-state pass at these adapter multipliers and report `val/m<multiplier>/velocity_err_rel`, `field`, `field_cos`, `drift/prompted_rel`: how the adapter responds to the strength knob users turn at inference. One extra pass per multiplier; the rollout probe is not repeated. |
| `--h3_term_grad_every 0` | Every N steps differentiate each loss term (main objective, null anchor, field floor, rollout anchor, base preservation) on the adapter separately and report `h3/grad/<term>_norm` and pairwise `h3/grad/cos_<a>_<b>`: whether the terms agree or fight. One extra backward per term on those steps and one flattened fp32 gradient per term held at once. Single-process only and only with `--blocks_to_swap 0`: a block-swap offloader retires blocks on backward-hook firings, which a separate per-term backward would trip; skipped with a warning otherwise. |
| `--h3_adapter_stats_every 0` | Every N steps report `h3/adapter/delta_norm` (Frobenius norm of the weight delta over the unsplit Linear LoRA modules; split and convolutional adapters are not counted) and, with an EMA, `h3/adapter/ema_rel_dist` (relative distance of the live parameters from their EMA). |
| `--h3_train_sigma_bins` | Report the data step's video loss under `loss/video/bin<k>` for its shifted-sigma bin (edges 0.5, 0.8, 0.9). |
| `--h3_validation_std` | Report `<key>_std`, the per-clip sample standard deviation, beside each pooled validation metric that at least two clips contributed to. |
| `--h3_adapter_ema_decay 0.0` | Keep an exponential moving average of the adapter's trainable parameters, updated after every optimizer step, and save it beside each scheduled checkpoint as `<output_name>-ema-step<N>.safetensors` (an ordinary adapter file). Damps the step-to-step swing between competing terms without changing the objective. `--h3_validate_ema` validates the average instead of the live adapter. |
| `--h3_dop_loss_weight 0.0` | Differential Output Preservation, off at the default: penalizes LoRA drift from the frozen base under a trigger-free rewrite of each caption. |
| `--h3_dop_probability 1.0` | Evaluate DOP on a synchronized random fraction of prompt-conditioned batches and inverse-probability scale its loss. |
| `--h3_dop_sigma_min 0.0` | Evaluate DOP (either form) only on steps whose shifted video sigma is at least this value; below it the DOP forwards are skipped. Not rescaled. |
| `--h3_two_teacher_weights teacher.safetensors` | Two-teacher distillation: a frozen second adapter, live only on the concept teacher's own forward. See [Two-teacher distillation](#two-teacher-distillation). |
| `--h3_two_teacher_loss_weight 0.0` | Weight of the distillation objective; `0` (default) disables it. On active steps the adapter is matched to the concept teacher under the trigger and to the untouched base under the trigger-free caption, at the same state. Two no-grad forwards and one gradient-carrying forward beyond the ordinary step. |
| `--h3_two_teacher_bare_weight 1.0` | Relative weight of the trigger-free arm against the triggered one. |
| `--h3_two_teacher_data_weight 0.0` | Multiplier on the ordinary data objective while distillation is on. `0` (default) trains on the two teachers alone. |
| `--h3_two_teacher_sigma_min 0.0` | Distil only on steps whose shifted video sigma is at least this value. |
| `--h3_two_teacher_multiplier 1.0` | Strength of the teacher LoRA on its forward. |
| `--h3_two_teacher_snapshot_step 0` | Run both phases in one command: train the concept with the ordinary objective for this many steps, then freeze the adapter in memory as the teacher and distil for the rest of the run. `0` (default) is off. Rejected together with `--h3_two_teacher_weights`. |
| `--crepa` | Temporal representation alignment for video training. |

Inactive supervision applies to prompted video batches when rollout is not selected.
`teacher_gap` requires both student branches and cannot combine with adapter prompt-only mode
or classic block swap plus fused per-parameter optimizer stepping.
`teacher_match` replaces the video objective with privileged-teacher matching below its sigma threshold
and base-model preservation above it. Audio retains the data target; inactive/preservation weights scale the joint loss.
Fused rollout arms require network, rank, and module dropout to be disabled.

`--h3_teacher_ema_decay` enables an EMA LoRA teacher only for privileged inactive supervision.
Active rollout teachers and high-sigma preservation still use their frozen references.
The EMA is saved in training state and excluded from the exported LoRA.
Requires the stock H3 LoRA network without SDS; `--resume_as_new_shard` is unsupported.

**`--h3_guidance_scale_range`.** `LOWER` must exceed `1`. The draw uses its own distributed-synchronized generator, so adding it leaves every other random branch of a seeded run untouched; validation reads the midpoint so its loss stays comparable across evaluations. Composes with the sparse probability and with both loss forms and schedules.

**`--h3_guidance_null_anchor_weight`.** Requires `--cache_guidance_empty`; costs one gradient-carrying and one no-gradient forward per prompted step and is skipped on caption-dropout steps. Its term is logged as `loss/guidance_null_anchor` and left out of `loss/average`. Judge it on `val/drift/prompted_rel`, not on `val/field`, which is built from the difference this term holds still. `0` disables.

**`--h3_rollout_field_floor`.** In the default `self` mode holds `‖g' - e‖` at no less than the checkpoint's field length and leaves the direction to the teacher term (see `--h3_rollout_field_floor_direction`); it does not bound the gap to the student's own empty branch, so pair it with `--h3_guidance_null_anchor_weight`. Requires `--h3_rollout_supervision` and `--cache_guidance_empty`; two extra no-gradient frozen forwards per supervised state. `0` disables. See [Field length floor](#field-length-floor).

Treat `--h3_base_preservation_loss_weight 0.02` as an initial value rather than a universal setting. Its effect depends on
training length, quantization, adapter rank, dataset, and learning rate. Higher values such as `0.05` can preserve the base very
strongly but substantially slow concept learning. Monitor training and validation samples, and reduce or disable the objective
when preservation dominates. The value can be changed when resuming training.

#### Differential Output Preservation

DOP is useful when a LoRA should specialize a trigger while retaining the base model's response to the surrounding class. For
a caption such as `sks woman walking in a park`, caching with `--h3_dop_trigger sks --h3_dop_class_prompt woman` creates the
alternate presentation `woman walking in a park`. Training then compares LoRA-on and LoRA-off predictions under that alternate
presentation using the same noisy video/audio inputs, timesteps, generated-region masks, and modality weights. This differs from
base preservation, which compares the models under the original trigger-bearing caption.

Pass the trigger and class phrase to both text caching and training:

```shell
python minimax_h3_cache_text_encoder_outputs.py ... \
  --h3_dop_trigger sks --h3_dop_class_prompt woman

accelerate launch minimax_h3_train_network.py ... \
  --h3_dop_trigger sks --h3_dop_class_prompt woman \
  --h3_dop_loss_weight 0.02 --h3_dop_probability 0.25
```

With `--h3_dop_caption_mode bare` on both commands the trigger is removed instead of replaced, and no class prompt is
given: `sks woman walking in a park` becomes `woman walking in a park` and `xyz style. A wide shot` becomes
`A wide shot`. This is the form for a trigger that names a global look rather than a subject class.

DOP holds the whole trigger-free prediction at the frozen base's. `--h3_dop_sigma_min` restricts it to steps at
or above a shifted video sigma; the threshold is a plain cut on the step's sigma and does not rescale the term.

The trigger must occur as a standalone term in every cached caption. The cache records an identity for the exact trigger,
class prompt and caption mode, and training rejects stale or mismatched caches. DOP is currently supported for the T2VA/FL2VA family, not Ref2VA. It adds
one frozen and one trainable transformer pass on active steps; the trainable DOP pass is
backpropagated before the ordinary pass
so variable prompt lengths remain compatible with activation checkpointing and block swapping.

**Two-teacher distillation.** See [Two-teacher distillation](#two-teacher-distillation) under [Training a guidance-distilled model](#training-a-guidance-distilled-model) for caching, snapshot-step, and two-command details.

#### CREPA

CREPA aligns projected features from an earlier block with a later block (`mode=backbone`) or with frozen DINOv2 features
(`mode=dino`). Only generated video rows participate; image, audio-only, and video-observed batches are skipped.

```shell
accelerate launch minimax_h3_train_network.py ... \
  --crepa mode=backbone student_block=16 teacher_block=33 weight=0.05 tau=1 neighbors=2
```

| Field | Default | Meaning |
| --- | ---: | --- |
| `mode` | `backbone` | `backbone` uses a later H3 block as teacher; `dino` uses cached DINOv2 features. |
| `student_block` / `teacher_block` | `16` / `33` | Zero-based blocks; in `backbone` mode the student must precede the teacher, and both must be below the transformer's block count, checked when CREPA is installed. |
| `dino_model` | `dinov2_vitb14` | `dinov2_vits14`, `dinov2_vitb14`, `dinov2_vitl14`, or `dinov2_vitg14`. Must match the cache. |
| `weight` | `0.05` | Multiplier on the alignment objective. |
| `tau` | `1.0` | Temporal distance temperature; offset `d` is weighted `exp(-abs(d) / tau)`. |
| `neighbors` | `2` | Frames compared on each side, in addition to the same-frame target. |
| `schedule` / `warmup_steps` / `max_steps` | `constant` / `0` / `0` | Weight schedule; `max_steps` required for `linear` and `cosine`. |
| `normalize` | `true` | L2-normalize before alignment. |
| `cutoff_step` | `0` | Disable at this step; zero leaves it enabled. |
| `similarity_threshold` / `similarity_ema_decay` / `threshold_mode` | unset / `0.99` / `permanent` | Disable once EMA alignment reaches the threshold. |

For a DINOv2 teacher, cache its features after the latent cache:

```shell
python minimax_h3_cache_dino_features.py \
  --dataset_config dataset.toml --dino_model dinov2_vitb14 \
  --device cuda --atomic_cache_writes --skip_existing
```

DINOv2 is fetched through Torch Hub by default; use `--dino_repo` for a local checkout and `--torch_hub_dir` for a persistent
model cache. `validation_datasets` entries are cached in the same invocation, and the cached `dino_model` must match the one
training requests. Frames follow the upstream DINOv2 transform — bicubic short-edge resize to 518 with antialiasing, then a
center crop — so rectangular bucket frames keep their aspect ratio. Each cache records the preprocessing version it was
written with; `--skip_existing` rebuilds any cache written by an older pipeline instead of mixing conventions.

CREPA's projection head is training state, not part of the inference LoRA; it is saved separately as `h3_crepa.safetensors`.

### Validation

```shell
accelerate launch minimax_h3_train_network.py ... \
  --validation_dataset_config validation.toml \
  --validate_at_start --validate_every_n_steps 100 \
  --validation_timestep_bins 4 \
  --validation_min_timestep 100 --validation_max_timestep 900 \
  --max_validation_items 8
```

The validation TOML uses the same format and prebuilt caches as training, with `batch_size = 1`. Evaluation is deterministic:
each index and bin draws stable noise from `--validation_seed`, which defaults to the training seed. RNG state is restored
afterwards, so enabling validation does not change training randomness. Validation measures one fixed recipe — the masked one in
a run that mixes masking and extension — so successive numbers stay comparable.

Bins are equal-width midpoints between `--validation_min_timestep` and `--validation_max_timestep` in the shared *unshifted*
coordinate; video and audio then receive their own shifts. Image validation applies the same effective image shift as training:
the resolution-aware shift for `krea2_shift`, the explicit `--h3_image_flow_shift`, or no shift for an unshifted
image sampler. TensorBoard receives `val/loss`, `val/loss/video`, `val/loss/audio`, and `val/loss/bin_NN`. CREPA
and base-preservation are excluded. Guidance distillation is applied during validation whenever
`--h3_guidance_distillation_scale` is set, so the cached empty-text conditioning must be present. Timestep weights scale the squared errors
without changing the denominator. This applies to both the combined and per-modality losses. Only the combined
loss uses the video and audio balance weights. Recompute weighted validation baselines when upgrading from a
version that divided by the sum of timestep weights.

When generated or reference modalities are randomized during training, validation evaluates every enabled task deterministically
and prefixes metrics with `joint`, `v2a`, `a2v`, and, when applicable, `ref_av`, `ref_video`, or `ref_audio`. This adds validation
forwards only for the extra tasks.

### Sampling during training

Training-time sampling supports FL2VA and Ref2VA/Ref2VA-Omni through our native generator paths, including the custom
one-frame layouts below. It uses the live training adapter or learned context. Ref2VA preview `--ref` inputs are images;
use the standalone generator for its broader media-input controls.

```shell
accelerate launch minimax_h3_train_network.py ... \
  --text_encoder /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --vae /path/to/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  --sample_prompts sample_prompts.txt \
  --sample_at_first --sample_every_n_steps 50
```

Prompt files use the shared Musubi syntax, with `--i` and `--ei` for first and last keyframes:

```text
A traveler walks through a sunlit valley while birds sing. --w 672 --h 384 --f 124 --d 42 --s 20
A slow camera move across a coastal landscape. --i start.png --ei end.png --w 672 --h 384 --f 124 --d 42 --s 20
```

Samples are written to `OUTPUT_DIR/sample`: synchronized MP4 for video, PNG for a one-frame target, and a separate PNG
per joint image slot. JSON sidecars record the layout, reference route, noise coupling and model evaluations.

Custom one-frame sample prompts use the same placement syntax as standalone `--one_frame`, under the shared prompt-file `--of` option:

```text
A character changes pose. --w 512 --h 512 --f 1 --s 20 --d 42 --ci /images/control.png --of target_indices=-1;0;1,control_index=4
A character in a new scene. --w 512 --h 512 --f 1 --s 20 --d 42 --ref /images/identity.png --of target_indices=-1;0;1
```

The first line is FL2VA; the second is Ref2VA. Set training `--h3_reference_route` and
`--h3_target_noise_coupling` to the intended inference settings; previews inherit them. Shared noise requires explicit
`target_indices`. Timed controls and joint slots require `--f 1`. A Ref2VA prompt can instead use `--f 124` without `--of`
for an ordinary video preview. Learned-context previews inherit the current live context and its prepend/replace setting.
The custom layouts are **not supported by stock ComfyUI inference**; use our preview or standalone path.

### Diagnostics

`--h3_profile_steps` investigates step time: it profiles a fixed window and stops, so it does not belong in a command line
you intend to keep. The two validation probes cost extra no-grad forwards per validation; the recipes in
[Experimental recipe examples](#experimental-recipe-examples) enable both because checkpoint selection reads
`val/drift/prompted_rel` and `val/rollout/field_cos` from them. Drop them from runs that no longer track the field.

| Option | Purpose |
| --- | --- |
| `--h3_profile_steps N` | After three warm-up optimizer steps, record the next `N` with `torch.profiler` and print one table of device time per kernel category — attention, GEMM, host↔device swap (`Memcpy HtoD/DtoH`, i.e. block swap and offload traffic), elementwise/other — plus the idle time of the window outside the union of all kernel intervals. Details below. |
| `--h3_validation_field_probe` | Report what the adapter did to the guidance field, measured against the frozen base on the validation items. Details below. |
| `--h3_validation_rollout_probe N` | Roll the adapter and the frozen base from the same noise for `N` Euler steps and report, at the states reached, the adapter's clean-clip error and the surviving field. The field probe measures on noised data states, which generation never visits. Details below. |
| `--h3_validation_rollout_stop` | Unshifted sigma where the validation rollout stops (default `0.5`). Lower values walk further with the same step count. |

**`--h3_profile_steps`.** Kernels and copies overlap across streams, so the category shares can add up to more than the busy time. The forward carries `h3.adaln`, `h3.attn`, `h3.mlp` and `h3.lora` labels, visible when the trace is inspected; outside profiling they cost a flag read per block, negligible next to its compute. Written to the log and to `<output_dir>/<output_name>_profile.txt`, which also lists the 30 heaviest kernels by name with the category each was filed under, so a kernel the patterns miss can be fixed from the file without a rerun; the profiler then stops and training continues. The run must be at least `3 + N` optimizer steps long, and a run that ends earlier still writes what the window holds. `0` (default) disables.

**`--h3_validation_field_probe`.** Requires a validation set and `--cache_guidance_empty`, and is incompatible with `--base_weights`, which merges an adapter into the checkpoint it measures against. `val/velocity_err` is an energy ratio, so interpolate on its square root rather than on it. On a full fine-tune the reference is taken at step 0, when the weights still are the checkpoint, and written to `<output_name>_field_probe_base.pt` beside the checkpoints: start such a run with `--validate_at_start`. A resumed run reads the file back and refuses it when the checkpoint, validation config, seed or item cap differ from the ones it was taken under; single process only. `val/drift/prompted_rel` reports how far the PROMPTED prediction moved from the frozen base's, relative to the base field, and is the one number here that the empty-branch anchor cannot hold still by construction.

**`--h3_validation_rollout_probe`.** Costs `2N+4` no-grad forwards per validation. `0` (default) disables. Incompatible with `--base_weights` for the same reason as the field probe. Not available on a full fine-tune, which keeps no frozen base to evaluate at the walked-to state.

### Train a learned context

`--h3_rollout_fused_teacher` is not supported for learned-context training: use ordinary teacher forwards instead.
This restriction is on the fused training optimization, not on context inference or training previews.

A learned context is a small trainable sequence composed with Qwen conditioning. Qwen and the H3 transformer remain frozen, and
training writes one embedding file instead of a LoRA.

Use the ordinary dataset TOML and caches described in [Train FL2VA](#train-fl2va) or [Train Ref2VA](#train-ref2va). Put the shared
behavior or appearance in every target, but omit it from captions so the learned rows must carry it. Use varied scenes and keep
separate held-out prompts or references to detect memorization. Targets may be real, edited, generated, or mixed; their cache format
and training command are identical. Edit the paths in
[`dataset.toml`](../examples/minimax_h3/learned_context/dataset.toml).

#### Without an existing dataset

If you have no dataset, edit [`bootstrap.toml`](../examples/minimax_h3/learned_context/bootstrap.toml) and generate targets with
the base model. The generator writes scene-only `.txt` captions beside videos whose prompts also contain the learned concept:

```shell
python examples/minimax_h3/learned_context/generate_bootstrap_targets.py \
  --bootstrap_config examples/minimax_h3/learned_context/bootstrap.toml \
  --model /path/to/minimax_h3_fl2va_pruned_int8_convrot.safetensors --int8_convrot_base \
  --text_encoder /path/to/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --text_encoder_quantization nvfp4_awq --h3_text_encoder_blocks_to_stream 50 \
  --vae /path/to/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  --duration 5 --ratio 16:9 --steps 20 \
  --blocks_to_swap 30 --block_swap_h2d_only
```

Set `target_video_directory` in `dataset.toml` to the generated directory.

#### With an existing dataset

Put videos and matching `.txt` captions in one directory and set it as `target_video_directory` in `dataset.toml`. Captions describe
the scene but omit the learned concept. When targets do not contain usable audio, set `target_modalities = ["video"]` and use
`--h3_audio_loss_weight 0`.

#### Train

In both cases, create the latent and `--task t2va` text caches as described in [Pre-caching](#pre-caching). Then initialize a
reusable attribute from a concise semantic description and prepend it to each cached caption:

```shell
accelerate launch minimax_h3_train_learned_context.py \
  --dataset_config examples/minimax_h3/learned_context/dataset.toml \
  --dit /path/to/minimax_h3_fl2va_bf16.safetensors --h3_training_mode fl2va \
  --text_encoder /path/to/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --text_encoder_quantization nvfp4_awq --h3_text_encoder_blocks_to_stream 50 \
  --h3_learned_context_init_prompt "water rapidly rises and floods the entire scene" \
  --h3_learned_context_composition prepend \
  --h3_shift_video 12 --h3_shift_audio 3 \
  --h3_loss_balance modality --h3_video_loss_weight 1 --h3_audio_loss_weight 1 \
  --learning_rate 1e-3 --max_train_steps 1000 \
  --output_dir output --output_name water_context \
  --sdpa --mixed_precision bf16 --save_precision bf16 --gradient_checkpointing \
  --h3_convrot_int8 --h3_convrot_int8_fwd int8 --h3_convrot_int8_bwd int8 \
  --h3_adaln_rank 16 \
  --blocks_to_swap 30 --block_swap_h2d_only --block_swap_ring_size 2
```

Reduce `--blocks_to_swap` to reduce transfer overhead when more device memory is available.

Use `--h3_training_mode fl2va` for `t2va`/`i2va`/`fl2va`/`l2va` caches, with either the FL2VA checkpoint or an explicit Ref2VA checkpoint file; use `ref2va` or `ref2va_omni` with the Ref2VA checkpoint for reference caches. Start around `1e-3` for a semantic initializer. Compare fixed
base and trained renders on held-out inputs; a lower training loss alone does not prove that the context transfers.

Exactly one initializer is required:

| Option | Behavior |
| --- | --- |
| `--h3_learned_context_init FILE` | Continue training from a saved learned embedding. |
| `--h3_learned_context_init_prompt TEXT --text_encoder FILE` | Start a new context by encoding `TEXT` once with frozen Qwen and training the resulting rows. |

`--h3_learned_context_init_prompt` initializes the single learned context shared by the whole training run. The trainer encodes
it once before loading H3 and then unloads Qwen; it is not a per-item caption. With multiple varied dataset items, use `prepend`
so every item retains its own cached caption alongside the shared learned context.

To continue a saved embedding, reuse the command with `--h3_learned_context_init output/water_context.safetensors` instead of
`--h3_learned_context_init_prompt` and its text-encoder options, and select a new `--output_name`.

`--h3_learned_context_composition prepend` retains each cached caption; `replace` replaces text-tagged rows while retaining the ordered non-text visual Qwen rows, and trains a self-contained
context. The saved file contains the optimized Qwen rows under
the `qwen3vl_32b` tensor key.

To train while a fixed LoRA is applied to H3, pass it with `--h3_overlay_weights`.

For multiple frozen adapters, repeat `--base_weights` with matching `--base_weights_multiplier`
values and enable `--h3_base_weights_runtime_attach`. Adapters may use different ranks and module subsets.
Without this flag, base weights are merged as usual. Only the trainable LoRA is exported.
Keep input adapter files, order, multipliers, and process count unchanged when resuming.

### Train a slider LoRA

A slider LoRA learns opposite behavior at positive and negative adapter multipliers. H3 provides three opt-in objectives:

| Slider mode | Training signal | H3 family |
| --- | --- | --- |
| `text` | Frozen-model predictions for positive, neutral, and negative prompts | FL2VA |
| `reference` | Filename-matched positive and negative target caches with one shared text presentation | FL2VA |
| `ref2va` | Filename-matched targets with one separate shared Ref2VA conditioning cache | Ref2VA or Ref2VA Omni |

Copy and edit [`slider_text.toml`](../examples/minimax_h3/slider_text.toml) for a prompt-defined slider, or
[`slider_paired.toml`](../examples/minimax_h3/slider_paired.toml) for cached image, video, audio, or joint AV pairs. Then run:

```shell
accelerate launch minimax_h3_train_slider.py \
  --slider_config examples/minimax_h3/slider_text.toml \
  --dit /path/to/minimax_h3_fl2va_bf16.safetensors --h3_training_mode fl2va \
  --text_encoder /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --network_module networks.lora_minimax_h3 --network_dim 16 --network_alpha 16 \
  --h3_base_preservation_loss_weight 0.02 --h3_base_preservation_probability 0.25 \
  --learning_rate 1e-4 --max_train_steps 500 \
  --output_dir output --output_name h3_slider \
  --sdpa --mixed_precision bf16 --gradient_checkpointing
```

`target_modality` is `video`, `audio`, or `av`. In text mode, `latent_frames = 1` selects the still-image route.
`latent_height` and `latent_width` are latent dimensions, so divide pixel dimensions by 16; both must be even because H3 uses
2×2 spatial patches.
Text prompts are encoded once before H3 is loaded. Paired modes consume the ordinary H3 latent and text cache files directly;
positive and negative files must have identical basenames and target shapes. For `ref2va`, `conditioning_cache_dir` supplies the
shared text and reference rows while the positive and negative directories supply only the targets.

Every text target requires `positive`, `negative`, and `target_class`. H3 derives the neutral teacher from a null-instruction
version of `target_class`, preserving its text-row count and the media rotary layout; `target_class` is also the prompt used for
the two gradient-bearing `+1` and `-1` passes.

The slider objective composes with the regular H3 guidance-distillation and base-preservation options. Paired-media sliders use
these options through the ordinary H3 velocity-loss path. Text sliders apply the same guidance formula to their teacher-prediction
target, which can increase the effective direction strength; start with base preservation alone unless that extrapolation is
intentional. The text null presentation is encoded in the same up-front pass, with the same text-row layout. `--h3_fuse_frozen_teachers` is not
available for text sliders.
Observed-modality, masking, extension, caption-dropout, and CREPA objectives remain unsupported. The trainer otherwise reuses the
normal H3 LoRA targeting, quantization, checkpointing, block-swap, optimizer, validation-sampling, and save options. Sampling during
training evaluates every value in `sample_slider_range`.

### VA-Judger LoRA post-training

Use [VA-Judger](https://huggingface.co/ShareLab-SII/VA-Judger) rewards to post-train an H3 LoRA for prompt adherence,
audio/video alignment, and perceptual quality. Each round generates candidates, scores them, then trains from saved
latents and rewards. The next round uses the updated LoRA to generate fresh candidates.

Generate and score a round:

```bash
common=(
  --model /models/minimax_h3_fl2va_bf16.safetensors
  --text_encoder /models/qwen3vl_32b_minimax_h3_bf16.safetensors
  --vae /models/minimax_h3_video_vae_fp16.safetensors
  --audio_vae /models/minimax_h3_audio_vae_fp32.safetensors
  --prompts examples/minimax_h3/va_judger_prompts.jsonl
  --output_dir output/h3_va_judger
  --round_dir output/h3_va_judger/rounds/round_000000
  --group_size 4 --max_steps 100
  --blocks_to_swap 48 --block_swap_h2d_only
)
python minimax_h3_generate_va_judger.py "${common[@]}" \
  --reward_model /models/VA-Judger --round_groups 4
```

Review the saved clips, then train from the completed round:

```bash
python minimax_h3_train_va_judger.py "${common[@]}"
```

Prompts are text lines or JSONL objects with a `prompt` field. `--round_groups` sets groups per round;
`--group_size` sets candidates per prompt. Every pair is judged in both presentation orders, then averaged per candidate;
a group of K candidates requires K*(K-1) judge comparisons. Keep shared settings identical in both commands. Use `--duration`,
`--height`, `--width`, and `--inference_steps` for rollout size; `--network_dim`, `--network_alpha`, and
`--learning_rate` for LoRA training.

For the next round, choose a new `--round_dir` and generate with `--resume /path/to/final.resume.pt`.
Use `--initial_lora` to start from an existing LoRA. Training verifies artifact hashes and rejects completed rounds.
Exports are ordinary H3 LoRAs; inference needs no judge. Judge scores can depend on
clip presentation order and do not establish a quality gain. Compare exports against the base model on held-out prompts.
Cached rewards must match the scorer version and sampling settings. To rescore an existing round, archive its
`rewards.json` and rerun the generation command with the same round directory.

H3 rollout generation and training require CUDA, use BF16 computation, and support prompt-only FL2VA rollouts. `--fp8_base`
quantizes a BF16 transformer while loading; `--int8_convrot_base` instead requires the released pre-quantized FL2VA
checkpoint. These two transformer modes cannot be combined. Block swap accepts 0-48 blocks;
`--block_swap_h2d_only` and `--use_pinned_memory_for_block_swap` require a nonzero `--blocks_to_swap`.
BF16 transformer training with an INT8 text encoder and unpinned H2D block swap is GPU-verified;
transformer quantization and pinned-memory swapping have not been validated end to end in this path.
Native scoring loads the full BF16 VA-Judger checkpoint onto one device. H3 block swapping does not offload the judge.

#### VA-Judger controls

The root `minimax_h3_train_va_judger.py` defaults to `--stage train` for an existing round.
Use `--stage run` with `--reward_model` for repeated generation, scoring and training. `--stage generate`
on the trainer creates a rollout round. The separate `minimax_h3_generate_va_judger.py` also scores it.
`--validate_config` checks settings without loading models. `--log_level` sets verbosity.

| Task | Options |
| --- | --- |
| Training | `--dtype bfloat16` is required. `--disable_token_refiner` excludes refiner adapters. `--save_every` sets the checkpoint interval in steps. |
| Loss | `--video_loss_weight` and `--audio_loss_weight` weight the modalities. `--advantage_clip` bounds advantages, `--beta_mix` mixes current and previous predictions and `--kl_beta` weights the reference MSE. |
| Scoring process | `--reward_python` selects the interpreter, `--reward_device` the judge device and `--reward_attn_implementation` the attention backend (`sdpa` or `eager`). |
| Scoring limits | `--reward_max_frames` and `--reward_video_max_pixels` bound the video input. `--reward_pair_batch_size` sets pairs per batch and `--reward_max_new_tokens` limits generated tokens. |
| Scoring generation | `--reward_do_sample` enables sampling (default). `--no-reward_do_sample` disables it. `--reward_seed`, `--reward_temperature`, `--reward_top_k` and `--reward_top_p` configure sampling. |

For direct scoring, `minimax_h3_score_va_judger.py` takes `--round_manifest` and the unprefixed equivalents
`--device`, `--attn_implementation`, `--max_frames`, `--video_max_pixels`, `--pair_batch_size`, `--max_new_tokens`,
`--do_sample` or `--no-do_sample`, `--seed`, `--temperature`, `--top_k` and `--top_p`.

## Full-parameter BF16 training

`minimax_h3_train.py` updates the entire transformer and writes a native MiniMax H3 BF16 checkpoint. It is separate from the
LoRA entry points in [Start FL2VA training](#start-fl2va-training) and [Start Ref2VA training](#start-ref2va-training). Full training requires the ordinary BF16 FL2VA or Ref2VA checkpoint; FP8, ConvRot INT8,
LoRA initialization/merge weights, and architecture-changing options are rejected. `--h3_adaln_rank 16` is the one
architectural option it accepts: it trains the rank-reduced AdaLN projections (~77M parameters in place of 13.0B, in float32)
against a frozen timestep table and writes the checkpoint in the pruned layout, which loads like the released pruned
checkpoints without the flag and cannot be reduced a second time.

### Full-parameter BF16 options

| Option / stack | What it changes | Requirements & key incompatibilities | When to pick |
| --- | --- | --- | --- |
| Base BF16 (`minimax_h3_train.py --mixed_precision bf16 --full_bf16`) | Full-parameter BF16 weights + fused Adafactor (`--adafactor_triton` optional) | Single process/GPU; no FP8/INT8 base, no LoRA/overlay/preservation/rollout; `--adafactor_triton` requires `--fused_backward_pass`, `--max_grad_norm 0`, manual-LR Adafactor | Exact BF16 full fine-tuning baseline |
| `DisplacedRing` (`--block_swap_trainable_ring --h3_split_trainable_ring --use_pinned_memory_for_block_swap --block_swap_ring_size 3`) + `--h3_short_batch_swap` + `--h3_activation_offload_growth_mib 4` | Separate H2D/D2H streams with displaced prefetch; lowers swap count on short clips; bounds reusable activation-offload buffer growth | Requires `--blocks_to_swap`, `--gradient_checkpointing`, `--fused_backward_pass`, pinned RAM; `--h3_short_batch_swap` needs full checkpointing and `gradient_accumulation_steps = 1`; growth MiB needs `--h3_reusable_activation_offload` | When model weights exceed VRAM and the host has sufficient pinned RAM |
| `--h3_attention_mxfp8 {forward,forward_dx,forward_dx_tma_qkv_dw}` | MXFP8 for `qkv_proj` and `out_proj` (optionally input grad `dx` and BF16 TMA QKV `dw`) | SM120 CUDA GPU + PyTorch Triton runtime (`forward_dx_tma_qkv_dw` also needs Triton `TensorDescriptor.from_tensor`); rejects `--h3_checkpoint_keep qkv/adaln/mlp` | On SM120 GPUs to reduce attention projection compute |
| `--h3_quartet2_ffn` + `--h3_quartet2_bf16_tail 10` (`--h3_quartet2_backward nvfp4`) | NVFP4 Quartet-II main-block FFNs, keeping the last `N` main blocks in BF16 | Linux + CUDA `nvcc`; BF16 Full-FT only; incompatible with FP8/INT8, `--compile_fullgraph`, `--h3_swiglu_chunk_rows`, `--h3_checkpoint_keep mlp`, `--h3_freeze_blocks`, and FFN-matching `--h3_freeze_params` | On supported Linux/CUDA toolchains (e.g. 40/10 split with `--h3_quartet2_bf16_tail 10`) |
| `--h3_multi_timestep_per_clip` | Two independent noise and timestep draws per clip in one optimizer update (`h3_batched_microbatch=True`) | Batch size 1 video `[1,C,T,H,W]`; `gradient_accumulation_steps = 1`; incompatible with `--h3_immiscible`, `--num_timestep_buckets`, `--h3_projection_scale`, `--h3_timestep_focus_probability`, `--h3_sparse_teacher_loss_weight`, `--h3_sparse_router` | To amortize weight/block transfers across two timestep draws per clip |
| `--h3_immiscible` | Matches existing video noise draws to the closest batch sample by total Euclidean distance | Batch size 1 or 2 (`[B,C,T,H,W]` on same device; batch 1 is a no-op); incompatible with `--h3_multi_timestep_per_clip` | With batch size 2 when pairing video targets to nearest noise draws |
| `--h3_apollo_mini` | Rank-one BF16 APOLLO-Mini on supported contiguous matrices (FP32 moments, stochastic BF16 writeback, scale `128`, betas `(0.9, 0.999)`, epsilon `1e-6`, norm-growth cap `1.01`; other tensors use Adafactor) | Requires `--adafactor_triton`, `beta1=None`, `weight_decay=0`; resume with the same setting | To replace full Adafactor states on supported dense matrices |

```shell
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True accelerate launch \
  --num_processes 1 --num_cpu_threads_per_process 1 \
  minimax_h3_train.py \
  --dit /models/MiniMax-H3/diffusion_models/minimax_h3_fl2va_bf16.safetensors \
  --dataset_config dataset.toml \
  --h3_training_mode fl2va \
  --sdpa \
  --blocks_to_swap 8 \
  --block_swap_trainable_ring \
  --use_pinned_memory_for_block_swap \
  --block_swap_ring_size 2 \
  --adafactor_triton \
  --learning_rate 1e-6 \
  --max_train_steps 1000 \
  --save_every_n_steps 250 --save_state --autoresume \
  --output_dir output/full --output_name h3_full
```

The trainable ring requires enough host RAM to pin the streamed weights. Otherwise use ordinary backward-capable swap.

For dense training, `--save_state` writes a standalone `*-state` directory containing the full transformer, optimizer,
scheduler, RNG and training position. Budget disk space for a full model in each retained state, in addition to the ordinary
weight checkpoints. Packed ring tensors are streamed without a whole-model CPU clone. Resume from the state directory,
not the neighboring weight file. Incomplete ring states from earlier builds are rejected; a complete earlier-format state is accepted only when
all model names, shapes and dtypes match. Starting a new run from an ordinary checkpoint restores weights only.
An interrupted dense save retains `h3_dense_state.incomplete`; `--resume` and `--autoresume` reject that directory.

The dense entry point defaults to BF16 weights, gradient checkpointing, manual-learning-rate Adafactor
(`scale_parameter=False relative_step=False warmup_init=False`), per-parameter optimizer steps during backward, stochastic
rounding back to BF16, `max_grad_norm=0`, and memory-efficient checkpoint writing. `--adafactor_triton` accelerates supported
contiguous BF16 matrices and falls back to the fused PyTorch Adafactor update for other tensors. It requires Triton and the
manual-learning-rate Adafactor arguments; if you replace `--optimizer_args`, include those three values.

| Option | Purpose |
| --- | --- |
| `--blocks_to_swap N` | Use backward-capable block swap for trainable weights. Increase `N` when the model weights do not fit; activations are a separate budget, served by gradient checkpointing and activation offload. Unlike LoRA block swap, do not add `--block_swap_h2d_only`. |
| `--h3_defer_ring_writeback` | With `--block_swap_trainable_ring`, delay the last writeback of a complete backward pass until the next block traversal. This can reduce step time on short clips with `--h3_gradient_checkpointing_swapped`. Validation, checkpointing and accumulation boundaries still flush pending updates. |
| `--block_swap_trainable_ring` | Use coalesced bidirectional block transfers and write updated weights back to pinned CPU masters. Requires block swap, gradient checkpointing, fused backward, and `--use_pinned_memory_for_block_swap`. |
| `--h3_split_trainable_ring` | Use separate H2D and D2H streams with displaced prefetch. Requires `--block_swap_trainable_ring`, `--block_swap_ring_size 3` and at most 47 swapped blocks. |
| `--block_swap_ring_size N` | Number of reusable GPU block buffers for the trainable ring; `2` enables double buffering. |
| `--block_swap_pin_pool_blocks N` | Group up to `N` trainable-ring CPU masters per pinned allocation; default `1`. |
| `--h3_short_batch_swap SWAP MAX_LATENT_FRAMES` | Use a smaller trainable-ring swap count for video batches within this latent-frame limit. Requires full gradient checkpointing and one microbatch per step. |
| `--h3_apollo_mini` | Dense rank-one BF16 APOLLO-Mini optimizer on supported contiguous matrices (FP32 moments, stochastic BF16 writeback, scale `128`, betas `(0.9, 0.999)`, epsilon `1e-6`, norm-growth cap `1.01`); other tensors use Adafactor. Requires `--adafactor_triton`, `beta1=None`, and `weight_decay=0`; resume with the same setting. |
| `--h3_quartet2_ffn` | NVFP4 Quartet-II FFN projections for BF16 full fine-tuning. Requires Linux and CUDA `nvcc`. See incompatibilities below. |
| `--h3_quartet2_backward` | Backward precision for `--h3_quartet2_ffn`: `nvfp4` (default). Rejected unless `--h3_quartet2_ffn` is enabled. |
| `--h3_quartet2_bf16_tail N` | Keep BF16 FFNs in the last `N` main blocks when `--h3_quartet2_ffn` is enabled (`0` default); `N` must leave at least one Quartet-II main block. The 40/10 split with `nvfp4` backward has been measured. |
| `--h3_attention_mxfp8 {off,forward,forward_dx,forward_dx_tma_qkv_dw}` | Use MXFP8 for QKV and attention output projections during SM120 full fine-tuning (`off` default). `forward_dx` also uses MXFP8 for input gradients; `forward_dx_tma_qkv_dw` adds a BF16 TMA kernel for the QKV weight gradient. |
| `--h3_multi_timestep_per_clip` | Train on two independent noise and timestep draws per video clip in one optimizer update; forces `h3_batched_microbatch=True`. Requires batch size 1 and timestep bucketing disabled. |
| `--h3_immiscible` | Opt into matching existing video noise draws to the closest batch assignment by total Euclidean distance. Requires matching floating-point `[B,C,T,H,W]` video and noise on the same device, with batch size 1 or 2; batch size 1 is unchanged. |
| `--h3_adaln_rank 16` | Train the rank-reduced AdaLN projections instead of the full 13.0B AdaLN weights; the saved checkpoint carries `adaln_t_table` and the reduced weights (metadata `ss_h3_adaln_layout=pruned`). Rejected on already-pruned and INT8 ConvRot sources. |
| `--h3_freeze_blocks 0-19,45` | Keep these transformer blocks frozen: they get no gradient, no optimizer state, and are saved unchanged. Indices outside the model are an error. |
| `--h3_freeze_params REGEX ...` | Keep every transformer parameter whose name matches one of the regexes (`re.search`) frozen, e.g. `adaln_proj` for all AdaLN projections or `mlp\.` for the feed-forward layers. A pattern that matches nothing is an error. Both freeze options are recorded in the checkpoint metadata. |
| `--gradient_checkpointing_cpu_offload` | Offload checkpoint activations when long packed sequences still exceed VRAM. |
| `--mem_eff_save` | Stream native transformer tensors during `.safetensors` output; enabled by default. |
| `--no_mem_eff_save` | Write checkpoints with the ordinary safetensors writer instead of the streaming one; needs the whole checkpoint contiguous in host memory. |
| `--skip_final_save` | Skip the automatic final model checkpoint and final training state on completion or dashboard stop, including with `--save_state` or `--save_state_on_train_end`. Off by default. Step/epoch checkpoints and manual save requests still save; an explicit save-and-stop request overrides this flag. Pending background saves finish before exit. |

### Full-FT constraints and incompatibilities

- **`--h3_quartet2_ffn`:** BF16 full fine-tuning only (`--mixed_precision bf16 --full_bf16`; rejects `--full_fp16` and LoRA/adapter weights). Incompatible with `--fp8_base`, `--h3_fp8_scaled_mm`, `--int8_convrot_base`, `--h3_convrot_int8`, `--h3_int8_attention`, `--compile_fullgraph`, `--h3_swiglu_chunk_rows`, `--h3_checkpoint_keep mlp`, `--h3_freeze_blocks`, and `--h3_freeze_params` patterns matching any main-block `fc1` or `fc2` weight.
- **`--h3_attention_mxfp8`:** Full fine-tuning only; rejects `--h3_checkpoint_keep` values `qkv`, `adaln`, or `mlp` (`none` and `attention` are allowed). Requires an SM120 CUDA GPU and the PyTorch Triton runtime (`forward_dx_tma_qkv_dw` additionally requires Triton `TensorDescriptor.from_tensor` support). Set `MUSUBI_TUNER_H3_MXFP8_WEIGHT_CACHE_MIB` before launch to use up to that many MiB of VRAM for reusing packed weights during checkpoint replay (default `0`, disabled).
- **`--h3_multi_timestep_per_clip`:** Full fine-tuning only with batch size 1 (`[1, C, T, H, W]` video clip) and `--gradient_accumulation_steps 1`. Incompatible with `--h3_immiscible`, `--num_timestep_buckets`, `--h3_projection_scale`, `--h3_timestep_focus_probability`, `--h3_sparse_teacher_loss_weight`, and `--h3_sparse_router`.
- **`--h3_immiscible`:** Full fine-tuning only, batch size 1 or 2 with matching floating-point `[B, C, T, H, W]` video latents and noise on the same device (batch size 1 is a no-op). Incompatible with `--h3_multi_timestep_per_clip`.

The combination `--blocks_to_swap 48`, the trainable ring, and `--block_swap_ring_size 2` minimizes resident model blocks for
full-parameter training, but its host-memory and transfer requirements are high. Fit also depends on resolution, frame length,
and conditioning rows. `--gradient_checkpointing_cpu_offload` further reduces activation residency at the cost of additional
host memory and transfers.

The example above enables the ring with these three flags; drop them for the ordinary swap:

```shell
  --block_swap_trainable_ring \
  --use_pinned_memory_for_block_swap \
  --block_swap_ring_size 2
```

Pinned CPU allocation is substantial and depends on `--blocks_to_swap`; use ordinary backward-capable block swap when the host
cannot provide it.

Measured on one H100 80 GB (batch 1, 39 frames, 640x640 buckets, T2VA captions, FL2VA checkpoint, Adafactor with
`--adafactor_triton`, gradient checkpointing; `peak allocated` and `peak reserved` from the trainer's own dense-step log):

| Swap | Scheme | Step time | Peak allocated | Peak reserved |
| --- | --- | --- | --- | --- |
| 8 | trainable ring, ring size 2 | 2.6 s | 56.6 GiB | 58.7 GiB |
| 48 (maximum) | trainable ring, ring size 2 | 3.7 s | 8.5 GiB | 10.4 GiB |
| 48 | ordinary backward-capable swap | 9-10 s | 8.5 GiB | 10.5 GiB |

Full fine-tuning keeps at least two of the 50 blocks resident, so `--blocks_to_swap` is capped at 48.
In this example, ordinary swap at 48 took about 2.4–2.7 times as long per step as the ring at 48.

Dense training currently supports one process/GPU. For Ref2VA, use the Ref2VA BF16 checkpoint, a `ref2va`
conditioning cache plus reference latents, and `--h3_training_mode ref2va`.

## Training a guidance-distilled model

The released H3 checkpoints use guidance distillation. Plain flow matching can change the difference between
prompted and empty-prompt predictions. Compare held-out loss and samples with the same prompts, seeds and geometry.

For FL2VA, a frozen training adapter is one option. Evaluate experimental objectives against the same baseline.

Terms. The *field* is the prompted prediction minus the empty-prompt prediction, the quantity the amplification
scales. *Field length* is its norm, *field direction* its orientation. The *null branch* is the empty-prompt
prediction.

### Recommended: training adapter

<a id="de-distilling-adapter"></a>
<a id="de-distilling-adapter---base_weights"></a>

Use a frozen training adapter matched to the exact H3 checkpoint:

```shell
--h3_overlay_weights training_adapter.safetensors --h3_overlay_training_only
```

Use the ordinary flow-matching objective for this baseline; leave guidance, rollout, and preservation objectives off.

The adapter stays a separate live module, including on an INT8 ConvRot base: it is never merged, optimized, or
included in the saved LoRA. It is active during training and, unless `--h3_validate_without_overlay` is set,
data-loss validation, and disabled during previews;
the learned LoRA stays active. Sampling restores the overlay's previous state even if generation fails.
For final inference, load only the learned LoRA onto the original checkpoint.

`--h3_overlay_weights_multiplier` sets the training adapter strength (default `1.0`). Omitting
`--h3_overlay_training_only` keeps the overlay active during previews too. Full fine-tuning is unsupported.
With training-only mode, `--h3_validation_field_probe` and `--h3_validation_rollout_probe` require
`--h3_validate_without_overlay`. That flag disables the overlay for the whole validation pass, data loss included, so
every validation metric describes the learned LoRA on the original checkpoint, the configuration used at inference.
It cannot be combined with `--base_weights`.
The probes then compare against the original checkpoint.
The adapter approximates undistilled behavior; it does not guarantee preservation of the checkpoint's behavior.
It adds LoRA computation but no extra transformer forward. For the FL2VA checkpoint, use one of:

| Training adapter | Intended data |
| --- | --- |
| [CircleStone Labs image adapter](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Training-Adapter) (`minimax_h3_image_training_adapter.safetensors`) | Image training; validate separately for video or mixed data. |
| [Ostris v3](https://huggingface.co/ostris/minimax_h3_training_adapter/tree/main) (`minimax_h3_training_adapter_v3.safetensors`) | FL2VA training; validate on the intended data modality. |

Use an adapter built for the checkpoint being trained. Do not apply these FL2VA adapters to Ref2VA weights.

### Training a guidance-restoring adapter

Cache text with `--cache_guidance_empty`, then add
`--h3_repair_reference empty --h3_repair_scale 0.86,4.24` to the LoRA training command.
This objective reconstructs a less amplified prediction from the frozen checkpoint;
it does not recover the original undistilled teacher. The example scale is checkpoint-specific.
A constant scale must be at least 1; `intercept,slope` uses `max(1, intercept + slope*sigma)`.

Optional settings:

- `--h3_repair_sigma_weight`: two positive weights at sigma `.40/.95`, or three at `.40/.80/.95`.
- `--h3_repair_target_multiplier`: three positive multipliers at `.40/.80/.95`; values that cross the empty prediction are rejected.
- `--h3_repair_reference caption`: use other cached captions as the reference; `--h3_repair_caption_anchors` defaults to 4. The cache pool must contain more entries than this count.
- `--h3_repair_caption_probability`: fraction of steps using caption anchors; remaining steps use the empty reference.
- `--h3_repair_reference_weight`: additionally match the empty prediction to the caption reference.
- `--h3_repair_null_anchor_weight`: preserve the base empty prediction when an empty branch is already evaluated.
- `--h3_repair_preservation_probability q`: use base-model preservation instead of repair on a fraction `0 <= q < 1` of steps.

Resume with unchanged caption caches, repair settings, dropout rate, and process count; keep the complete training-state directory.
Repair supports LoRA only and adds frozen-model passes. It cannot combine with guidance distillation,
teacher matching, rollout/SOAR, two-teacher training, preservation/DOP/general null-anchor losses,
control dropout, frame sigma jitter, CREPA, adapter prompt-only mode, network dropout, or a training overlay.
Validation still measures the ordinary data objective. Evaluate resulting concept LoRAs on the original checkpoint with the training adapter removed.

### Experimental alternatives

The following objectives and combinations are research options, not recommended defaults. Plain LoRA is a baseline.

`--base_weights adapter.safetensors` is an alternative loader that merges the adapter into the frozen base at load
time. It cannot disable the adapter for previews, and the field and rollout probes reject merged base weights.

#### Plain LoRA

Plain LoRA uses the ordinary flow-matching objective on either checkpoint. It adds no guidance or preservation loss.
Use it as a baseline for both training cost and held-out samples.

The [DiffSynth-Studio training adapter](https://huggingface.co/DiffSynth-Studio/MiniMax-H3-TrainingAdapter)
is another adapter option; verify its checkpoint and task compatibility before use.

#### Teacher matching

This opt-in LoRA objective fits a text-only student to the frozen checkpoint at the **same noisy state**. The teacher
receives privileged conditions; the student never receives them and remains text-only at inference. This is distinct
from the fork's on-policy rollout supervision and its two-teacher adapter distillation. It adds one no-grad transformer
forward per training step and needs a text cache containing both student and teacher presentations.

Choose one teacher kind:

| `KIND` | Teacher sees | Dataset and use |
| --- | --- | --- |
| `first,last` | The target video's first and last frames | Video identity; the audio branch anchors to the frozen base. |
| `ref` | The target clip as a self-reference, including its audio when present | Video identity and voice; use only when the recorded audio is worth teaching. |
| `subject_ref` | Other images of the subject from the item's references | Image or video identity; supports one-frame image targets while the student stays text-only. |

Cache video latents with `--task t2va` for `first,last` or `ref`; cache `subject_ref` latents with
`--task ref2va` so the teacher's separate images are included. Then cache text with
`--task t2va --teacher_conditions KIND`. Train on that same dataset with
`--h3_training_mode fl2va --h3_teacher_matching --h3_teacher_conditions KIND`.
For a one-frame image dataset, add `--one_frame` to both cache commands and training and choose only `subject_ref`.
Changing `KIND` requires re-caching text. The trainer rejects a missing or mismatched teacher presentation.
For JSONL datasets, an optional per-record `teacher_caption` overrides the generated teacher instruction while leaving
the student's `caption` unchanged. Re-caching detects changes to that instruction and to the teacher's visual sources.

The optional `--h3_teacher_condition_sigma_min` and `--h3_teacher_condition_sigma_max` bound the teaching band in
base-sigma units. Outside it, the frozen checkpoint runs with the student's text-only presentation as a
base-preservation anchor. `--h3_teacher_loss_mag_weight` weights field magnitude relative to direction on teaching
steps; `--h3_teacher_loss_dc_weight` downweights the video residual's spatially constant component; and
`--h3_teacher_preservation_weight` sets the anchor strength. These controls have no effect unless
`--h3_teacher_matching` is enabled. Start with an upper gate around `0.75` for `first,last`/`ref`; for
`subject_ref`, which teaches identity at high noise, explicitly set `--h3_teacher_condition_sigma_max 1.0`.
Teacher matching cannot be combined with the fork's guidance-distillation objective.

#### Contrastive guidance loss

Each step also evaluates the model with the empty prompt. The target is the empty-prompt prediction plus S times the
offset from it to the data velocity. The empty-prompt prediction is the student's own and moves during training.

- **Applies to:** both checkpoints, same flags.
- The extra empty-prompt forward uses the current student. Its prediction can change as training progresses.

- **Flags:** `--h3_guidance_distillation_scale S`, `--h3_guidance_loss_form contrastive`; optionally
  `--h3_guidance_loss_schedule {sigma,constant}`, `--h3_guidance_distillation_probability`,
  `--h3_guidance_audio_scale`, `--h3_guidance_cfg_zero`, `--h3_guidance_scale_range`. Needs a text cache built with
  `--cache_guidance_empty`.

#### Frozen-null target with the null anchor

The contrastive target with a fixed reference point. The empty-prompt prediction comes from the frozen checkpoint,
the target is normalised against it, and an anchor term holds the student's empty-prompt prediction at the frozen
one.

- **Applies to** both checkpoint families. The anchor penalizes changes to the empty-prompt branch. Choose its weight
  by comparing held-out samples with and without the trigger.

- **Flags:** `--h3_guidance_loss_form normalized`, `--h3_guidance_null_source frozen`,
  `--h3_guidance_null_anchor_weight W`; on FL2VA `--h3_guidance_null_anchor_sigma_min 0.9` and
  `--h3_rollout_field_floor_sigma_min 0.9` gate the anchor and rollout floor at high sigma. Other options include
  `--h3_guidance_null_anchor_weight_end` (linear ramp of the weight over training),
  `--h3_guidance_null_anchor_probability`, `--h3_guidance_loss_schedule constant`,
  `--h3_caption_dropout_rate 0` (dropout trains the branch the anchor holds), `--h3_fuse_frozen_teachers` (only with
  `--h3_base_preservation_loss_weight` above 0, whose teacher it batches into the same forward; rejected otherwise).
  Classic block swap cannot combine this anchor with `--fused_backward_pass`.

#### Direct guidance-field preservation

`--h3_field_preservation_weight W` penalizes changes to the prompted-minus-empty prediction field.
Cache text with `--cache_guidance_empty`. `--h3_field_preservation_steps N` limits it to the first N steps;
zero keeps it active throughout. The objective is off by default and adds model passes.
It cannot combine with `--h3_adapter_prompt_only` or classic block swap plus `--fused_backward_pass`.

#### Reverse-distillation CFG-consistency

For adapter training, cache text with `--cache_guidance_empty` and set `--h3_cfg_consistency_weight W` above zero.
This trains the guided combination of the adapter’s prompted and empty predictions to match the frozen base’s prompted prediction.
The default weight is `0` (off). The term is excluded from `loss/average`.

- `--h3_cfg_consistency_probability P` (default `1`) selects batches with probability `0 < P <= 1`.
  Only prompted items contribute. Selected losses are weighted by `W / P`.
- `--h3_cfg_consistency_fm_weight W` (default `1`) multiplies the primary flow-matching loss on steps where
  CFG-consistency is active (`0` runs pure CFG-consistency without flow-matching loss).
- `--h3_cfg_consistency_target` selects the target: `base_prompt` (default) matches the frozen base model's
  prompted prediction, while `velocity` runs Inverted-CFG flow matching against the ground-truth velocity
  without a frozen teacher forward pass.
- `--h3_cfg_consistency_normalize` selects residual scaling: `inv_s` (default) divides the guided residual by
  the guidance scale `s(sigma)`, while `none` leaves `(1 - s) * A(empty) + s * A(prompt) - target` unscaled.
- `--h3_cfg_consistency_empty_fm_weight W` (default `0`, off) adds a same-step empty-branch velocity
  flow-matching term using the adapted empty prediction (`requires --h3_cfg_consistency_weight > 0`,
  `--h3_cfg_consistency_target velocity`, and cannot combine with `--h3_cfg_consistency_detach_empty`).
- `--h3_cfg_consistency_video_scale` (default `1.07,2.09,3.31,3.59`) and `--h3_cfg_consistency_audio_scale`
  (default `1.16,1.69,2.04,2.07`) set guidance scales of at least 1. Values interpolate linearly between
  evenly spaced `base_sigma` bin centers.
- `--h3_cfg_consistency_staged` runs the empty backward first to reduce peak VRAM. Classic block swap enables
  staging automatically. Fused LoRA Adafactor waits for the final backward before updating weights.
- `--h3_cfg_consistency_detach_empty` stops gradients through the adapted empty branch in CFG-consistency,
  computing it under `torch.no_grad()` and skipping the staged empty backward so CFG-consistency updates only
  the prompted branch.
- `--h3_attn_vid_iso_weight W` (default `0`, off) adds a video-token attention isolation regularizer on detached
  video activations in early transformer attention projections (`blocks.<idx>.attn.{qkv_proj,out_proj}`).
  Relative projection weights are set by `--h3_attn_vid_iso_qkv_out_weights` (default `0.1,1.0,1.0,0.5`),
  targeted blocks by `--h3_attn_vid_iso_blocks` (default `0:10`, or `all` / comma list), token subsample cap by
  `--h3_attn_vid_iso_max_tokens` (default `256`), `out_proj` branch scope by `--h3_attn_vid_iso_out_mode`
  (`empty` default, or `all`), scale mode by `--h3_attn_vid_iso_loss_mode` (`mse` default, or `rms`), and
  optional empty-branch text isolation by `--h3_attn_vid_iso_empty_text_weight` (default `0`).
- Incompatible with `--h3_adapter_prompt_only`, `--h3_reusable_activation_offload`, and merged `--base_weights`.
  Use `--h3_base_weights_runtime_attach` or `--h3_overlay_weights` for removable weights.

#### Orthogonal projection target

`--h3_projection_scale S` replaces the prompted data target with a projection that constrains changes
along the frozen base guidance field. Requires `--cache_guidance_empty` and adds two frozen-model passes.
Caption-dropout steps keep the ordinary objective. Removable overlays are supported; merged `--base_weights`
and other replacement objectives (guidance distillation, repair, rollout supervision, two-teacher,
teacher matching, sparse-teacher-only) are incompatible. Off when omitted.

#### One-run adapter reamplification

Set `--h3_reamplify_scale 2.0 --h3_reamplify_after N` to train normally for N updates,
then amplify the frozen boundary adapter's prompted-minus-empty field.
Comma-separated scales select equal-width sigma bins. `--h3_reamplify_probability P` controls
the fraction of later steps using this target; other steps retain the data objective.

`--h3_reamplify_scale auto` fixes factors from validation field measurements. It requires
`--h3_validation_field_probe`, full-range validation (`0..1000`) at a positive step by the boundary,
and valid measurements in every bin. EMA validation is unsupported.
Factors are measured on video and applied to both video and audio.

Use `--h3_overlay_weights collapsed.safetensors --h3_reamplify_after 0` for an existing adapter.
Runtime-attached `--base_weights` are also supported; at a positive boundary they compose with the overlay
and frozen warm-up adapter. Only the live LoRA is exported. Preserve complete training state and unchanged
input adapters when resuming. Automatic scaling requires validation with those adapters active.

Requires empty-conditioning caches and the stock H3 LoRA module. Merged base weights, SDS-LoRA,
full fine-tuning, caption dropout, and other replacement objectives are unsupported.
Compare output quality with ordinary LoRA training.

#### SOAR correction training

Set `--h3_soar_weight 1.0` to add a correction loss to H3 LoRA or full training; `0` (default) disables it.
Each example adds one detached denoising step and one trainable correction pass per `--h3_soar_aux_points`
(default `1`). `--h3_soar_rollout_steps` (default `20`) sets the denoising step size. The correction uses the
original noise and clean video/audio targets; `loss/soar_auxiliary` reports its training loss.

SOAR currently supports the plain data objective. The trainer rejects combinations with guidance distillation,
teacher or rollout objectives, observed-modality training, frame sigma jitter, target conditioning, and CREPA.
Use `--h3_validation_field_probe` when training the released guidance-distilled checkpoint.

#### Rollout supervision

The student runs its own sampler a few steps from noise. At the resulting states it is supervised against the frozen
checkpoint given information the student does not receive: the clip's reference or keyframes, or a richer caption.
This is the on-policy objective of D-OPSD. It runs on the fraction of steps set by `--h3_rollout_probability`; the other
steps run the plain data loss, or the guidance target when one is configured.

- **Hybrid D-OPSD (H-OPSD)** combines rollout supervision with contrastive guidance on the remaining steps.
- Ref2VA can give the teacher extra reference frames with `--h3_rollout_teacher_privilege reference`.
  FL2VA can use `keyframe` with first and last frames for the teacher and a text-only `t2va` student.
  With `caption`, provide details missing from the student caption.
- Prepare a separate teacher cache. Longer rollouts and additional reference tokens increase compute.

- **Flags:** `--h3_rollout_supervision`, `--h3_rollout_teacher_config teacher.toml`,
  `--h3_rollout_teacher_privilege {auto,reference,keyframe,caption,qwen}`, `--h3_rollout_probability` (0.5),
  `--h3_rollout_steps` (2), `--h3_rollout_window` (1), `--h3_rollout_fused_teacher` (all frozen arms in one pass;
  use it); optionally `--h3_rollout_prefix`, `--h3_rollout_stop_min`, `--h3_rollout_stop_shifted`,
  `--h3_rollout_null_anchor_weight`.

##### Building the teacher dataset

Create the teacher view automatically:

```shell
python minimax_h3_prepare_rollout_teacher.py \
  --student_config student.toml --output_dir /data/rollout_teacher --mode auto
```

`auto` selects `ref2va` when a directory dataset has `source_*_directory` references or a video JSONL has
`control_path_N` references; otherwise it selects `fl2va`. Mixed FL2VA and Ref2VA rows must be prepared separately.
The command writes `/data/rollout_teacher/teacher.toml` and prints the required next cache step.

**Ref2VA (`reference` privilege).** The command copies every shared image reference and adds two uniformly spaced
frames from each target video as teacher-only image references. Change the count with `--teacher_frames N`. It gives
the teacher its own cache directory; run both normal cache commands on `teacher.toml` with `--task ref2va` and the
same VAE and reference-sizing options used for the student. Do not point `latent_cache_directory` at the student
cache: the teacher's reference bundle is intentionally different. Preparation fails before extraction if the result
would exceed H3's limit of nine image references or twelve references in total.

The generated layout is equivalent to:

```text
/data/student_references/       /data/rollout_teacher/references/dataset_0/
  clip_0.png                      clip_0.png  # shared
                                  clip_1.png  # target frame, teacher only
                                  clip_2.png  # target frame, teacher only
```

Directory references match the target basename. For `clip.mp4`, use `clip.png` or numeric final suffixes such as
`clip_0.png`, `clip_1.png`; `clip_reference.png` is invalid. The trainer compares the cached reference counts for
every item. Merely adding source files without rebuilding the teacher latent cache still produces
`no extra reference latents`.

For a video JSONL, the command preserves its contiguous `control_path_N` references, resolves relative paths before
moving the generated JSONL, and appends the extracted frames as new `control_path_N` entries. Each row must have a
`video_path`.

**FL2VA (`keyframe` privilege).** The command writes a teacher config whose `latent_cache_directory` points to the
student's existing `t2va` cache and whose `cache_directory` is separate. Do not run the latent cacher again. Cache
only the teacher text presentation with `--task fl2va`; the teacher then receives the target endpoints already stored
in the shared latent cache while the student remains text-only.

Train with the original student config and pass the generated config through `--h3_rollout_teacher_config`; select
`--h3_rollout_teacher_privilege reference` for Ref2VA or `keyframe` for FL2VA.

For reference, the generated FL2VA dataset row has this shape:

```toml
[[datasets]]
video_jsonl_file = "/data/train.jsonl"                 # the student's items
cache_directory = "/data/cache/fl2va_teacher"          # the teacher's text-encoder cache
latent_cache_directory = "/data/cache/fl2va"           # the student's latents, read as-is
target_frames = [124]
```

Preparation is separate from training because frame choice defines the teacher's privileged information and must stay
inspectable and reproducible. Training consumes cached tensors and does not reopen or modify source videos.

#### Field length floor

At the rollout states the student's field length is compared with the frozen checkpoint's at the same state. The
step is penalised when the student's is shorter. By default (`--h3_rollout_field_floor_direction self`) the floor does
not act on the direction; `teacher` floors the projection onto the teacher's field and turns the field as well. The floor
is measured against the frozen empty branch, so it goes together with the null anchor.

- **Applies to:** both checkpoints, same flags.
- Compare `val/rollout/field_cos`, `val/drift/prompted_rel` and renders alongside the length ratio.
  `--h3_rollout_field_cap` adds an upper bound on the ratio. Set it above 1 with a positive floor, or use 0 to disable it.

- **Flags:** `--h3_rollout_field_floor 0.3` (requires `--h3_rollout_supervision` and a text cache with
  `--cache_guidance_empty`; without a null anchor the trainer warns that the floor bounds the prompted branch only); optionally
  `--h3_rollout_field_floor_sigma_max`, `--h3_rollout_field_floor_sigma_min`, `--h3_rollout_field_floor_direction {self,teacher}`.
- `--h3_rollout_teacher_magnitude_weight 0` matches only the teacher's field direction. The default `1`
  also matches its magnitude. Values below 1 require a positive `--h3_rollout_field_floor`.

#### NAFP: Null-Anchored Field Preservation

Combine the frozen-null objective and anchor with privileged rollout supervision and a field length floor.
The [examples](#experimental-recipe-examples) use reference conditioning for Ref2VA and keyframes for FL2VA.
Adjust the anchor and floor separately and check samples both with and without the trigger.

#### Two-teacher distillation

At the same noisy state, the triggered caption uses a frozen concept adapter as teacher and the trigger-free
caption uses the base model. The teacher runs separately from the student. `--h3_two_teacher_data_weight`
controls the contribution of the ordinary data objective.

Two forms. Two commands, with a teacher trained beforehand:

```shell
python minimax_h3_cache_text_encoder_outputs.py ... \
  --h3_dop_trigger "xyz style" --h3_dop_caption_mode bare

accelerate launch minimax_h3_train_network.py ... \
  --h3_dop_trigger "xyz style" --h3_dop_caption_mode bare \
  --h3_two_teacher_weights teacher.safetensors --h3_two_teacher_loss_weight 1.0
```

One command, with `--h3_two_teacher_snapshot_step N` in place of `--h3_two_teacher_weights`: the run trains the
concept up to step `N`, freezes the adapter as the teacher, and distils for the rest of the run. The student keeps
its weights across the switch. The teacher is written to `<output_dir>/<output_name>-teacher-step<N>.safetensors`.

- Use with T2VA/FL2VA. Ref2VA and `--h3_adapter_prompt_only` are unsupported.
- Compare held-out prompts with and without the trigger to check whether the concept appears unintentionally.

- **Requirements:**
  - Text cached with `--h3_dop_trigger` and `--h3_dop_caption_mode bare`, the same values passed to training; cache identity is checked before the first step.
  - `--h3_two_teacher_weights` and `--h3_two_teacher_snapshot_step` are mutually exclusive; one is required.
  - `--h3_rollout_supervision` and `--h3_guidance_distillation_scale` are rejected, except under `--h3_two_teacher_snapshot_step`, where they run before the switch and stand down at it.
  - `--h3_two_teacher_snapshot_step` is rejected with `--scale_weight_norms`, and must be below the run's resolved step count.
  - A run resumed past the snapshot step is refused because the teacher is not in the checkpoint; continue as the two-command form with the boundary checkpoint as `--h3_two_teacher_weights`.
- **Behaviour and flags:** `--h3_two_teacher_weights`, `--h3_two_teacher_loss_weight`; optionally
  `--h3_two_teacher_bare_weight`, `--h3_two_teacher_data_weight` (`0` trains on the two teachers alone; above `0` mixes the ordinary data objective back in), `--h3_two_teacher_sigma_min`,
  `--h3_two_teacher_multiplier`, `--h3_two_teacher_snapshot_step`. Caption-dropout steps and steps below `--h3_two_teacher_sigma_min` train the ordinary objective. The trigger-free arm is backpropagated before the ordinary pass so variable prompt lengths stay compatible with activation checkpointing and block swapping. Reports `loss/two_teacher_trigger`, `loss/two_teacher_bare`, and `h3/two_teacher_active`.

#### Stability controls

Check the prerequisites for each control before combining objectives.

- `--h3_adapter_ema_decay 0.999` keeps an EMA of the adapter, saved beside each checkpoint as
  `<name>-ema-step<N>.safetensors`. `--h3_validate_ema` evaluates the EMA weights.
- `--h3_adapter_prompt_only` runs every empty-prompt forward with the adapter disabled, so the student's empty branch is
  the frozen one by construction and the anchor's forwards are saved. Rejected together with either null anchor weight
  and with `--h3_caption_dropout_rate` above 0.
- `--h3_guidance_scale_sigma_max 0.9` disables the target amplification above that sigma.
- `--h3_measured_variance_weighting curve.json` weights samples by a measured dispersion curve.

- `--h3_validation_multipliers 0.75,1.25` repeats the data-state validation at each listed LoRA multiplier and reports
  `val/m<multiplier>/velocity_err_rel`, `field`, `field_cos` and `drift/prompted_rel`. One extra pass per multiplier; the
  rollout probe is not repeated. LoRA runs only.
- `--h3_validation_bare_dataset_config bare.toml`: the trigger probe. A second validation set over the same items
  with the trigger removed from the captions (latents shared through `latent_cache_directory`, text cached
  separately). Reports whether the adapter changes the prediction more with the trigger than without, i.e. whether
  the concept is conditional. LoRA runs only; doubles the probe cost.
- Diagnostics: `--h3_term_grad_every`, `--h3_adapter_stats_every`, `--h3_train_sigma_bins`, `--h3_validation_std`; see
  [Auxiliary objectives](#auxiliary-objectives).

### Metrics

Use `--validation_dataset_config` with a validation interval. Enable `--h3_validation_field_probe` for noised
data states and `--h3_validation_rollout_probe N` for states reached during sampling. Compare the same set of clips
and sigma bins across checkpoints. A velocity error ratio below 1 means lower error than the base on those targets.
Field length alone does not measure alignment, so check the cosine too.

| Metric | Enabled by | Meaning |
| --- | --- | --- |
| `loss/video`, `loss/audio` | always | Training loss per modality under the active objective. |
| `loss/video/bin{k}` | `--h3_train_sigma_bins` | Video loss by sigma bin (cuts 0.5 / 0.8 / 0.9). |
| `loss/rollout_video` | rollout | Teacher term at the rollout states (direction part when the split is on). |
| `loss/rollout_field_floor`, `h3/rollout_field_ratio` | floor | Floor penalty; student field length over the base's at rollout states. |
| `loss/rollout_teacher_magnitude`, `h3/rollout_teacher_length_ratio` | magnitude weight below 1 | Length gap to the teacher; student over teacher field length. |
| `h3/rollout_active`, `h3/rollout_stop_sigma` | rollout | Whether the step used the rollout objective; the stop sigma of the prefix. |
| `h3/rollout_teacher_cos_base`, `h3/rollout_teacher_vs_base` | floor | How much the privileged teacher differs from the base at the rollout states. |
| `h3/null_anchor_weight` | anchor ramp | The anchor weight at this step. |
| `h3/grad/<term>_norm`, `h3/grad/cos_<a>_<b>` | `--h3_term_grad_every` | Per-term gradient norms and pairwise cosines. |
| `h3/adapter/delta_norm`, `h3/adapter/ema_rel_dist` | `--h3_adapter_stats_every` | Norm of the adapter delta; distance of the live weights from the EMA. |
| `val/loss` | validation | Held-out loss. |
| `val/field`, `val/field_cos`, `val/field_dist` | field probe | Field length over the base's, cosine to the base's field, and a combined distance, at noised data states. |
| `val/velocity_err_rel` | field probe | Adapted error over the base's error on the same target. |
| `val/drift/prompted_rel` | field probe | Distance of the prompted prediction from the base's, relative to the base's field length. |
| `val/drift/empty` | field probe | Distance of the empty-prompt prediction from the base's. |
| `val/base/empty_rms`, `val/base/prompted_rms`, `val/base/field_rel`, `val/base/cos_prompted_empty` (+ `/bin{k}`) | field probe | The frozen base alone: RMS of its empty-prompt and prompted predictions, field length over the prompted RMS, and the cosine between the two. A check of the reference every anchor and field metric uses. |
| `val/trigger/drift_gain`, `val/trigger/err_gain` | bare dataset config | Prompted drift with the trigger minus without; fit improvement with the trigger minus without. |
| `val/trigger/leak_share`, `val/trigger/leak_cos` (+ `/bin{k}`) | bare dataset config | The adapter's move on the bare caption projected onto its move with the trigger at the same item and state: the share of the trigger's update the bare prompt received, and the cosine between the two moves. Pairs only items at the same position in both sets; `val/trigger/leak_pairs` counts the paired item-and-sigma-bin states. |
| `val/trigger/drift_gain/bin{k}`, `val/trigger/drift_bare`, `val/trigger/err_rel_bare`, `val/trigger/pairs` | bare dataset config | The same per sigma bin; the bare-caption values; the number of paired items. |
| `val/rollout/field`, `val/rollout/field_cos` | rollout probe | Field length and direction at the states the adapted sampler reaches. |
| `val/rollout/x0_err`, `/step{i}` | rollout probe | Clean-clip error along the adapted model's own sampling trajectory; growth with `i` means compounding error. |
| `loss/guidance_null_anchor`, `loss/rollout_null_anchor` | anchor weights above 0 | Data-state and rollout-state null anchor terms. |
| `loss/base_preservation`, `loss/dop` | `--h3_base_preservation_loss_weight`, `--h3_dop_loss_weight` | Base-preservation and Differential Output Preservation terms. |
| `loss/audio_preservation` | `--h3_audio_preservation_loss_weight` | Scaled audio base-preservation MSE (`h3/audio_preservation_active` marks active steps). |
| `loss/cfg_consistency`, `loss/cfg_consistency_video`, `loss/cfg_consistency_audio` | `--h3_cfg_consistency_weight` | Mean squared error after dividing the guided prediction error by the guidance scale, before weighting by `W / P`. |
| `val/field_if_null_pinned` | field probe | Field length the adapter would have if its empty branch were held at the base's. |
| `h3/sigma_video`, `h3/sigma_audio` | always | Mean shifted sigma of the step's draw per modality. |
| `h3/video_sigma_effective`, `h3/mode_t2va`, `h3/mode_i2va`, `h3/caption_dropped` | `--h3_log_step_telemetry` | Effective video sigma, per-step `t2va`/`i2va` conditioning fractions, and empty-caption indicator; also enables a fast-fail non-finite loss check before backward. |
| `h3/*_active`, `h3/caption_dropped`, `h3/no_active_target` | the corresponding flag | 1.0 on steps where that path fired (guidance branch, base preservation, DOP, null anchor, rollout, caption or control dropout); `no_active_target` flags a step with nothing to supervise. |
| `*_std` | `--h3_validation_std` | Per-clip standard deviation of the pooled metric. |

Compare validation metrics with renders at the intended resolution and length. There is no universal
drift threshold for visible artifacts.

### Experimental recipe examples

These fragments supplement a working training command. Use a held-out dataset and the required empty-prompt
and teacher caches. Weights, thresholds and step counts are examples.

Common flags:

```shell
--network_module networks.lora_minimax_h3 --network_dim 16 --network_alpha 16 --h3_adaln_rank 16 \
--optimizer_type adamw8bit --learning_rate 1e-4 --timestep_sampling sigmoid \
--validation_dataset_config holdout.toml --validate_every_n_steps 250 --validate_at_start \
--save_every_n_steps 250 --h3_validation_field_probe --h3_validation_rollout_probe 4
```

**Ref2VA with a direction-only reference teacher (NAFP)**

```shell
--dit minimax_h3_ref2va_bf16.safetensors --h3_training_mode ref2va --reference_image_short_edge 384 \
--h3_rollout_supervision --h3_rollout_teacher_config teacher.toml --h3_rollout_teacher_privilege reference \
--h3_rollout_probability 0.5 --h3_rollout_steps 2 --h3_rollout_window 1 --h3_rollout_fused_teacher \
--h3_guidance_distillation_scale 5.0 --h3_guidance_loss_schedule constant --h3_guidance_loss_form normalized \
--h3_guidance_null_source frozen --h3_guidance_null_anchor_weight 1.0 --h3_caption_dropout_rate 0 \
--h3_rollout_field_floor 0.3 --h3_rollout_teacher_magnitude_weight 0
```

**Ref2VA with contrastive guidance and the same teacher (H-OPSD)**

```shell
--dit minimax_h3_ref2va_bf16.safetensors --h3_training_mode ref2va --reference_image_short_edge 384 \
--h3_rollout_supervision --h3_rollout_teacher_config teacher.toml --h3_rollout_teacher_privilege reference \
--h3_rollout_probability 0.5 --h3_rollout_steps 2 --h3_rollout_window 1 --h3_rollout_fused_teacher \
--h3_guidance_distillation_scale 3.5 --h3_guidance_loss_form contrastive
```

**FL2VA with keyframe supervision (H-OPSD)**

Cache the teacher with `--task fl2va` and the student with `--task t2va`.

```shell
--dit minimax_h3_fl2va_bf16.safetensors \
--h3_rollout_supervision --h3_rollout_teacher_config teacher.toml --h3_rollout_teacher_privilege keyframe \
--h3_rollout_probability 0.5 --h3_rollout_steps 4 --h3_rollout_window 2 --h3_rollout_fused_teacher \
--h3_guidance_distillation_scale 3.5 --h3_guidance_loss_form contrastive
```

For rollout supervision without contrastive guidance, omit `--h3_guidance_distillation_scale` and `--h3_guidance_loss_form`.

**FL2VA with a trigger and high-sigma gates (NAFP)**

The two `*_sigma_min` options apply the anchor and field floor at shifted video sigma 0.9 and above.

```shell
--dit minimax_h3_fl2va_bf16.safetensors \
--h3_rollout_supervision --h3_rollout_teacher_config teacher.toml --h3_rollout_teacher_privilege keyframe \
--h3_rollout_probability 0.5 --h3_rollout_steps 2 --h3_rollout_window 1 --h3_rollout_fused_teacher \
--h3_guidance_distillation_scale 5.0 --h3_guidance_loss_schedule constant --h3_guidance_loss_form normalized \
--h3_guidance_null_source frozen --h3_guidance_null_anchor_weight 0.5 --h3_caption_dropout_rate 0 \
--h3_rollout_field_floor 0.3 \
--h3_guidance_null_anchor_sigma_min 0.9 --h3_rollout_field_floor_sigma_min 0.9
```

**FL2VA with two-teacher distillation**

Start with a compatible teacher adapter and cache the trigger-free caption.

```shell
python minimax_h3_cache_text_encoder_outputs.py ... \
  --h3_dop_trigger "xyz style" --h3_dop_caption_mode bare

accelerate launch minimax_h3_train_network.py ... \
  --dit minimax_h3_fl2va_bf16.safetensors \
  --h3_dop_trigger "xyz style" --h3_dop_caption_mode bare \
  --h3_two_teacher_weights teacher.safetensors \
  --h3_two_teacher_loss_weight 1.0 --h3_two_teacher_bare_weight 1.0 --h3_two_teacher_data_weight 0.25
```

Or in one command, with the boundary at step 1000:

```shell
accelerate launch minimax_h3_train_network.py ... \
  --dit minimax_h3_fl2va_bf16.safetensors --max_train_steps 2000 \
  --h3_dop_trigger "xyz style" --h3_dop_caption_mode bare \
  --h3_rollout_supervision --h3_rollout_teacher_config teacher.toml --h3_guidance_distillation_scale 3.5 \
  --h3_two_teacher_snapshot_step 1000 \
  --h3_two_teacher_loss_weight 1.0 --h3_two_teacher_bare_weight 1.0 --h3_two_teacher_data_weight 0.25
```

Select the snapshot step using held-out samples. To repeat distillation separately, pass the saved
`<output_dir>/<output_name>-teacher-step<N>.safetensors` to `--h3_two_teacher_weights`.

## One-frame images and ordered FL2VA controls

> [!WARNING]
> **Custom conditioning is not supported by stock ComfyUI inference.** Arbitrary timed one-frame controls/targets,
> joint image slots, shared slot noise, non-default `--h3_reference_route` layouts and learned contexts combined with
> multimodal Qwen conditioning require this trainer's inference implementation. Loading the weights alone into stock
> ComfyUI does not reproduce these layouts. Use `minimax_h3_generate_video.py` or the training-time sampling path
> described below, with matching layout, route and noise settings. These are experimental features: implementation
> support does not establish a quality improvement.
>
> Ordinary FL2VA first/last endpoints, Ref2VA references and same-resolution aligned/timeline guides remain expressible
> with stock H3 nodes. The custom layout warning does not apply to those ordinary paths.

Use `--frame_count 1` to generate a PNG with a single target video latent. One-frame generation and three or more FL2VA controls are experimental; compare results with one or two controls before choosing a dataset layout.

Add these options to the [inference command](#inference), using the FL2VA checkpoint:

```bash
  --height 512 --width 512 --frame_count 1 \
  --condition_image /images/a.png \
  --condition_image /images/b.png \
  --condition_image /images/c.png \
  --one_frame "target_index=24,control_index=0;48;96" \
  --output result.png
```

Conditions are an ordered list: the first image is `<Picture 1>`, the second is `<Picture 2>`, and so on. The list order is preserved even when its timestamps are not sorted. `--first_frame` and `--last_frame` can instead supply the first two slots; do not combine these aliases with `--condition_image`.

`target_index` and `control_index` use non-negative pixel-frame indices at 24 fps. Supply exactly one control index per image. The target defaults to index 0 when no placement is given. Controls require explicit placement. A control at the target's timestamp encourages copying that image; use the same relative positions in training and inference. Use the model's picture alignment caption format to describe the relationship between the images and the target.

For a plain image, omit the condition images and control indices. Ref2VA image references use the usual `--reference_image` option and can set `--one_frame "target_index=24"`. Standalone audio references and video keyframe/guide options cannot be used in one-frame mode. Audio is not decoded for PNG output.

For training, use:

```toml
[[datasets]]
image_directory = "/data/targets"
control_directory = "/data/controls"
cache_directory = "/data/cache"
caption_extension = ".txt"
resolution = [512, 512]
batch_size = 1
fp_1f_clean_indices = [0, 48, 96]
fp_1f_target_index = 24
```

Match `target.png` with `target_0.png`, `target_1.png`, and `target_2.png` in the control directory. Image JSONL records can use `control_path_0`, `control_path_1`, and further numbered paths. Every record must have exactly as many controls as configured indices. Controls are converted to RGB and resized to the target bucket; alpha is not a mask. `fp_1f_target_index` is required with timed controls.

Add `--one_frame --task fl2va` to both [cache commands](#train-fl2va), and `--one_frame --h3_training_mode fl2va` to training. Latent caching requires both `--vae` and `--audio_vae`.

For plain image training, omit controls and their indices and use `--task t2va` for caching. For Ref2VA, omit `fp_1f_clean_indices`, use image controls as untimed references, cache with `--task ref2va`, and train with `--h3_training_mode ref2va`. One-frame mode is separate from `--h3_image_mode`, which constructs a short video target.

Training sample lines use repeatable `--ci` and placement through `--of`:

```text
Caption with numbered pictures --w 512 --h 512 --f 1 --s 30 --ci /images/a.png --ci /images/b.png --ci /images/c.png --of target_index=24,control_index=0;48;96
```

`--i` and `--ei` are the two-slot aliases and cannot be mixed with `--ci`.

`--skip_existing` rebuilds outdated one-frame latent caches; earlier endpoint-only caches require re-caching. Changing only timestamps rebuilds latents; changing control files also rebuilds text embeddings. Existing video caches retain their format.

In the dashboard, enable **One-frame images** for caching and training, then set the image dataset's control and target indices. For generation, enable **One-frame image**, enter the ordered condition paths and frame positions, and choose an output name; the output is a PNG.

### One-frame images with several target slots

One-frame mode can generate and train several target images jointly in one forward pass. Each target slot is its own
single-frame latent, encoded and decoded separately by the video VAE, placed at its own 24 fps pixel-frame index. Slot
indices may be negative.

| Option | Where | Values | Effect |
| --- | --- | --- | --- |
| `fp_1f_target_indices` | dataset | TOML array of signed integers | One index per target slot, in slot order. Replaces `fp_1f_target_index`; the two cannot be combined. With it, `fp_1f_clean_indices` may also be signed. |
| `--one_frame "target_indices=A;B;...,control_index=C;..."` | inference, `--of` in `--from_file` lines | signed integers | Same placement for generation. `target_index` keeps its non-negative single-target form. |
| `--h3_target_noise_coupling` | training, inference | `independent` (default), `shared` | `shared` starts every slot from slot 0's noise draw; each slot keeps an N(0, 1) marginal. Applies to every noise draw of a slot batch, rollout draws included. `shared` is rejected by training when no training dataset declares `fp_1f_target_indices`, and by inference without `target_indices`. |
| `--h3_reference_route` | text caching, training, inference | `dual` (default), `qwen_image_only`, `dit_latent_only`, `text_only` | Where one-frame timed controls and Ref2VA image references are shown: to Qwen3-VL and as DiT latent rows (`dual`, the released presentation), to Qwen3-VL only, as DiT rows only, or to neither. A route changes only which rows are emitted: dropped controls keep their part in the slot placement and dropped image references keep their rotary span, so target positions are the same under every route. |

Placement requirements:

- Every target and control index in the list form must be distinct. With two or more slots the dataset needs
  `multiple_target = true` and exactly one target image per slot; all slot images of a record must have the same pixel size.
- Indices are relative placements. When the smallest target or control index is negative, every index of that sequence is
  shifted by the same amount so the smallest lands on the first media position; non-negative placements are unchanged. A
  single non-negative slot packs exactly like `fp_1f_target_index`.
- Ref2VA references stay untimed; slots are placed after the reference block.

Dataset: slot images follow the conditioned-image `multiple_target` naming. In a directory, `X.png` (or `X_0.png`) with
caption `X.txt` is slot 0 and `X_1.png`, `X_2.png`, … are the next slots. In an image JSONL, `image_path_0`, `image_path_1`,
… are the slots (zero-padded suffixes such as `image_path_0001` are accepted; two keys for one index are an error); relative paths resolve against the JSONL. Timed controls keep `control_directory` / `control_path_N`.

```toml
[[datasets]]
image_directory = "/data/targets"
control_directory = "/data/controls"
cache_directory = "/data/cache_slots"
caption_extension = ".txt"
resolution = [512, 512]
batch_size = 1
multiple_target = true
fp_1f_target_indices = [-1, 0, 1]
fp_1f_clean_indices = [4]
```

Cache, train, and generate:

```shell
python minimax_h3_cache_latents.py --dataset_config dataset.toml --one_frame \
  --vae /models/MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors --skip_existing
python minimax_h3_cache_text_encoder_outputs.py --dataset_config dataset.toml --one_frame --task fl2va \
  --text_encoder /models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --text_encoder_quantization nvfp4_awq --h3_reference_route dual --skip_existing
accelerate launch minimax_h3_train_network.py ... --one_frame --h3_training_mode fl2va \
  --h3_target_noise_coupling independent --h3_reference_route dual
python minimax_h3_generate_video.py ... --height 512 --width 512 --frame_count 1 \
  --condition_image /images/control.png --one_frame "target_indices=-1;0;1,control_index=4" \
  --h3_target_noise_coupling independent --output layers.png
```

Generation writes one PNG per slot, named `<output stem>_<slot>_index<index>.png` (here `layers_000_index-1.png`,
`layers_001_index0.png`, `layers_002_index1.png`); `--output` itself is not written. Audio is not decoded.

- The route's Qwen3-VL half is fixed when the text cache is written: pass the same `--h3_reference_route` to text caching,
  training, and inference. Training rejects a text cache written with a different route. Latent caches do not depend on the
  route. A route other than `dual` requires one-frame timed controls (`--one_frame --task fl2va`) or image-only Ref2VA
  references, and cannot be combined with `source_modality_probabilities`, `--h3_image_mode`, or teacher conditions.
  Training previews support these routes and inherit the training route; specify the matching sample layout above.
- Training logs `loss/target_slot{k}` for each slot when a batch has two or more slots. A loss mask applies to every slot of
  its record.
- The LoRA records `ss_h3_target_slots`, `ss_h3_target_indices`, `ss_h3_target_noise_coupling`, and a non-default
  `ss_h3_reference_route`. Inference warns when the request's route, slot count or indices, or coupling differ from the
  LoRA's, including a slot LoRA used without `target_indices` and a LoRA without slots used with them.
- Changing slot indices rebuilds latent caches under `--skip_existing`; changing slot images also rebuilds text caches;
  changing the route rebuilds text caches.
- Slots attend to each other and to the controls in one joint pass, so jointly generated slots are not equivalent to
  generating each slot on its own, and a LoRA trained with slots expects the same slot count and placement at inference.
- The dashboard dataset editor accepts a comma-separated signed target-index list and the Ordered Image Targets toggle.
  Use the list instead of the scalar target index. The cache page exposes teacher conditions and reference route; use
  Extra CLI arguments to supply the matching route for training and inference.

## Training dashboard

> [!WARNING]
> Review every generated command before starting a long or expensive job.

The dashboard generates and runs H3 caching, training, and inference commands, and shows live output, metrics, and samples.
Contributed by [@Ada123-a](https://github.com/Ada123-a). The optimizer **Set** button fills in the Automagic3 values from
[Optimizers](#optimizers).

Install the dashboard Python dependencies. Release checkouts include the prebuilt frontend, so users do not need Node.js or npm:

```bash
pip install -e ".[dashboard]"
```

Start it from the repository root and open <http://127.0.0.1:7860>. `--host` defaults to `0.0.0.0`, so pass `--host 127.0.0.1`
explicitly to keep it local:

```bash
python -m musubi_tuner.gui_dashboard --host 127.0.0.1 --port 7860
```

On Windows, run `launch_musubi_dashboard.bat`, which passes `--host 127.0.0.1`. Create or load an H3 project, fill in the DiT, video/audio VAE, Qwen3-VL encoder, and dataset paths, review the generated commands, then cache and train. The tokenizer path is optional; blank uses the bundled metadata. Inference can inherit the Caching page's conditioner quantization and streaming settings or override them, including BF16 and zero streamed blocks. **Stop** requests a graceful shutdown so a state checkpoint can be written; keep `--save_state --autoresume` enabled to resume from the latest complete matching state.

On **Training**, select LoRA, LoKr or LoHa. The LoKr factor, NoRA mode, LoRA+ ratio and SDS-LoRA toggle edit **Extra network args** directly.
Switching adapter families removes incompatible network arguments. Review custom arguments in **Advanced options**.
CFG consistency requires empty guidance in the text cache. **Blocks per pinned allocation** defaults to 1 (automatic splitting when useful).
For larger pools, use pinned, block-level H2D-only swap.

For dense H3 full fine-tuning, select **MiniMax H3 (dense BF16)** on the Full Fine-Tune page. It uses the shared H3 dataset and caching settings and has separate H3 training, output, and resume settings. Existing Full Fine-Tune projects continue to select LTX-2 until changed explicitly. Quartet-II and MXFP8 remain optional; the dashboard does not install their native prerequisites.

**Defer ring writeback** requires the trainable ring. Block and parameter freezing are CLI-only.

**Advanced dense H3 options** accepts only the exact option names listed on that page; it validates their values and runs the
dense trainer's argument checks before launch. The list includes reference routing and timing, conditioning and losses,
activation offload, dense kernels, previews, field-probe validation, AdaLN rank and resume-as-new-shard. Dataset, trainer,
adapter, sparse-attention, and optimizer-hook overrides are not accepted in this field. Caption and visual token limits
must match the text cache; set non-default limits here. For a new dense field-probe run enable validation at start and
cache empty guidance conditioning; a resumed run needs the saved step-zero reference described above.
Qwen-control dropout is not exposed for dense FFT: a cache item without Qwen controls has no control-free twin, while
the trainer can still request one on a dropout step.

> [!WARNING]
> The dashboard can launch arbitrary training processes with the permissions of its user. Do not bind it to a public interface unless access is protected. For remote use, keep `--host 127.0.0.1` and use an SSH tunnel.

Frontend developers can rebuild the bundled assets with `npm ci && npm run build` in `src/musubi_tuner/gui_dashboard/frontend`.
