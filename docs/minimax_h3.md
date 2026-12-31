# MiniMax H3

MiniMax H3 supports adapter training, BF16 full fine-tuning and joint video/audio generation.

The standard video pipeline uses 24 fps and frame counts of `17k+5`. The VAE encodes the first 5 frames as 2 latent frames and each additional 17 as 5 more. Use these increments when sizing clips to fit VRAM. Video latents have 24 channels, 16× spatial compression and a `(1, 2, 2)` patch size.
Stereo audio uses 32 kHz and 32 latent channels at 40 latent frames per second. The default video and audio shifts are 12 and 3.

Two released transformers, with different conditioning contracts:

| Checkpoint | Covers |
| --- | --- |
| **FL2VA** | text-to-video, first-frame I2V, first+last keyframes, last-frame L2V, video-only, audio-only, still images |
| **Ref2VA** | arbitrary image, video, and audio references |

## Table of contents

<a id="contents"></a>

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
  - [Cache controls](#cache-controls)
- [Training](#training)
  - [Optimizers](#optimizers)
  - [LoRA targets](#lora-targets)
    - [LoRA+ and EVA](#lora-and-eva)
  - [SDS-LoRA](#sds-lora)
  - [LoKr and LoHa](#lokr-and-loha)
  - [Regional compilation](#regional-compilation)
  - [Key options](#key-options)
    - [Attention and sparse routing](#attention-and-sparse-routing)
    - [Compilation, kernels, and adapters](#compilation-kernels-and-adapters)
    - [Activation checkpointing and offload](#activation-checkpointing-and-offload)
    - [Sampling, timesteps, and loss schedule](#sampling-timesteps-and-loss-schedule)
    - [Checkpointing and sample decoding](#checkpointing-and-sample-decoding)
    - [Sparse attention](#sparse-attention)
  - [Saving and resuming](#saving-and-resuming)
  - [Memory and speed](#memory-and-speed)
    - [LoRA base-weight precision chooser](#lora-base-weight-precision-chooser)
    - [Block swap and activation checkpointing chooser](#block-swap-and-activation-checkpointing-chooser)
  - [Training modes](#training-modes)
  - [Auxiliary objectives](#auxiliary-objectives)
    - [Differential Output Preservation](#differential-output-preservation)
    - [CREPA](#crepa)
  - [Validation](#validation)
  - [Sampling during training](#sampling-during-training)
  - [Diagnostics](#diagnostics)
  - [Train a learned context](#train-a-learned-context)
    - [Without an existing dataset](#without-an-existing-dataset)
    - [With an existing dataset](#with-an-existing-dataset)
    - [Train](#train)
  - [Train a slider LoRA](#train-a-slider-lora)
  - [VA-Judger LoRA post-training](#va-judger-lora-post-training)
    - [VA-Judger controls](#va-judger-controls)
- [Full-parameter BF16 training](#full-parameter-bf16-training)
  - [Full-parameter BF16 options](#full-parameter-bf16-options)
- [Training a guidance-distilled model](#training-a-guidance-distilled-model)
  - [Plain LoRA](#plain-lora)
  - [Baseline: frozen training adapter](#baseline-frozen-training-adapter)
  - [Training a guidance-restoring adapter](#training-a-guidance-restoring-adapter)
  - [Experimental alternatives](#experimental-alternatives)
    - [Teacher matching](#teacher-matching)
    - [Contrastive guidance loss](#contrastive-guidance-loss)
    - [Frozen-null target with the null anchor](#frozen-null-target-with-the-null-anchor)
    - [Direct guidance-field preservation](#direct-guidance-field-preservation)
    - [Reverse-distillation CFG-consistency](#reverse-distillation-cfg-consistency)
    - [Orthogonal projection target](#orthogonal-projection-target)
    - [One-run adapter reamplification](#one-run-adapter-reamplification)
    - [SOAR correction training](#soar-correction-training)
    - [Rollout supervision](#rollout-supervision)
      - [Building the teacher dataset](#building-the-teacher-dataset)
    - [Field length floor](#field-length-floor)
    - [NAFP: Null-Anchored Field Preservation](#nafp-null-anchored-field-preservation)
    - [Two-teacher distillation](#two-teacher-distillation)
    - [Additional controls](#additional-controls)
  - [Metrics](#metrics)
  - [Experimental recipe examples](#experimental-recipe-examples)
- [One-frame images and ordered FL2VA controls](#one-frame-images-and-ordered-fl2va-controls)
  - [One-frame images with several target slots](#one-frame-images-with-several-target-slots)
- [Training dashboard](#training-dashboard)

## Quick start

> [!TIP]
> Upstream [Musubi Tuner](https://github.com/kohya-ss/musubi-tuner) also supports MiniMax H3. Try the upstream implementation first unless you specifically need these H3 extensions or dashboard.

1. Follow the upstream Musubi Tuner [installation instructions](https://github.com/kohya-ss/musubi-tuner#installation), including its Python and PyTorch requirements.
2. Download the checkpoints in [Model download](#model-download).
3. Configure Accelerate as described in the upstream [usage guide](https://github.com/kohya-ss/musubi-tuner#configuration-of-accelerate).
4. Follow one complete workflow: [Train FL2VA](#train-fl2va) or [Train Ref2VA](#train-ref2va). Each starts with a TOML dataset and includes both cache commands and the matching training command.
5. Use [Dataset](#dataset), [Key options](#key-options), and [Memory and speed](#memory-and-speed) as reference material after the basic workflow works. The optional [training dashboard](#training-dashboard) generates and runs these commands from a form; its dataset form covers the common target and source directories, TOML covers the complete modality matrix.

This page documents only the MiniMax H3 files, contracts, and commands that differ from upstream Musubi Tuner.

## Workflow chooser

Choose the transformer family and pass the same `--task` to both cache commands. The last column lists additional requirements.

| Training objective | Example and dataset contract | Transformer | Cache `--task` | Additional required arguments |
| --- | --- | --- | --- | --- |
| Text-to-image | [`image_fl2va.toml`](../examples/minimax_h3/image_fl2va.toml): `target_image_directory` or `image_jsonl_file`, with `target_modalities = ["image"]` | FL2VA | `t2va` | None |
| First-image-conditioned image editing | [`image_fl2va_first.toml`](../examples/minimax_h3/image_fl2va_first.toml): one basename-matched control per target | FL2VA | `fl2va` | Both cache commands: `--h3_image_mode first` |
| First+last-conditioned image editing | [`image_fl2va_first_last.toml`](../examples/minimax_h3/image_fl2va_first_last.toml): two ordered controls per target | FL2VA | `fl2va` | Both cache commands: `--h3_image_mode first_last` |
| Text-to-video+audio | [`t2va.toml`](../examples/minimax_h3/t2va.toml): `target_video_directory` or `video_jsonl_file`, with `target_modalities = ["video", "audio"]` | FL2VA | `t2va` | None |
| Text-to-video only | [`video_only.toml`](../examples/minimax_h3/video_only.toml): `target_modalities = ["video"]` | FL2VA | `t2va` | None |
| Text-only LoRA from references seen only by the teacher | Video targets for `first,last`/`ref`; image JSONL or reference directories for `subject_ref` | FL2VA | `t2va` | Text cache: `--teacher_conditions KIND`; trainer: `--h3_teacher_matching --h3_teacher_conditions KIND` (see [Teacher matching](#teacher-matching)) |
| Text-to-audio only | [`audio_only.toml`](../examples/minimax_h3/audio_only.toml): `target_audio_directory` or `audio_jsonl_file`, with `target_modalities = ["audio"]` | FL2VA | `t2va` | None |
| Video-to-audio | [`av.toml`](../examples/minimax_h3/av.toml): `target_modalities = ["video", "audio"]` | FL2VA | `t2va` | `--h3_observed_modality video` |
| Audio-to-video | [`av.toml`](../examples/minimax_h3/av.toml): `target_modalities = ["video", "audio"]` | FL2VA | `t2va` | `--h3_observed_modality audio` |
| First-frame image-to-video+audio | [`i2va.toml`](../examples/minimax_h3/i2va.toml): video source; first frame comes from the target | FL2VA | `i2va` | None |
| First+last-frame-to-video+audio | [`fl2va.toml`](../examples/minimax_h3/fl2va.toml): video source; keyframes come from the target | FL2VA | `fl2va` | None |
| Last-frame image-to-video+audio | [`l2va.toml`](../examples/minimax_h3/l2va.toml): video source; last frame comes from the target | FL2VA | `l2va` | None |
| Fixed arbitrary references, video target | [`ref2va.toml`](../examples/minimax_h3/ref2va.toml): `source_*_directory` references; an audio target may carry references too | Ref2VA | `ref2va` | `--h3_training_mode ref2va` |
| Fixed arbitrary references, image target | [`image_ref2va.toml`](../examples/minimax_h3/image_ref2va.toml) | Ref2VA | `ref2va` | `--h3_training_mode ref2va` |
| References plus target-derived timeline guides | [`ref2va_guides.toml`](../examples/minimax_h3/ref2va_guides.toml) | Ref2VA | `ref2va` | `--h3_training_mode ref2va`; [`--h3_guide_specs`](#training-modes) or target-derived keyframes |
| References plus an external aligned video guide | [`ref2va_aligned_guide.toml`](../examples/minimax_h3/ref2va_aligned_guide.toml) | Ref2VA | `ref2va` | `--h3_training_mode ref2va`; `aligned_guide_indices` |
| Zero-or-more arbitrary references | [`ref2va_omni.toml`](../examples/minimax_h3/ref2va_omni.toml): set `target_modalities` for the JSONL target; rows may omit references or use numbered `control_path_N` | Ref2VA | `ref2va_omni` | `--h3_training_mode ref2va_omni` |

For observed-modality objectives, the option names the modality supplied as clean **conditioning**, not the prediction target:
`--h3_observed_modality video` defines video-to-audio training. See [Training modes](#training-modes) for the corresponding
noise and loss contracts.

## Model download

All files come from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3):

| File | Needed for |
| --- | --- |
| [`diffusion_models/minimax_h3_fl2va_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_bf16.safetensors) | Default for FL2VA conditioning |
| [`diffusion_models/minimax_h3_ref2va_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_bf16.safetensors) | Ref2VA conditioning |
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

The package includes tokenizer and processor metadata. Omit `--tokenizer` unless overriding the bundled path. Use the correct component for each slot (for example, a transformer for `--dit`).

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

### Choose an FL2VA task

Use the [workflow table](#workflow-chooser) to select `--task` for both cache stages. Latent caching validates one-frame controls, and text caching selects the conditioning presentation.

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
  --dataset_config dataset.toml --task t2va \
  --vae /models/MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors \
  --device cuda \
  --skip_existing
```

- Keep `--audio_vae` when any target or reference includes audio; keep it for `--one_frame` too. Otherwise omit it for image-only and video-only data.
- Set `--h3_video_vae_chunk_cache_dir DIR` to reuse video VAE moments on disk for identical 17-frame clips and 5-frame tails, including matching 5-frame prefixes of cached clips. Disabled by default.
- To reduce convolution memory for long audio, set `MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS=auto` (200 latent steps per encoder chunk, 256 per decoder chunk) or set one positive chunk size for both. Encoder attention still spans the full clip.
- To decode and resize Ref2VA references on the CPU while the GPU encodes target videos, set `MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS=auto` (up to four workers) or specify a positive worker count. One-frame targets encode after prefetch.
- Omit `--vae` only for audio-only targets with no visual references.
- `--skip_existing` validates and reuses compatible caches. On a large, unchanged dataset add `--faster_check`; it fully validates `--faster_check_samples` items (default 8) first, but cannot detect a source file replaced in place.
- `--vae_dtype` defaults to `float32` for H3 and sets the default stored latent dtype; the VAE retains its checkpoint precision. `--latent_cache_dtype {float32,float16,bfloat16}` overrides the stored dtype. A mismatch makes `--skip_existing` recache into the same filename.
- `--num_shards N --shard_index I` runs deterministic shard `I` (`0 <= I < N`). Use the same pair for latent and text caching and run every index to complete the cache.

### Cache FL2VA text embeddings

Text caching checks for missing or blank captions before loading Qwen and reports the affected files. Set `--task` to the value chosen in [Choose an FL2VA task](#choose-an-fl2va-task). This example uses `t2va`:

```shell
python minimax_h3_cache_text_encoder_outputs.py \
  --dataset_config dataset.toml \
  --text_encoder /models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --text_encoder_quantization nvfp4_awq \
  --h3_text_encoder_blocks_to_stream 50 \
  --task t2va --device cuda \
  --skip_existing
```

This example loads the pre-quantized conditioner. See [Pre-caching](#pre-caching) for BF16, quantization and streaming options.

- `--text_encoder_dtype bfloat16` is the required compute dtype for text-cache generation and the default.
- Add `--cache_guidance_empty` if training will use caption dropout or guidance distillation.

### Start FL2VA training

> [!NOTE]
> MiniMax H3 checkpoints are guidance-distilled. Plain LoRA training without a training adapter
> can weaken prompt guidance and produce soft, low-contrast results. See
> [Training a guidance-distilled model](#training-a-guidance-distilled-model).

The command below trains plain LoRA as a reference for comparison.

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
- Pinned transfers lock weights in host RAM. See [Memory and speed](#memory-and-speed) for sizing and alternatives.

Track [validation](#validation), run [training previews](#sampling-during-training), or try a saved adapter in [inference](#inference).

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
  --dataset_config dataset.toml --task ref2va \
  --vae /models/MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors \
  --device cuda \
  --skip_existing
```

The VAE encodes both targets and DiT-side references. Keep `--audio_vae` if a target or reference has audio. Keep `--vae` even for an audio-only target when it has an image or video reference. See [Inference](#inference) for reference sizing and cache identity.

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

See [Pre-caching](#pre-caching) for conditioner memory options and [Dataset](#dataset) for reference dropout.

### Start Ref2VA training

This is a plain LoRA comparison run. See the [guidance warning](#start-fl2va-training) before choosing an objective.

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
| `--reference_image` / `--reference_video` / `--reference_audio` | Carry appearance or sound into a new scene with up to 9 images, 3 videos and 3 audio references (12 total); audio must accompany an image or video. A reference video's own soundtrack is included automatically, so do not also pass it as `--reference_audio`. Requires the Ref2VA checkpoint. |
| `--reference_image_size_mode` | Ref2VA image sizing: `short_edge` keeps the released behavior; `target_area` preserves aspect ratio and uses approximately the target output area to reduce token count on small canvases. |
| `--reference_image_short_edge` | Reference-image short edge in `short_edge` mode (default 2048). |
| `--reference_image_max_pixels` | Limit the target area before rounding to the nearest 32-pixel grid. The final image can slightly exceed this value. Use `0` for the output area. Applies only in `target_area` mode. |
| `--h3_text_visual_max_pixels` | Limit each Qwen image or sampled video frame before the processor applies its own size rules. Default `0` leaves sizes unchanged. |
| `--h3_text_visual_max_tokens` | Share a total Qwen visual token limit across all images and sampled video blocks in one presentation, including visual controls. Default `0` disables the limit. |
| `--reference_video_short_edge` | Reference-video short edge (default 768, minimum 32). Lower values reduce Ref2VA reference rows, compute time, and VRAM. |
| `--reference_video_max_pixels` | Maximum pixels per reference-video frame after aspect-preserving resize (default 768×1344, minimum 1024). The cap is enforced on the final 32-aligned dimensions, so extreme aspect ratios are downscaled rather than rounded back over it. |
| `--reference_video_fps` | Subsample every reference video to this many frames per **source** second so the clip conditions the model beyond only its opening span. `0` (default) truncates the reference to the target's frame count. Frame `k` is source frame `floor(k × source_fps / F + 0.5)`, and the result is snapped to the nearest legal reference length (`1` or `17n+5`) within the target's frame budget, truncating or padding with the final frame to reach it. The paired soundtrack still covers only the clip's opening span. |
| `--h3_reference_video_stride_rope` | Optional in training and inference; match the setting used by the adapter. Space reference-video positions by `24 / min(reference_video_fps, source_fps)`, preserving audio and target cadence. Requires positive FPS. Use when elapsed source time matters. |
| `--lora_weight` / `--lora_multiplier` | Repeat both options in load order. Missing multipliers default to `1.0`. Reduce strength if motion or prompt response suffers. ComfyUI key names are converted; incompatible module keys are rejected. |
| `--compile_backend` / `--compile_mode` | Compile for repeated runs at stable shapes. Inference compiler backend and mode when `--compile` is enabled. Defaults are `inductor` and `max-autotune-no-cudagraphs`. |
| `--compile_dynamic` / `--compile_cache_size_limit` | Set dynamic-shape handling (`true`, `false`, or `auto`) and the Dynamo graph cache limit. For variable sequence lengths, raise the limit to keep more graph variants in memory before eager fallback. PyTorch versions that alias `torch._dynamo.config.cache_size_limit` to `torch._dynamo.config.recompile_limit` propagate it automatically. The trainer also passes `recompile_limit` directly to `torch.compile` when supported, including for autograd workers. |
| `--h3_learned_context` | Prepend a post-Qwen H3 learned context; multimodal composition uses native H3 inference, while text-only composition can use stock Load Conditioning. Repeat the option to concatenate contexts in command-line order. It composes with all attached LoRAs. |
| `--h3_learned_context_multiplier` | Scale the corresponding learned context; omitted entries default to `1`. A value of `0` removes that context completely. Negative values are allowed for experimentation but are not a mathematically guaranteed inverse because context tokens influence nonlinear attention rather than adding a direction directly to the latent. |
| `--steps` | Sigma grid points including terminal zero, so `20` gives 19 intervals. Euler uses one evaluation per interval by default. RES 2S, active null guidance and two-pass generation add evaluations. |
| `--latent_upscaler` / `--latent_upscale_scale` | Apply a trained latent upscaler for larger output before decoding. The default scale `1.0` leaves the latent unchanged. |
| `--first_pass_scale` / `--first_pass_steps` | Draft motion cheaply at this canvas scale, then refine at full size. `0` disables the first pass; its step count otherwise defaults to `--steps`. |
| `--second_pass_strength` | Fraction of the denoising schedule used by the full-size refinement; default `0.5`. |
| `--first_pass_lora` | Apply attached LoRAs to the first pass as well as the refinement; enable when the concept must shape the initial composition. |
| `--h3_null_guidance_scale` | Try stronger prompt guidance if an adapter gives weak contrast. With `--lora_weight`, combine the base empty prompt and adapted prediction as `null + scale * (prompted - null)`. Default `0` disables guidance. `1.0` also skips the extra forward, as does a first pass without adapters. |

For targets near 512×512, `--reference_image_size_mode target_area --reference_image_max_pixels 262144`,
`--reference_video_short_edge 512 --reference_video_max_pixels 458752`, and `--h3_text_visual_max_pixels 262144` reduce Ref2VA
tokens (keep `--reference_video_fps 0` when testing spatial changes). `--h3_text_visual_max_tokens` divides a shared merged
32×32 Qwen visual token budget equally across all images and sampled frame pairs without changing VAE or audio rows (stock
ComfyUI does not automatically reproduce this resize policy). Match both Qwen limits across text caching, training and
inference, and rebuild the text cache when either changes.
Cache identity depends on reference sizing and sampling. Match `--reference_video_short_edge`, `--reference_video_max_pixels` and `--reference_video_fps` across both cache stages and training. Rebuild both caches after changes.
Inference reads media directly. Match training sizes, FPS and stride RoPE for comparable conditioning. Lower resolution saves memory at the cost of fine detail.
Stride RoPE needs source rates in the latent cache. Rebuild without `--skip_existing` if missing. Above the source FPS, Qwen uses requested timestamps and DiT uses the effective source rate.

Reference-video FPS sampling and source-time RoPE are native H3 options. Stock ComfyUI does not automatically reproduce
this preprocessing and timing; use native inference for an adapter trained with these settings.

For a conditioned still image, select `--h3_image_mode first` with `--first_frame`, or `first_last` with both endpoint
images, and use an image extension for `--output`. The default 5-frame grid is decoded through the video VAE and
`--h3_select_frame` chooses the saved frame; the audio VAE is not required for image-file output.

`--fp8_base`, `--int8_convrot_base`, and the block-swap options are available here too. Video output is a synchronized H.264/AAC MP4
with a JSON sidecar recording prompt, geometry, schedule, LoRA names, timings, and memory peaks.

For `minimax_h3_generate_video.py`, `--dtype` selects `bfloat16` (default), `float16` or `float32`.
`--tokenizer` overrides the bundled tokenizer path.
For memory limits, see [Memory and speed](#memory-and-speed). H3 inference accepts `--block_swap_h2d_only`
with `--blocks_to_swap` and does not require gradient checkpointing.

### VIVA post-encoder visual compression

**[NON-DENSE / SPARSE-ROUTING OPT-IN]** Ref2VA LoRA, including omni, and native
Ref2VA previews only. Dense FFT rejects these settings. Stock ComfyUI cannot
reproduce the compressed layout. To compare previews, use the same seed and
add `--h3_ref_visual_token_keep_ratio 0.15 --h3_ref_visual_token_compress_mode merge`
to the second run. Training previews inherit the training settings.

The shared ratio defaults to `1.0` (off). `--h3_ref_qwen_visual_keep_ratio` and
`--h3_ref_vae_visual_keep_ratio` override it independently. Each ratio is in
`(0, 1]`. `--h3_text_visual_max_tokens` limits inputs before Qwen
encoding. VIVA works on those cached features after packing, so changing only
VIVA needs no new cache. It retains the original rotary coordinates.

Each Qwen VIDEO span and each visual VAE reference keeps the rounded-up
fraction of rows. Selection combines coverage with distance from the mean.
Qwen spans keep both endpoints when at least two rows fit. VAE video coverage
includes every frame when the budget permits. Text, padding, audio, aligned
guides, keyframe rows and targets remain intact. `drop` selects rows directly.
The default `merge` assigns each discarded row to its closest retained row by
cosine similarity within the segment and computes
`(kept + sum(assigned)) / (1 + count(assigned))` in FP32. Both modes are lossy.

Miowtion (`--h3_miowtion_predictor`) and block-sparse attention see a
shorter protected reference prefix, reducing effective attention density
alongside sparse target routing. Avoid `--h3_pack_clips` and reference
sparse routing (`--h3_sparse_router`), which require other layouts.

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

New context files contain a post-Qwen `conditioning` tensor shaped `[1, tokens, 5120]`.
For a **text-only** prompt, stock ComfyUI can load this file using **Load Conditioning** (`ConditioningLoader`), then
prepend it with **Conditioning (Concat)**: context on `conditioning_to`, encoded prompt on `conditioning_from`.
For text-only replace, use the loaded conditioning alone. Nonzero multipliers can use **Conditioning (Multiply)**; at zero,
omit the prefix entirely rather than leaving zero-valued tokens. Concatenate multiple contexts in CLI order.
Do not use `embedding:my_context`: textual inversion inserts values before Qwen, whereas these contexts are trained after Qwen.

**Multimodal context composition requires native H3 inference or training previews.** Stock Concat does not combine the
H3 token tags and reference metadata needed for multimodal reference-conditioned prompts.

In the dashboard's H3 Inference page, a prompt file runs batch generation into the selected output directory;
clear the single-prompt field when using it. Generation controls expose the sampler and schedule, while advanced
output controls accept ordered learned-context files and composition. Reference routing and shared target noise are
custom H3 conditioning modes and require the native H3 generator for matching behavior.

### FL2VA sampling methods and schedules

Choose `--sampler euler|sde|res_2s|res_2m` and `--base_schedule linear|beta|beta57`.
Defaults are Euler and linear. `--video_shift` and `--audio_shift` default to 12 and 3;
custom values must be finite and positive.

Only `sde` accepts nonzero `--sde_eta` in `[0, 1]` to add noise. Only `res_2s` accepts `--res_c2` other than `0.5` for its interior node in `(0, 1]`.
Use Euler with the released shifts as a baseline and compare solvers at equal evaluation budgets.
Equivalent hyphenated names are `--base-schedule`, `--video-shift`, `--audio-shift`, `--sde-eta` and `--res-c2`.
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

| Reference need | Setting |
| --- | --- |
| Soundtrack from a video or a synchronized file | `source_video_audio_embedded = true` or `source_video_audio_paired = true` respectively. A video directory alone gives visual references. |
| One role for a video directory | `source_video_audio_mode` selects video, sound or both. |
| Fixed roles across assets or per record | `source_reference_modality` for the bundle, `source_reference_modalities` for ordered assets, or JSONL `control_modality_N` for individual overrides. |
| Vary available modalities during training | `source_modality_probabilities` samples presentations to train with missing sound or visuals. |

Audio-only references are supported in training. Pair sound with an image or video for released inference.

`source_video_audio_mode = "video"`, `"av"`, or `"audio"` explicitly selects the contribution of every matched video in `source_video_directory`. Image sources remain independent. This option requires a video directory and cannot be combined with the embedded/paired flags or the reference-role options below. AV and audio modes cannot also declare a separate source-audio directory. Keep `source_modalities` consistent with the selected contribution: audio mode contributes audio, AV contributes video and audio.

Use `source_reference_modality = "av"`, `"video"`, or `"audio"` for one role across the complete reference bundle, or `source_reference_modalities = ["video", "audio"]` for ordered roles. The fixed and ordered forms are mutually exclusive. Unpaired bundle order is all image matches, then video matches, then audio matches; paired video/audio is one asset after any images. Within a directory, the unnumbered basename comes first, followed by numeric suffix order. An ordered list must match every target's resolved reference count exactly. AV requires a video; visual roles accept images or videos; audio roles accept videos or audio. Audio from a paired asset uses its paired audio file; visual-only selection removes that audio contribution.

Fixed or ordered reference roles cannot combine with `source_modality_probabilities` or per-record `control_modality_N` overrides. Aligned-guide indices refer to the final bundle and must select video assets. Dataset values override `general` values; conflicting inherited fixed/list choices are rejected. An embedded-video project without an explicit contribution mode retains its AV meaning; select audio mode for soundtrack-only references.

Both caches track reference files, order, roles and aligned-guide indices. Rerun both commands after changes. Omit `--faster_check` after replacing files in place.

A dataset may read its latents from another dataset's cache: `latent_cache_directory` points at that directory while
`cache_directory` keeps the dataset's own text-encoder outputs. It exists for rollout-teacher datasets that share the
student's clips; see [Building the teacher dataset](#building-the-teacher-dataset).

For modality dropout, provide probabilities in `[av, video, audio]` order:

```toml
source_modality_probabilities = [0.5, 0.25, 0.25]
```

The text cache stores every enabled presentation and training draws one mode per item. The same draw is reused by the trainable,
guidance, and preservation forwards. Video-only removes reference soundtracks; audio-only retains image references as visual
anchors and sound from paired or embedded AV. After probability changes recache text only, with full checks.
Every enabled mode must leave at least one reference of some kind, checked when the dataset config is parsed:
a nonzero `video` weight needs an image or video reference. A nonzero `audio` weight needs an image, an audio source, or a video
explicitly declared as paired or embedded AV; a plain `source_video_directory` is visual-only. Audio-only survivors are permitted; the
off-distribution limitation above applies to them. On a reference set that is already audio-only the `audio` mode is the identity — it selects exactly
the same references as `av` — so dropout between those two weights has no effect there.

Reference audio is cropped or zero-padded to a canonical sample count (`temporal_shape`): audio paired with a video reference is
sized to that video's span, while a standalone audio reference is sized to the target's frame count. Reference rows carry no
validity mask, so padding added to a short reference track is
indistinguishable from silence to the model; keep reference audio at least as long as its reference video.

### External aligned video guides

To train a LoRA with a pose, depth or motion video aligned to the target timeline, select one or more source-video references with
`aligned_guide_indices`. The selected video is sampled on H3's 24-fps timeline, padded or cropped to the target duration,
and resized to the target bucket before VAE encoding. Its clean latents carry timestep label `0.999` and contribute no loss.
The guide bypasses Qwen3-VL and contributes only DiT-side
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
retain their order within each modality. JSONL uses `control_path_N` order. Select a video. AV entries drop embedded or paired audio with a warning.
Use an unaligned reference for sound. After encoding, the guide's latent geometry must equal the target latent geometry exactly. Re-cache both latents and text outputs after changing the list.
`source_modality_probabilities` is incompatible with aligned guides because the latent and text cache presentations must carry
the same aligned-guide count.

Ordinary video references start at the current reference-media RoPE time and advance that clock. An aligned guide does not
advance the reference clock. Instead, every guide latent at `(t, y, x)` receives the same three-dimensional position ID as the
target latent at `(t, y, x)`. Token values, token tags, conditioning timesteps, and the attention graph are otherwise unchanged.
Relative to packing the same video as an ordinary reference, this removes only the positional offset between the two streams;
it does not add a loss term or expose additional target data. Measure its effect against an ordinary-reference run with the
same data and training parameters. The equivalent inference layout is a full-length guide beginning at pixel frame zero:
`--guide_video 0:/path/to/guide.mp4`.

### Qwen control visuals

Choose Qwen controls for semantic cues without extra DiT rows. Choose `source_*` for detailed visual references in the latent sequence.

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
files (`qwen_control_fingerprint`): any change rebuilds it with full `--skip_existing` checks; latent caches are unaffected.

For CFG-style control dropout, cache with `--h3_qwen_control_dropout` — every item that carries controls also stores a
control-free presentation — and train with `--h3_qwen_control_dropout_rate P`, one synchronized draw per step that feeds the
same presentation to the guidance and base-preservation branches. The extra presentation doubles the text-encoding work and the cached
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
  learning rate (default `weighted`, alias `active`). `--h3_loss_mask_normalization full` divides by the full latent element count instead, so less
  coverage also means less total gradient.
- During latent caching `--h3_loss_mask_pooling max|average|nearest` reduces pixel weights to the latent grid: `max`
  keeps small regions, `average` keeps their fractional coverage, `nearest` samples without mixing. Changing the
  pooling mode invalidates matching masked latent caches. Masks are aligned with the target crop during caching and
  pooled over H3's 5/17-frame latent windows.

For example, set `loss_mask_directory = "/data/masks"` in the target dataset.

### Target modalities

For multiple video buckets, list the frame counts in one dataset.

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
  --h3_lora_targets "attention;audio"
```

See [LoRA targets](#lora-targets) for the audio input and output projections.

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

H3 has one visual output stream. Images and videos are alternative visual targets.
Image targets use the one-frame latent path unless `--h3_image_mode` builds a short video. Text provides conditioning.

“Yes” means the cache and packed training layout support the combination (“training only” marks layouts not exposed in released inference); neither implies that every combination was
represented in the released checkpoint.

The released target canvas is a 768-pixel short edge with a 1344×768 area cap; reference videos are sized the same way
(`--reference_video_short_edge`, `--reference_video_max_pixels`), reference images default to a 2048-pixel short edge
(`--reference_image_short_edge`). Other 32-pixel-aligned sizes work but sit outside the released canvas distribution.

## Pre-caching

Both caches are required before training; the trainer never loads a VAE or the conditioner to rebuild a missing one. The two
commands, the `--vae`/`--audio_vae` rules and `--skip_existing` are in [Cache FL2VA latents](#cache-fl2va-latents) and
[Cache FL2VA text embeddings](#cache-fl2va-text-embeddings). This section covers the remaining cache options.

Use the same [task](#workflow-chooser) at both stages.

For FL2VA conditioned-image training, pass the same `--h3_image_mode first` or `--h3_image_mode first_last` to both cache
commands and use `--task fl2va` for both. `h3_image_frame_count` in the dataset, or the CLI override
`--h3_image_frame_count`, selects a `17k+5` target grid and defaults to 5. A still target repeats across that grid;
`multiple_target = true` instead resamples an ordered target-image sequence. The latent and text caches carry the same
source fingerprint, so changed/reordered targets or controls are rebuilt with full `--skip_existing` checks and mismatched cache pairs
are rejected during training. `--h3_text_visual_max_pixels` caps images and video-reference frames sent to Qwen3-VL. Lower it when visual encoding dominates memory.
`--h3_max_caption_tokens N` saves encoding work on long prompts by truncating only the caption while retaining every structural image/video token. Its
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
> Regenerate both caches with the same tuner version used for training. An `i2va`/`fl2va`/`l2va` run rejects a cache without keyframe rows
> rather than silently training as `t2va`.

Keep BF16 (`--text_encoder_quantization none`) when it fits. Online `int8`, `nf4` and `nvfp4` convert memory-mapped BF16 weights during loading.
`nvfp4_awq` reads the pre-quantized checkpoint directly without a BF16 source file. Native NVFP4 uses block-16 weights and BF16 activations by default.
If weights still exceed VRAM, `--h3_text_encoder_blocks_to_stream N` moves `N` of the 50 language layers from host RAM
through a two-layer GPU ring during encoding; requires CUDA, works with BF16, `nvfp4` and `nvfp4_awq`, not with the
bitsandbytes `int8` or `nf4` loaders. The workflow sections show the combination in use.

On a Blackwell GPU with PyTorch 2.10 or newer, `--h3_nvfp4_scaled_mm` additionally quantizes Qwen activations to FP4 and
uses the hardware W4A4 matrix kernel. It applies only to a native `nvfp4_awq` conditioner and fails early on unsupported
hardware. Leave it off when conditioning fidelity matters most: the default path
keeps BF16 activations and uses NVFP4 only for stored weights.

### Cache controls

| Scope | Options |
| --- | --- |
| Latents and text | `--batch_size` caps the configured batch size. `--num_workers` can increase preprocessing throughput when the GPU waits for data. `--keep_cache` retains cache files outside the current dataset. |
| Latents | `--debug_mode` previews dataset items. `--console_width`, `--console_back` and `--console_num_images` control console previews. `--disable_cudnn_backend` helps isolate VAE backend errors. |
| [CREPA](#crepa) features | `--dino_batch_size` sets frames per feature extraction batch (default 8). `--num_workers` sets dataset workers. |
| Qwen | `--nvfp4_scaled_mm` is an alias for `--h3_nvfp4_scaled_mm` in text caching, sampling and inference. |

## Training

LoRA reference sections first, followed by specialized LoRA/context/slider/reward trainers. For full-parameter BF16 training, see [Full-parameter BF16 training](#full-parameter-bf16-training); for guidance-distilled checkpoints, see [Training a guidance-distilled model](#training-a-guidance-distilled-model).

### Optimizers

Choose `Automagic3` for automatic rate adjustment. Test `CAdamW` when noisy gradients conflict with momentum, or `AdamWCWD` to isolate selective decay. Compare them on the same data.

AI Toolkit’s Automagic v3 is bundled as `Automagic3`.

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

`--optimizer_type CMuon` uses one momentum buffer per 2D LoRA weight and orthogonalizes the update in FP32 on
CPU and CUDA to limit rounding in the Newton–Schulz iterations. Scalars, vectors, singleton matrices and higher-rank
tensors use AdamW. Set `--optimizer_args orth_interval=4 rowwise_rms=True cautious=False` to orthogonalize on steps
1, 5, 9, … (default every step), normalize each row (default off) and disable the gradient agreement mask (default on).
Intermediate steps use RMS-normalized momentum. CMuon is non-fused. Resume with the same optimizer.

### LoRA targets

Without target-selection options, adapters target attention and feed-forward projections; norms and timestep/modality
calibration stay frozen. Named targeting selects modules without regular expressions:

| Target | Modules selected |
| --- | --- |
| `attention` | QKV and output projections in transformer attention |
| `mlp` | `fc1` and `fc2` in transformer MLPs |
| `audio` | `audio_patch_proj` and `final_layer.audio_out` |
| `video` | `video_patch_proj` and `final_layer.video_out` |
| `token_refiner` | the two text token-refiner blocks for adapting how prompts are interpreted |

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
ordinary LoRA and needs no NoRA code to merge or infer), `nora=init` normalizes once at initialization, and `init=bimi` gives
`lora_down` a block-identity start; set `--network_alpha` equal to `--network_dim`. The default is `nora=off`. When continuing from exported weights, pass `nora=forward` again to continue normalizing on each forward.

Use NoRA to test column normalization while retaining standard LoRA export. Keep ordinary LoRA as the compatibility baseline.

#### LoRA+ and EVA

Try LoRA+ when the up projection adapts too slowly. Try EVA for a data-driven start when the calibration set represents the training distribution.
For stock H3 LoRA, `--network_args loraplus_lr_ratio=2` gives the B/up weights twice the A/down learning rate.
In the H3 Training dashboard's Advanced mode, the LoRA+ ratio control updates **Extra network args**.
Omit the ratio for one optimizer group or use `1` for separate groups at the same rate. Ratios must be finite and
non-negative. Use `0` only with existing nonzero B weights to train A alone. A zero-initialized, frozen B blocks
gradients to A. Keep the same ratio and network construction arguments when resuming.

Experimental fixed-rank [EVA](https://arxiv.org/abs/2410.07170) initializes LoRA A from centered activation SVD and
leaves B zero. Use matching H3 checkpoint, targets, caches and an ordinary single-forward config (batch size 1, no
adapter weights, resume, sampling or validation). For Ref2VA include representative refs, some zero-reference items and varied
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

### SDS-LoRA

To compare phased updates against ordinary LoRA, enable [SDS-LoRA](https://arxiv.org/abs/2606.16454v2) through `--network_args`:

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

Standard LoRA export after warmup is exact up to save-dtype rounding and doubles the rank (16 → 32). Budget for the larger adapter at inference.

Resume with `--save_state` and `--resume`, retaining rank, alpha, and SDS arguments. Extending `--max_train_epochs` / `--max_train_steps` on resume is supported (with a warning; the basis-refresh schedule is re-stretched to the new total steps), while shrinking total steps below the checkpoint value is rejected. Exported `--network_weights` cannot resume SDS training.

Linear adapters only. Incompatible with NoRA, `init=bimi`, split adapters, dropout options, `--dim_from_weights`, `--scale_weight_norms`, `--fused_backward_pass`, H3 adapter EMA, `--h3_lora_fused_bf16`, `--h3_lora_owned_2d`, `--h3_lora_triton_up_add` and `--h3_convrot_int8_lora_fused`.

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
Use `--lora_weight` for H3 inference. To start from an adapter, use `--network_weights FILE --dim_from_weights`
and omit `factor` and `fraction`. To resume optimizer state, use `--resume` with the original settings.

**LoHa** uses the same block ranges and reload options as LoKr. For example, use

```bash
--network_module networks.loha --network_dim 8 --network_alpha 8 \
    --h3_lora_targets "attention:20-49;mlp:20-49"
```

Alternatively, use `networks.lora_minimax_h3` with `--network_args algo=loha`.
Choose LoKr for a factorized parameter budget. Keep LoHa ranks moderate. LoHa scales by alpha divided by rank. Doubling rank doubles stored factor parameters and quadruples pairwise rank interactions.
For LoHa, omit `factor`, `fraction`, NoRA, LoRA+, SDS, dropout, custom initialization, weight-norm scaling and LoRA-specific fusion flags.

### Regional compilation

Regional `torch.compile` covers all 50 main blocks and both text-refiner blocks; use `--compile` and optionally
`--compile_auto_cache_size_limit`, `--compile_fallback_to_eager`, or `--inductor_config KEY=VALUE ...`. GPU compilation requires
a working Triton installation; on Windows, install a `triton-windows` build compatible with the installed PyTorch and Python
versions.

### Key options

#### Attention and sparse routing

Start with SDPA. Auto-dispatch uses a heuristic without timing, while autotuning pays off mainly for repeated shapes. Try INT8 `aux` first if frozen forwards dominate.
For long sequences, compare a fixed KV fraction with learned Miowtion selection on supported T2VA shapes. Use a calibrated sparse router for long Ref2VA visual references. See [Sparse attention](#sparse-attention).

| Option | Default | Purpose |
| --- | --- | --- |
| `--sdpa`, `--flash_attn`, `--flash3`, `--flash4` | required | Select one attention backend. SDPA needs no additional package; FlashAttention requires its corresponding installation and compatible GPU. Unsupported padded batches fall back to SDPA. |
| `--h3_attn_auto_dispatch` | off | Prefer cuDNN SDPA for large maskless workloads. Requires `--sdpa`. Changes rounding; benchmark first. |
| `--h3_attn_autotune` | off | Time available unmasked attention backends once per exact shape and use the fastest. Requires `--sdpa`; incompatible with `--h3_attn_auto_dispatch`. Masked, block-sparse, and INT8 calls are unchanged. Kernel choice can change rounding. |
| `--h3_int8_attention {off,aux,train}` | `off` | Native INT8-QK forward with BF16/FP16 P×V and a training backward. `aux` affects only the auxiliary forwards — guidance, base-preservation, teacher-matching, and the rollout prefix plus fused teacher/floor/anchor branches — while the trainable forward stays dense; `train` also affects the trainable forward. Requires CUDA, Triton, and head width 128; masked or padded batches use the selected regular backend. Incompatible with `--compile`. |
| `--h3_attention_kernel {default,sm120_fp8,sm120_fp8_hadamard}` | `default` | Self-contained Blackwell (`sm_120+`) Triton TMA FP8 E4M3 attention with FP16-accumulated MMA (`default` uses the standard backend). `sm120_fp8_hadamard` applies a fused orthogonal Walsh–Hadamard rotation to absorb channel outliers and is recommended over plain `sm120_fp8` for training stability. **Avoid plain `sm120_fp8`**. This experimental mode degrades convergence without the rotation. Both FP8 modes automatically try native SM120a PTX backward on Linux SM120/121 with `nvcc` and fall back to Triton when unavailable. Native SM120a PTX backward scales `dS` per row, while the Triton fallback (`H3_FP8_ATTN_NATIVE_BWD=0` to force it) uses one scale per tile. Both modes support `--compile` and `--h3_pack_clips` (without `--compile_fullgraph` when combined with `--h3_pack_clips`) with or without `--h3_attention_cache_blocks`. Requires `--sdpa`, CUDA SM120+, Triton TMA, and head width 128. Masked batches fall back to the regular backend; incompatible with `--h3_int8_attention`, `--h3_attn_autotune`, `--h3_attn_auto_dispatch`, `--h3_checkpoint_keep`, and sparse attention. |
| `--h3_block_sparse_kv_fraction F` | `0.0` | Block-sparse attention over the packed sequence. Rows are grouped into 128-row blocks, and each query block attends to the top-scoring key blocks by the dot product of their means plus its own block. `0` disables it, `1.0` keeps every block and reproduces dense attention. Requires CUDA (`flex_attention`); the first steps pay a one-time compilation. Masked or padded batches fall back to the dense SDPA path. Selection is an approximation, so results differ from dense attention; validate before a long run. Incompatible with `--h3_int8_attention` and `--compile`. |
| `--h3_block_sparse_threshold F` | `0.0` | Alternative selection rule: keep the highest scoring key blocks until they hold this share of the score mass, instead of a fixed count. Takes precedence over `--h3_block_sparse_kv_fraction`; `1.0` keeps every block. |
| `--h3_miowtion_predictor PATH` | off | Use a frozen Miowtion predictor for learned sparse training attention. Requires positive `--h3_block_sparse_kv_fraction`; incompatible with threshold/manual tile selection. |
| `--h3_miowtion_backend` | `flex` | `flex` uses FlexAttention. `auto` tries optional `miowtion.kernels.fa4` on CUDA FP16/BF16 and falls back to FlexAttention. `fa4` fails if unsupported. `auto` and `fa4` require a predictor and are unavailable in FFT. |
| `--h3_block_sparse_start_block N` | `0` | Index of the first main block to run block-sparse; earlier blocks stay dense, keeping their full-sequence mixing exact. |
| `--h3_block_sparse_block_shape T,H,W` | off | Reorder target-video rows into 3D lattice tiles before block-sparse selection, then restore their original order. `T*H*W` must equal the 128-row block size; text, audio, and reference context remains dense. Has no effect without `--h3_block_sparse_kv_fraction` or `--h3_block_sparse_threshold`. |
| `--h3_sparse_router PATH` | off | Use a frozen learned router to sparsify visual-reference self-attention during Ref2VA concept LoRA training. The router is not saved in the LoRA. Requires CUDA, Triton, batch size 1, and an unpadded `ref2va` or `ref2va_omni` batch. |
| `--h3_sparse_exact_blocks N` | `64` | Number of learned 128-row reference blocks kept for each reference query block and head, before temporal neighbors are added. |
| `--h3_sparse_temporal_radius N` | `2` | Always retain reference blocks whose exact per-reference frame spans lie within this temporal radius. |
| `--h3_sparse_data_path {packed,mapped_int64}` | `packed` | Sparse data layout: `packed` favors speed; `mapped_int64` avoids packed Q/K/V copies. |

#### Compilation, kernels, and adapters

Set `MUSUBI_TUNER_H3_PERF_WARN=1` to log unexpected fused-kernel fallbacks once per operation and reason.

| Option | Default | Purpose |
| --- | --- | --- |
| `--compile` | off | Regionally compile all H3 blocks with the selected backend/mode. Compatible with full or partial gradient checkpointing and with block swap; swapped Linear calls stay eager. |
| `--h3_compile_attention {inline,auto,opaque}` | `inline` | With `--compile`, how the attention kernel call is presented to Dynamo. `inline` (the default) traces the kernel call and leaves graph partitioning as without this flag. Details below. |
| `--h3_fused_qk_norm_rope` / `--no_h3_fused_qk_norm_rope` | auto | Use the custom-op Triton QKV unpack + Q/K RMSNorm + split RoPE kernel (eager and `--compile`, including trainable Q/K norms); unsupported dtypes/shapes fall back automatically, and the negative flag opts out. Retains a separate contiguous V tensor in uncheckpointed blocks and changes BF16 rounding. |
| `--h3_fused_indexed_adaln` / `--no_h3_fused_indexed_adaln` | auto | Fuse main-block RMSNorm with token-indexed AdaLN shift/scale for an eligible frozen LoRA base when Triton is available; the negative flag opts out. Unsupported cases use the regular path. It changes BF16 rounding. |
| `--h3_fused_swiglu` / `--no_h3_fused_swiglu` | auto | Fuse the SwiGLU activation in main and token-refiner feed-forward layers when Triton is available; the negative flag opts out. Unsupported layouts and compiled blocks use the regular path. It changes BF16 rounding. |
| `--h3_fused_trainable_adaln` | off | Experimental eager CUDA Triton fusion for dense and LoRA training. Combines indexed RMSNorm and modulation (and the attention residual before the second norm) for contiguous BF16/FP16 tensors or FP32 residual streams under BF16 autocast; bypassed under `--compile`. Details below. |
| `--h3_fused_elementwise` | off | Apply each main block's AdaLN modulation (`shift + normalized * (1 + scale)`), its two gated residual adds (`hidden + gate * branch`) and the LoRA delta add as single `addcmul` / `add(alpha=)` kernels. Eager mode only (compiled blocks fuse on their own). Details below. |
| `--h3_bf16_residual` | off | Opt-in BF16 residual stream under `--mixed_precision bf16`: disables autocast FP32 promotion on `token_refiner.final_norm` and main-block `norm1`/`norm2` when both hidden states and norm weights are BF16, while keeping RoPE `cos`/`sin` and `final_layer.norm` in FP32. Reduces checkpointed residual VRAM and elementwise traffic with minor BF16 residual rounding; non-BF16 weights or inputs use the standard path. |
| `--h3_lora_fused_bf16` | off | Fold the LoRA delta add into eligible bias-free BF16 Linear GEMM epilogues. Dropout, split, biased, quantized, non-BF16, NoRA-forward, and compiled calls use the regular path. BF16 reassociation can change rounding; measure quality and speed before a long run. |
| `--h3_lora_owned_2d` | off | Accumulate unit-scale standard LoRA into its 2-D up-projection output on eligible contiguous 3-D calls, including adapters restored with `--network_weights --dim_from_weights`. Supports BF16 autocast with FP32 adapter weights. Different output dtypes, dropout, split adapters, NoRA, compiled calls and Linear hooks use the regular path; incompatible with SDS-LoRA. |
| `--h3_lora_triton_up_add` | off | Fuse BF16 LoRA up-projection and residual add (`org + (lx @ B^T) * scale`) in a single Triton custom op, with fused `dLx`/`dB` backward for `rank <= 32` and down-projection reuse across gradient-checkpoint replay. Compatible with `--compile`, `--h3_frozen_nvfp4`, biased bases, NoRA-forward, and FP32 adapter weights under BF16 autocast (`rank <= 256`); split adapters, unsupported dtypes, and Linear hooks fall back to the regular path. Incompatible with SDS-LoRA, LoKr/LoHa, and full fine-tuning. |
| `--h3_lora_token_refiner` | off | Also place LoRA adapters on the two text token-refiner blocks, adding eight adapter modules. |
| `--h3_token_refiner_lr_scale SCALE` | `1.0` | Multiply the learning rate of trainable `token_refiner` adapter parameter groups by `SCALE` (must be finite and `> 0`; non-unit values require `--h3_lora_token_refiner` or `token_refiner` in `--h3_lora_targets`). Preserves per-group ratios such as LoRA+ and weight decay. |
| `--h3_lora_lr_multipliers SPEC` | off | Comma- or semicolon-separated `REGEX=MULT` rules applied to trainable LoRA module names (`lora_unet_blocks_<idx>_...`, `lora_unet_token_refiner_blocks_<idx>_...`). Every rule must match at least one trainable module, no module may match more than one rule, unmatched modules keep `1.0x`, and per-group attributes (LoRA+, weight decay, cosine/warmup scheduler ratios) are preserved. Mutually exclusive with `--h3_token_refiner_lr_scale != 1.0`. |
| `--h3_varlen_padding` | off | Pack key-validity-padded batches into one FlashAttention variable-length call; falls back for unsupported devices or dtypes, unavailable FlashAttention, and pairwise masks. |
| `--fused_backward_pass` | off | Step parameters during backward to reduce live gradient storage. LoRA retains accumulated gradients until the final backward of each update. Requires Adafactor, `--max_grad_norm 0`, a single process and no FP16 GradScaler. |
| `--adafactor_triton` | off | Use the Triton BF16 Adafactor fast path with `--fused_backward_pass` and manual learning rate. |

**`--h3_fused_trainable_adaln`.** Takes precedence over `--h3_fused_indexed_adaln` and `--h3_fused_elementwise`, and uses single-rounding FMA only when `--h3_fused_elementwise` is also enabled. Backward allocates temporary FP32 partial-sum buffers for repeated modulation indices.

**`--h3_fused_elementwise`.** The product stays in the fp32 accumulator and is rounded once, so results can differ from the default operation order by BF16 rounding; validate before a long run. Precedence with `--h3_fused_indexed_adaln`: when that Triton kernel accepts the layout it handles the norm+modulation itself and the `addcmul` AdaLN path is bypassed for that call; the gated residual and LoRA fusions of this option remain active.

**`--h3_compile_attention`.** Try `opaque` if Dynamo fragments graphs inside attention. It runs the kernel eagerly via `torch.compiler.disable` and requires graph breaks.
`auto` uses `opaque` for non-SDPA backends (including `--flash4`) and `inline` for SDPA or `--compile_fullgraph`.
Keep automatic fusions unless isolating rounding or runtime issues. Benchmark LoRA kernels at the intended rank and sequence length. Lower individual learning rates if a group overfits first.

#### Activation checkpointing and offload

| Option | Default | Purpose |
| --- | --- | --- |
| `--h3_swiglu_chunk_rows N` | `0` | Split main-block feed-forward layers into chunks of N sequence rows to reduce peak VRAM. Start with `2048`. Set `MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE=1` to trade extra backward computation for lower activation memory. Incompatible with `--compile`. |
| `--h3_gradient_checkpointing_cpu_offload_pin_memory` | off | Pin CPU-offloaded checkpoint activations to speed up transfers. Requires `--gradient_checkpointing --gradient_checkpointing_cpu_offload` and substantial free system RAM. |
| `--h3_reusable_activation_offload` | off | When long sequences cause repeated allocations, reuse pinned CPU checkpoint buffers and prefetch them for backward. Requires `--gradient_checkpointing --gradient_checkpointing_cpu_offload` and sufficient system RAM. Incompatible with `--h3_checkpoint_keep`, audio preservation and attention caching. |
| `--h3_activation_offload_growth_mib` | `0` | Requires reusable CPU activation offload for nonzero values. Choose `4` or `8` MiB to bound buffer growth. For physical savings above 16 MiB on PyTorch 2.13, add `pinned_max_cached_size_mb:16` to `PYTORCH_CUDA_ALLOC_CONF` before startup (affects pinned-memory caching process-wide). |
| `--gradient_checkpointing_cpu_offload_dtype` | `none` | Wire dtype of the offloaded activations. `fp8_e4m3` quantizes each large bf16/fp16 activation on the GPU (per-tensor scale) before the D2H copy, halving PCIe traffic and pinned host memory. Recomputation then consumes a lossy activation, so gradients differ from an exact run deterministically but not bit-identically. Payloads under 1 MiB, integer/boolean saves, and fp32 activations pass through unquantized. Requires `--gradient_checkpointing --gradient_checkpointing_cpu_offload --h3_reusable_activation_offload`; keep `none` for exactness-sensitive runs. |
| `--h3_gradient_checkpointing_blocks N` | all 50 | Checkpoint the last N main blocks under `--gradient_checkpointing`. Lower N to save replay time if eager activations fit. Block swap accepts explicit `50` and rejects smaller values. Compatible with `--compile`. Fused indexed AdaLN and SwiGLU can substantially reduce retained activation memory. Measure on your sequence length. |
| `--h3_gradient_checkpointing_swapped` | off | Checkpoint only streamed blocks and leave resident blocks eager. Requires gradient checkpointing and block swap; incompatible with `--h3_gradient_checkpointing_blocks`. Uses more VRAM to reduce recomputation. |
| `--h3_checkpoint_keep {none,attention,qkv,adaln,mlp}` | `none` | Retain more outputs at each level to avoid replay. Start with `attention` if SDPA dominates. Requires gradient checkpointing and visible fused attention. Excludes CPU activation offload, compilation, train INT8, block sparsity and layer swap. Higher levels exclude fused ConvRot LoRA. |
| `--h3_attention_cache_blocks N` | `0` (off) | Spend VRAM on output and log-sum-exp values for the first N checkpointed main blocks (0..50). Requires dense `--sdpa` (native Flash SDPA) and `--gradient_checkpointing`. CUDA clip packing supports both standard attention and either SM120 FP8 kernel, including `--h3_attention_kernel sm120_fp8_hadamard`. Custom-masked and non-CUDA variable-length calls bypass the cache. Excludes CPU activation offload, selective retention, fullgraph, train INT8, autotuning and sparse attention. |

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
| `--h3_loss_balance` | `token` (CLI and Dense FFT dashboard), `modality` (Adapter dashboard) | `token` weights individual elements. `modality` averages each modality separately before applying its weight. Choose it when video token counts overwhelm audio. |
| `--h3_null_anchor_reuse_empty` | off | Reuse the guidance step's frozen empty-prompt prediction for the null anchor, saving one transformer pass. Requires guidance distillation, `--h3_guidance_null_source frozen`, and positive null-anchor weight; inert otherwise. |
| `--h3_null_anchor_shared_draws` | off | Replay the student's RNG for the frozen null-anchor reference so both use the same conditioning-noise draw. Requires positive null-anchor weight; unused with `--h3_null_anchor_reuse_empty`. |

Sampling controls which noise levels appear. Loss weights control their influence. Use focus for a weak video range and buckets for uneven coverage. Keep the automatic image schedule unless reproducing a specific recipe.

#### Checkpointing and sample decoding

| Option | Default | Purpose |
| --- | --- | --- |
| `--h3_async_sample_vae_device` | off | Decode previews in a managed process on another visible GPU or on CPU. |
| `--h3_sample_vae_queue_dir` | off | Write latent jobs to a directory for a separate decoder. |
| `--h3_sample_keep_dit_resident` | off | Keep the DiT on GPU during training-sample decoding to avoid moving its weights to CPU and back. Needs enough VRAM for the decoder beside the model; decode OOM retries with the normal evacuation path. |
| `--async_checkpoint_save` | off | When I/O stalls training and host memory permits, snapshot periodic checkpoints on CPU, then hash and write them on a background thread. Writes are serialized. The final checkpoint and `--save_state` remain synchronous. |

#### Sparse attention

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
Padded/masked sequences, compilation, INT8 attention, Miowtion, `--h3_block_sparse_kv_fraction`,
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
when restarting the step count. Compensation costs one extra dense frozen forward.
To measure error before training, `--h3_sparse_teacher_eval_only` requires `--h3_sparse_teacher_only`, positive `--h3_sparse_teacher_loss_weight` and `--h3_sparse_router`.
Disable guidance distillation, preservation losses, CFG consistency, DOP, two-teacher, null anchoring, rollout, teacher matching, repair, SOAR and CREPA.

<a id="shared-trainer-options"></a>

For inherited trainer options, run `python minimax_h3_train_network.py --help`.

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
The sparse auxiliary objectives (rollout selection and stop sigma, sparse preservation, Differential Output Preservation, guidance probability) draw
from private streams that are not saved; on resume they are reseeded from the restored global stream, so a resumed run
selects a different subset of steps than an uninterrupted one.
`--network_weights output/h3_style-step00001000.safetensors` only initializes LoRA weights for a new run; its optimizer,
scheduler, and step start at zero. ComfyUI and Diffusers key formats are converted, and a file with modules the run does
not target (for example the token refiner unless enabled via `--h3_lora_token_refiner` or `--h3_lora_targets`) is rejected. `--dim_from_weights` takes the
ranks from that file. Use `--save_state_on_train_end` if only the final state is needed. An incomplete state is
rejected instead of silently restarting at step zero. Add `--autoresume` to select the highest-step complete state matching
`--output_name` in `--output_dir`; an explicit `--resume` path takes priority.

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
| Default BF16 | BF16 | BF16 | — | When the BF16 base fits in VRAM or for exact reference numerics |
| `--fp8_base` | FP8 (`block` (default), `channel`, or `tensor` scale via `--h3_fp8_quantization_mode`) | Dequantized to BF16 by default | Incompatible with `--int8_convrot_base`, `--h3_convrot_int8`, `--h3_frozen_nvfp4` | When you need ~half weight footprint while keeping BF16 compute |
| `--fp8_base --h3_fp8_quantization_mode tensor --h3_fp8_scaled_mm` | Per-tensor scaled FP8 | FP8 tensor cores (`torch._scaled_mm`) with dynamic FP8 input quantization | Requires `--fp8_base` and `--h3_fp8_quantization_mode tensor`; rejected with `block`/`channel` | When your GPU supports FP8 tensor cores and you want FP8 GEMMs instead of BF16 dequantization |
| `--h3_convrot_int8` or `--int8_convrot_base` | ConvRot INT8 (online from BF16 or pre-quantized file) | INT8 (`int8` fwd default) or BF16 (`--h3_convrot_int8_fwd bf16`) | Incompatible with `--fp8_base`, `--h3_frozen_nvfp4`, `--block_swap_granularity layer`; `--h3_adaln_rank 16` applies only to online `--h3_convrot_int8` | When you want INT8 weight residency (~half BF16) with rotated quantization; pre-quantized files skip load-time conversion and shrink AdaLN |
| `--h3_frozen_nvfp4` | Block-16 NVFP4 (AdaLN stays BF16) | Decoded to BF16 by default (`--h3_frozen_nvfp4_compute bf16`), or native Blackwell MXFP8 / W4A4 scaled GEMMs (`mxfp8`, `w4a4_mxfp8`, `w4a4`) | Supports resident mode (`--blocks_to_swap 0`; pair with `--h3_adaln_rank 16` to keep AdaLN compact) or whole-block swapping (when `--blocks_to_swap > 0`, requires `--block_swap_h2d_only` and `--block_swap_granularity block`); incompatible with FP8, ConvRot INT8, and layer streaming | Keep all or streamed QKV, output and MLP base weights compact in 4 bits. Validate quality at 4 bits |

| Option | Purpose |
| --- | --- |
| `--h3_convrot_int8_fwd bf16` | Default `int8`. `bf16` evaluates the matmul in BF16 without changing stored weights; benchmark both on the target GPU. |
| `--h3_convrot_int8_bwd int8` | Default `bf16`. INT8 input-gradient path; incompatible with `--h3_convrot_int8_fwd bf16`, which leaves no rotated activations. With `--h3_convrot_int8` it requires Triton; on a pre-quantized `--int8_convrot_base` it falls back to `torch._int_mm` and then to a dense matmul. |
| `--h3_convrot_int8_fused_bf16_dequant` | Opt-in fused INT8-to-BF16 dequantization for input gradients. Requires online `--h3_convrot_int8`, INT8 forward and BF16 backward. Uses the regular dequantization for unsupported tensors or without CUDA/Triton. |
| `--h3_convrot_int8_lora_fused` | Fuse LoRA application into supported ConvRot INT8 linear calls. Requires an INT8 ConvRot base (online or pre-quantized), `--h3_convrot_int8_fwd int8`, `--h3_convrot_int8_bwd int8`, and Triton. |
| `--h3_adaln_rank 16` | Replace full AdaLN projections with rank-16 factors. Use to reduce weight residency with BF16, FP8, online ConvRot or frozen NVFP4 (recommended for resident `--blocks_to_swap 0`). Incompatible with a pre-quantized `--int8_convrot_base`. |
| `--h3_frozen_nvfp4_file PATH` | Load offline-calibrated NVFP4 projections (~10.8 GB) for `--h3_frozen_nvfp4` instead of load-time packing. All 200 projections must match the dense base; incompatible with `--base_weights`. |
| `--h3_frozen_nvfp4_compute MODE` | Compute precision for `--h3_frozen_nvfp4` base projections: `bf16` (default), `mxfp8` (on-the-fly Triton NVFP4→MXFP8 forward + input grad, closest to BF16), `w4a4_mxfp8` (native W4A4 forward + MXFP8 input grad), or `w4a4` (native W4A4 forward + rotated RHT-128 W4A4 input grad with isolated per-stream RNG). Non-`bf16` modes require Blackwell SM100+/SM120+ CUDA with native `scaled_mm`, 128-aligned projection dimensions, and zero additional base VRAM. LoRA adapter weights and gradients remain in BF16. |

To build a calibrated NVFP4 file (experimental; stores temporary activation shards in `--calibration_dir`), run with the same dense DiT, dataset, mode, batch size 1, and H2D streaming (`--lambda_dx 0` for forward-only, `--no_four_over_six` for max/6 only):

```bash
python -m musubi_tuner.minimax_h3_calibrate_nvfp4 \
  --dit /models/H3/diffusion_models/minimax_h3_fl2va_bf16.safetensors --dataset_config dataset.toml \
  --h3_training_mode fl2va --seed 42 --network_module networks.lora_minimax_h3 --network_dim 16 --network_alpha 16 \
  --optimizer_type AdamW --learning_rate 1e-4 --sdpa --mixed_precision bf16 --gradient_checkpointing \
  --blocks_to_swap 46 --block_swap_h2d_only --calibration_dir calibration/rows \
  --calibration_output calibration/base.safetensors --calibration_batches 2 --bins 8 --lambda_dx 0.3
```

#### Block swap and activation checkpointing chooser

| Mechanism | Scope | Requirements & constraints | Trade-off |
| --- | --- | --- | --- |
| LoRA H2D-only swap (`--blocks_to_swap N --block_swap_h2d_only --block_swap_ring_size 2`) | Frozen base weights (LoRA, learned context, slider, VA-Judger) | Requires `--gradient_checkpointing`; `N` up to 48 for `block` granularity; add `--use_pinned_memory_for_block_swap` when pinned host RAM fits | Streams base weights H2D only without D2H writeback |
| Layer granularity (`--block_swap_granularity layer`) | Frozen base `Linear` layers | LoRA only; allows all 50 blocks; incompatible with `--h3_convrot_int8`, `--int8_convrot_base`, `--h3_frozen_nvfp4`, `--h3_checkpoint_keep` | Fits tighter VRAM budgets at the cost of finer-grained transfers |
| [Dense FFT](#full-parameter-bf16-options) | Trainable weights | Backward-capable block swap or trainable ring | Updated weights transfer back to the host (D2H). |

For activation memory, see [checkpointing and offload](#activation-checkpointing-and-offload). For frozen weights use H2D-only swap when possible. Backward-capable swap also transfers weights back to the host.
Pinned block-level H2D-only swap automatically splits transfers to reduce host allocation padding compared with setting `--block_swap_pin_pool_blocks` to keep one transfer per block.
Allow extra RAM for the trainer and OS. Omit `--use_pinned_memory_for_block_swap` if host RAM is tight.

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

Use `--base_weights` to merge fixed LoRAs at load time. For separate modules, use `--h3_base_weights_runtime_attach`
with matching `--base_weights_multiplier` values. Keep adapter files, order and multipliers unchanged on resume.
With `--h3_frozen_nvfp4`, this load-time merge happens before packing. Merging directly into already packed NVFP4
weights is unsupported; use a load-time merge or attach the adapter as a separate runtime module.

`--h3_overlay_weights` applies a LoRA as a separate frozen module instead of merging it: base weights are not modified, so
it also works on an INT8 ConvRot base. The overlay is excluded from the optimizer and from saved checkpoints, and is active
on all forwards by default, including previews and the base-preservation reference. Add `--h3_overlay_training_only`
to disable it during previews while retaining the learned LoRA. Training and data-loss validation keep it active;
`--h3_validate_without_overlay` (requires `--h3_overlay_training_only`) also disables it for the whole validation pass.
`--h3_overlay_weights_multiplier` (default `1.0`, negative allowed) scales its delta. Incompatible with full fine-tuning.

Add `--gradient_checkpointing_cpu_offload` when sequence length would otherwise exceed VRAM. Set both
`PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_ALLOC_CONF` to `expandable_segments:True,pinned_max_cached_size_mb:16` (some PyTorch
builds read only one spelling, and capping cached pinned memory prevents host RAM exhaustion under trainable rings or linear
caches). With `--compile`, set `TORCHINDUCTOR_FX_GRAPH_CACHE=1` and a persistent `TORCHINDUCTOR_CACHE_DIR` to reuse compiled
graphs across runs. On hosts whose CPU also stages block-swap transfers, `KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE` keeps idle
worker threads from spinning against the loader threads.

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

DataLoader tuning affects cache delivery, not transformer compute. Increase `--max_data_loader_n_workers` only when storage or
CPU loading leaves the GPU idle; `--persistent_data_loader_workers` avoids restarting those workers each epoch, and
`--dataloader_prefetch_factor N` controls queued batches per worker. `--dataloader_pin_memory` enables pinned batch buffers and
non-blocking device copies, but consumes locked host RAM.

**`--h3_batched_microbatch`.** To improve GPU utilization with `batch_size > 1`, run the plain data objective for a multi-item batch through one shared forward: each
item's text block is padded to the batch maximum (pad rows are attention-masked and excluded from every loss), the packed
rows are stacked on the batch axis, and the per-item losses average into one backward. The per-dataset `batch_size` is the
micro-batch size. Best suited to image datasets with uniform or batched shapes. Long video batches are
grouped by exact text token count: each group runs without padding and keeps the fast attention kernels, while
items whose lengths all differ run one forward each. Steps that are not the plain objective (auxiliary branches, caption dropout, per-frame sigma jitter) and batches with
incompatible packed layouts automatically use the ordinary per-item loop.

### Training modes

Extension, keyframes, and masking add or pin conditioning rows. Keyframes, masking, and `per_row_sigma` extension also combine
with `--h3_training_mode ref2va` / `ref2va_omni` and their reference caches; other target-derived conditioning needs a `t2va`
cache. For observed-modality training,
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
| `--h3_keyframe_anchors first,11,last` / `--h3_keyframe_random_count N` | Interpolation from arbitrary target-frame guides. Supports FL2VA training on `t2va` and Ref2VA/Ref2VA-Omni caches with video targets |
| `--h3_guide_specs "0:2:4;21:0:8"` | Ref2VA target-derived video/audio guides as `pixel_start:video_latents:audio_latents`. Separate guides with `;`; negative starts count from the end. Visual starts must lie on a cached video VAE-window boundary and audio starts must be multiples of 3 pixel frames. Guide rows are pinned and excluded from loss |
| `--h3_mask_mode {off,box,border,segment,dataset}` | Inpainting, outpainting, temporal infilling from a procedural mask, or the region the dataset authored. `off` is the default. Also available under Ref2VA |
| `--h3_mask_probability P` | Train the masked recipe on a synchronized random fraction of steps; the rest train the plain objective. Requires `--h3_mask_mode` or `--h3_mask_audio`. `1` (default) applies it every step |
| `--h3_frame_sigma_jitter 0.2` | Use to expose the model to different noise levels across frames in one step. Supported by native T2VA/I2VA/FL2VA/L2VA/Ref2VA caches, including guidance-consistent loss, and skipped for images; cannot be combined with in-target observed-row options or sigma-dependent loss weighting; `0` disables it |
| `--h3_spatial_density_jitter 0.2` | Perturbs the area normalization of the spatial RoPE grids each step, drawn log-uniformly from `[1/1.2, 1.2]`, so fixed-resolution data still trains a range of token spacings. One factor covers every grid in the packed sequence; `0` disables it |
| `--h3_caption_dropout_rate 0.1` | Trains the unconditional branch; requires `--cache_guidance_empty` |

Keyframes and `--h3_guide_specs` cannot be combined with extension or masking.

**Mixing recipes.** `--h3_mask_probability` and `--h3_extension_probability` turn the choice into one categorical draw per
optimizer step. The draw is shared by every item of the batch, by the guidance and preservation branches, and across distributed
ranks. Setting both allows masking and extension in the same run, provided the two probabilities sum to at most `1`; the draw
selects at most one of them per step and the remainder trains the plain objective. No loss is rescaled by its probability.
`h3/recipe_mask_active` and `h3/recipe_extension_active` are logged only once a probability below `1` is set.

With `--h3_observed_modality random` the task changes each step. [Validation](#validation) evaluates each enabled task separately.

**Extension.** `--h3_extension_route` chooses the presentation: `condition_rows` (default) duplicates the context as clean rows,
matching the released keyframe contract but costing sequence length; `per_row_sigma` pins it in place with no extra tokens, at the
cost of intra-block noise levels the released weights have not seen. The observed span is removed from the loss. Under
`--h3_training_mode ref2va` / `ref2va_omni`, `condition_rows` is rejected: duplicating the context needs packer support the
Ref2VA layout does not have, so pass `--h3_extension_route per_row_sigma`.

**Keyframes.** `--h3_keyframe_anchors` accepts `first`, `last` and latent indices (negative counts from the end).
`last` selects the final pixel frame, distinct from the final latent window. Anchors remain in the loss.
To show Qwen3-VL the frames too, cache text with `--h3_keyframe_visuals first,11,last` (`--task t2va` only).
Here `11` indexes decoded **pixel frames**. Changing the list rebuilds text features under `--skip_existing` without
changing latent caches or DiT anchors. A mismatch with training anchors produces a warning.
Under Ref2VA/Ref2VA-Omni, target-derived guide rows follow the ordinary reference rows and share the target timeline, while
Qwen3-VL continues to see the cached ordinary references. This combines global references with timeline anchors without
re-caching. It requires a video target; audio-only targets cannot supply guide frames.

**Video/audio guides.** `--h3_guide_specs` extends the same Ref2VA layout to a short video span, an audio span, or both at one
pixel-frame origin. In `0:2:4`, `0` is the decoded target frame, `2` is the number of clean target video latents, and `4` is the
number of clean target audio latents. Use zero for an absent stream. Multiple `;`-separated guides are packed in order after
ordinary references. Timestep labels `0.999` (video) and `1.0` (audio) mark clean conditioning rows and add no noise. Only target rows are
returned to the loss. A negative origin counts backward from the decoded target end. Since training reads pre-cached target
latents rather than decoding and re-encoding a new subclip, a visual origin must be one of H3's VAE-window boundaries
(`0,1,5,9,...`); an audio span must start on its cached 40-Hz boundary, which occurs every three 24-fps pixel frames. A joint guide must satisfy both start constraints. The total span must fit the target. This option requires AV caches
when its audio length is non-zero and currently applies to `ref2va` / `ref2va_omni`, not FL2VA.

`--h3_guide_specs` extracts sparse video and/or audio spans from the cached target. `aligned_guide_indices` instead reads an
external video (audio is discarded with a warning), normalizes it to the complete target geometry, and assigns it the complete target position grid.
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
item's bucket resolution with nearest-neighbor sampling and no antialiasing (aspect ratio is not preserved, since a mask is
authored against its target), then reduced to latent cells: a cell is observed only when every pixel inside it is, which keeps
the region boundary on the generated side just as the patch reduction does. Masks are applied to the packed rows at train time,
so adding, editing, or removing one needs no re-cache.

Downstream the behavior is identical to a procedural mask, with these differences. `--h3_mask_min_fraction` /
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
| `--h3_audio_preservation_loss_weight 0.0` | Data-free `[text \| audio]` base-preservation MSE weight for image-only or silent LoRA training; `0` disables it. Runs one trainable and one frozen synthetic audio branch fused with the primary forward (or in a separate fused pass after rollout/fused-teacher steps). Incompatible with `--h3_reusable_activation_offload` and `--h3_sparse_teacher_eval_only`; combining with `--h3_fuse_frozen_teachers` or `--h3_rollout_supervision` under `--blocks_to_swap` requires `--block_swap_h2d_only`. |
| `--h3_audio_preservation_probability 1.0` | Evaluate the audio preservation branch on a synchronized random fraction of batches and scale active losses by `1 / probability`. |
| `--h3_audio_preservation_frames 56` | Valid `17k+5` frame count sizing the synthetic audio window (`56` gives 93 audio latents). |
| `--h3_guidance_null_anchor_weight 0.0` | Penalize empty-prompt drift from the frozen base while leaving the prompted prediction free. |
| `--h3_guidance_null_anchor_weight_end` | Linearly ramp the anchor weight to this value over training. Omit for constant weight. |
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
| `--h3_rollout_inactive_supervision {off,teacher_velocity,teacher_gap,teacher_match}` | Use the teacher between rollouts on prompted video steps without running a sampler. `teacher_velocity` matches the privileged teacher's video prediction. `teacher_gap` matches the student's prompt-minus-empty field to the teacher's prompt-minus-empty field and requires guidance-empty teacher caches. `teacher_match` replaces the data objective with a decomposed video teacher target plus the ordinary audio target. Default `off`. |
| `--h3_rollout_inactive_weight 1.0` | Positive weight for inactive supervision. It scales the additive video term in velocity/gap modes and the whole joint replacement, including its ordinary-audio component, in teacher-match mode. It is not divided by either branch probability. |
| `--h3_rollout_inactive_probability 1.0` | Independent probability in `(0, 1]` for applying inactive supervision after an on-policy rollout step has not been selected. |
| `--h3_teacher_ema_decay 0` | Smooth the privileged teacher between rollouts with a frozen moving average of the LoRA. Decay in `(0, 1)`, `0` disables. |
| `--h3_rollout_teacher_match_sigma_max 0.75` | Highest unshifted base sigma that uses the privileged teacher in `teacher_match`. Above it, the frozen teacher uses the student's own presentation as a preservation target. |
| `--h3_rollout_teacher_match_dc_weight 1.0` | Weight of the per-channel DC residual on privileged teacher-match steps. Preservation steps always use `1`. |
| `--h3_rollout_teacher_match_mag_weight 1.0` | Weight of the field-magnitude term on privileged teacher-match steps; direction weight remains `1`. Preservation steps always use `1`. |
| `--h3_rollout_teacher_match_preservation_weight 1.0` | Additional weight for high-sigma preservation steps, applied with density compensation for timestep-focus sampling. |
| `--h3_rollout_teacher_privilege {auto,qwen,reference,keyframe,caption}` | `auto` (default) reads the caches and resolves the channel. Every channel is a difference between the teacher's cache and the student's for the same item: a teacher whose Qwen assets or endpoint task the student also carries is not privileged. Only the resolved channel's presentation reaches the teacher, so pin one to measure a particular channel on a corpus that carries several. |
| `--h3_rollout_stop_shifted` | Use for uniform coverage of video noise levels after shifting. The default samples before shifting. Video and audio stay synchronized either way. |
| `--h3_rollout_fused_teacher` | Stream each swapped block once per supervised state for both branches. Supports `--h3_int8_attention aux` on frozen forwards. See [Rollout supervision](#rollout-supervision) for restrictions. |
| `--h3_rollout_field_floor 0.0` | Length floor on a frozen-null proxy of the guidance field at the supervised rollout states: `W * relu(1 - ‖g' - e‖ / ‖g - e‖)^2` with the frozen base's prompted `g` and empty `e` and the student's prompted `g'` at the same state. Details below. |
| `--h3_rollout_teacher_magnitude_weight 1.0` | Below `1` the rollout teacher term is split in field space against the frozen empty branch: direction (the student's field rescaled to the teacher's field length, matched to the teacher's field; no gradient on the length) plus `M *` a separate magnitude term. `0` takes the teacher's direction only and leaves the field's length to the floor, so the two terms do not oppose each other. Needs `--h3_rollout_field_floor` above `0`. See [Field length floor](#field-length-floor). |
| `--h3_rollout_field_floor_direction {self,teacher}` | Which direction the floor measures the student's field along. `self` (default) floors the plain length, whose gradient lengthens the field along the student's own current direction. `teacher` floors the projection of the student's field onto the privileged teacher's field at the same state, so lengthening in a wrong direction earns nothing and the gradient turns the field toward the teacher as it lengthens it. No extra forward. Needs the floor above `0`. |
| `--h3_rollout_field_floor_sigma_max 1.0` | Apply the floor only at supervised states whose shifted video sigma is at most this value; states above it drop out of the floor's mean. Needs the floor above `0`. |
| `--h3_rollout_field_floor_sigma_min 0.0` | Apply the floor only at supervised states whose shifted video sigma is at least this value; states below it drop out of the floor's mean. Must lie below `--h3_rollout_field_floor_sigma_max`. Needs the floor above `0`. |
| `--h3_rollout_field_cap 0.0` | Soft penalty `relu(ratio - cap)^2` for excessive field length, scaled by the floor weight. Under `--h3_rollout_field_floor_direction teacher` the ratio is the signed projection onto the teacher's direction and the cap bounds that projection, not the field's total length. Needs the floor above `0` and a value above `1`. |
| `--h3_rollout_null_anchor_weight 0.0` | The null anchor at the supervised rollout states: the student's empty-prompt prediction there (adapter on, gradient) is held to the frozen base's, weighted by this value. One gradient-carrying forward per supervised state on rollout steps only, against the frozen empty branch the floor already evaluates; the data-step anchor can then be dropped to move the anchor onto the states generation walks. Requires `--cache_guidance_empty`; rejected with `--h3_adapter_prompt_only`. |
| `--h3_rollout_prefix {student,teacher}` | Who walks the no-gradient prefix of the rollout. `student` (default) is on-policy. `teacher` walks it with the frozen privileged teacher and the student's window refines the states it reaches -- a hybrid policy that keeps the teacher off states the student built from a conditioning it does not share. Same forward count. |
| `--h3_rollout_stop_min 0.0` | Lower bound of the rollout stop draw, on the coordinate the draw is made on (unshifted base, or the shifted video sigma under `--h3_rollout_stop_shifted`). Without the shifted stop, `--h3_timestep_focus_max` at or below it gives the data term and the rollout term disjoint base-sigma bands. `0` draws the whole range. |
| `--h3_adapter_prompt_only` | Disable the adapter on every empty-prompt forward to prevent drift there. Incompatible with either null anchor and positive caption dropout. |
| `--h3_measured_variance_weighting curve.json` | Supply a JSON object with a `summary` array of records containing `modality` (`video` or `audio`), `sigma`, `raw_mean` and `g_mean`. This heuristic weights by inverse `raw_mean² − g_mean²` per shifted-sigma bucket, normalized to mean 1 and capped by `--h3_measured_variance_weight_max` (default `4.0`). It multiplies `--weighting_scheme`. |
| `--h3_guidance_scale_sigma_max 1.0` | Use plain data targets above this shifted sigma to restrict guidance to less noisy states. Default `1.0` applies guidance throughout. |
| `--h3_guidance_audio_scale` | Override the video scale for audio (minimum `1`). Use `1` to retain the plain audio target. Omit to follow the video scale, including range draws. |
| `--h3_dop_loss_weight 0.0` | Differential Output Preservation, off at the default: penalizes LoRA drift from the frozen base under a trigger-free rewrite of each caption. |
| `--h3_dop_probability 1.0` | Evaluate DOP on a synchronized random fraction of prompt-conditioned batches and inverse-probability scale its loss. |
| `--h3_dop_sigma_min 0.0` | Evaluate DOP (either form) only on steps whose shifted video sigma is at least this value; below it the DOP forwards are skipped. Not rescaled. |
| `--h3_two_teacher_weights teacher.safetensors` | Two-teacher distillation: a frozen second adapter, live only on the concept teacher's own forward. See [Two-teacher distillation](#two-teacher-distillation). |
| `--h3_two_teacher_loss_weight 0.0` | Weight of the distillation objective; `0` (default) disables it. On active steps the adapter is matched to the concept teacher under the trigger and to the untouched base under the trigger-free caption, at the same state. Two no-grad forwards and one gradient-carrying forward beyond the ordinary step. |
| `--h3_two_teacher_bare_weight 1.0` | Relative weight of the trigger-free branch against the triggered one. |
| `--h3_two_teacher_data_weight 0.0` | Multiplier on the ordinary data objective while distillation is on. `0` (default) trains on the two teachers alone. |
| `--h3_two_teacher_sigma_min 0.0` | Distill only on steps whose shifted video sigma is at least this value. |
| `--h3_two_teacher_multiplier 1.0` | Strength of the teacher LoRA on its forward. |
| `--h3_two_teacher_snapshot_step 0` | Run both phases in one command: train the concept with the ordinary objective for this many steps, then freeze the adapter in memory as the teacher and distill for the rest of the run. `0` (default) is off. Rejected together with `--h3_two_teacher_weights`. |
| `--crepa` | Temporal representation alignment for video training. |

`teacher_gap` requires both student branches and cannot combine with adapter prompt-only mode
or classic block swap plus fused per-parameter optimizer stepping.

`--h3_teacher_ema_decay` enables an EMA LoRA teacher only for privileged inactive supervision.
Active rollout teachers and high-sigma preservation still use their frozen references.
The EMA is saved in training state and excluded from the exported LoRA.
Requires the stock H3 LoRA network without SDS-LoRA; `--resume_as_new_shard` is unsupported.

**`--h3_guidance_scale_range`.** `LOWER` must exceed `1`. The draw uses its own distributed-synchronized generator, so adding it leaves every other random branch of a seeded run untouched; validation reads the midpoint so its loss stays comparable across evaluations. Composes with `--h3_guidance_distillation_probability` and with both loss forms and schedules.

**`--h3_guidance_null_anchor_weight`.** Requires `--cache_guidance_empty`; costs one gradient-carrying and one no-gradient forward per prompted step and is skipped on caption-dropout steps. Its term is logged as `loss/guidance_null_anchor` and left out of `loss/average`. Judge it on `val/drift/prompted_rel`, not on `val/field`, which is built from the difference this term holds still. `0` disables.

Treat `--h3_base_preservation_loss_weight 0.02` as an initial value rather than a universal setting. Its effect depends on
training length, quantization, adapter rank, dataset, and learning rate. Higher values such as `0.05` can preserve the base very
strongly but substantially slow concept learning. Monitor training and validation samples, and reduce or disable the objective
when preservation dominates. The value can be changed when resuming training.

#### Differential Output Preservation

DOP is useful when a LoRA should specialize a trigger while retaining the base model's response to the surrounding class. For
a caption such as `sks walking in a park`, caching with `--h3_dop_trigger sks --h3_dop_class_prompt woman` creates the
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
`A wide shot`. This is the form for a trigger that names a global look rather than a subject class:

```shell
python minimax_h3_cache_text_encoder_outputs.py ... \
  --h3_dop_trigger "xyz style" --h3_dop_caption_mode bare

accelerate launch minimax_h3_train_network.py ... \
  --h3_dop_trigger "xyz style" --h3_dop_caption_mode bare \
  --h3_dop_loss_weight 0.05 --h3_dop_probability 0.25
```

For style LoRAs trained with a training adapter (`--h3_overlay_weights` and `--h3_overlay_training_only`), `--h3_dop_caption_mode bare`
with `--h3_dop_loss_weight 0.05` and `--h3_dop_probability 0.25` is a practical starting recipe. Both the frozen and
trainable DOP passes keep the active training overlay in place so the LoRA is regularized against the same overlay-conditioned
reference that it trains against, curbing trigger-free style bleed while preserving triggered style strength. On datasets that
already exhibit minimal trigger-free bleed, reduce `--h3_dop_loss_weight` or disable DOP if maximum triggered fidelity is preferred.

DOP holds the whole trigger-free prediction at the frozen base's. `--h3_dop_sigma_min` restricts it to steps at
or above a shifted video sigma; the threshold is a plain cut on the step's sigma and does not rescale the term.

The trigger must occur as a standalone term in every cached caption. The cache records an identity for the exact trigger,
class prompt and caption mode, and training rejects stale or mismatched caches. DOP is currently supported for the T2VA/FL2VA family, not Ref2VA. It adds
one frozen and one trainable transformer pass on active steps; the trainable DOP pass is
backpropagated before the ordinary pass
so variable prompt lengths remain compatible with activation checkpointing and block swapping.

**Two-teacher distillation.** See [Two-teacher distillation](#two-teacher-distillation) under [Training a guidance-distilled model](#training-a-guidance-distilled-model) for caching, snapshot-step, and two-command details.

#### CREPA

Use CREPA to add temporal supervision when adjacent frames lose consistency.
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
| `schedule` / `warmup_steps` / `max_steps` | `constant` / `0` / `0` | Choose `constant`, `linear` or `cosine`. `max_steps` required for `linear` and `cosine`. |
| `normalize` | `true` | L2-normalize before alignment. |
| `cutoff_step` | `0` | Disable at this step; zero leaves it enabled. |
| `similarity_threshold` / `similarity_ema_decay` / `threshold_mode` | unset / `0.99` / `permanent` | Stop at the EMA threshold. `recoverable` resumes below it, `permanent` stays off. |

For a DINOv2 teacher, cache its features after the latent cache:

```shell
python minimax_h3_cache_dino_features.py \
  --dataset_config dataset.toml --dino_model dinov2_vitb14 \
  --device cuda --atomic_cache_writes --skip_existing
```

Monitor `crepa/alignment`, `crepa/similarity_self`, `crepa/weight`, `crepa/cutoff` and `crepa/alignment_ema`.
Reduce `--dino_batch_size` if feature caching runs out of memory.
DINOv2 is fetched through Torch Hub by default; use `--dino_repo` for a local checkout and `--torch_hub_dir` for a persistent
model cache. `validation_datasets` entries are cached in the same invocation, and the cached `dino_model` must match the one
training requests. Frames follow the upstream DINOv2 transform — bicubic short-edge resize to 518 with antialiasing, then a
center crop — so rectangular bucket frames keep their aspect ratio but lose edge content. Each cache records the preprocessing version it was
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
`--h3_guidance_distillation_scale` or `--h3_guidance_scale_range` is set, so the cached empty-text conditioning must be present. Timestep weights scale the squared errors
without changing the denominator. This applies to both the combined and per-modality losses. Only the combined
loss uses the video and audio balance weights.

When generated or reference modalities are randomized during training, validation evaluates every enabled task deterministically
and adds a task after `val/`, using `joint`, `v2a`, `a2v`, and, when applicable, `ref_av`, `ref_video`, or `ref_audio`. This adds validation
forwards only for the extra tasks.

### Sampling during training

Training previews use the live adapter or learned context and support FL2VA, Ref2VA/Ref2VA-Omni and custom one-frame layouts.
Ref2VA `--ref` accepts images, video and audio on the default `dual` route. Other routes accept images only.

```shell
accelerate launch minimax_h3_train_network.py ... \
  --text_encoder /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --vae /path/to/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  --sample_prompts sample_prompts.txt \
  --sample_at_first --sample_every_n_steps 50
```

To keep the DiT resident and decode previews asynchronously (choose at most one; denoising still runs on the training GPU):
- `--h3_async_sample_vae_device cuda:1` (or `cpu`) spawns a managed decoder process and drains pending jobs on exit.
- `--h3_sample_vae_queue_dir /shared/jobs` writes latent payloads + JSON manifests for an external decoder (text-only FL2VA can omit trainer VAE paths):

```shell
python -m musubi_tuner.minimax_h3.sample_vae_worker \
  --watch /shared/jobs --device cuda:0 --output_dir previews \
  --vae /models/H3/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio_vae /models/H3/vae/minimax_h3_audio_vae_fp32.safetensors
```

Pass `--once` for a single pass or `--poll_interval S` (default `1`); image-only workers may omit `--audio_vae`. Failed jobs leave a `.failed.json` diagnostic.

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
The custom layouts are **not supported by stock ComfyUI inference**; use the native preview or standalone path.

### Diagnostics

Profiling ends after a fixed window and training continues. Both validation probes add no-gradient forwards. The recipes in
[Experimental recipe examples](#experimental-recipe-examples) enable both because checkpoint selection reads
`val/drift/prompted_rel` and `val/rollout/field_cos` from them. Drop them from runs that no longer track the field.

| Option | Purpose |
| --- | --- |
| `--no_h3_nan_guard` | Disable the nonfinite-value check that runs automatically with fused backward or `--h3_log_step_telemetry`. |
| `--h3_term_grad_every 0` | Every N steps differentiate each loss term (main objective, null anchor, field floor, rollout anchor, base preservation) on the adapter separately and report `h3/grad/<term>_norm` and pairwise `h3/grad/cos_<a>_<b>`: whether the terms agree or fight. One extra backward per term on those steps and one flattened fp32 gradient per term held at once. Single-process only and only with `--blocks_to_swap 0`: a block-swap offloader retires blocks on backward-hook firings, which a separate per-term backward would trip; skipped with a warning otherwise. |
| `--h3_adapter_stats_every 0` | Every N steps report `h3/adapter/delta_norm` (Frobenius norm of the weight delta over the unsplit Linear LoRA modules; split and convolutional adapters are not counted) and, with an EMA, `h3/adapter/ema_rel_dist` (relative distance of the live parameters from their EMA). |
| `--h3_train_sigma_bins` | Report the data step's video loss under `loss/video/bin<k>` for its shifted-sigma bin (edges 0.5, 0.8, 0.9). |
| `--h3_validation_std` | Append `_std` for selected pooled metrics with at least two observations (see below). |
| `--h3_profile_steps N` | After three warm-up optimizer steps, record the next `N` with `torch.profiler` and print one table of device time per kernel category — attention, GEMM, host↔device swap (`Memcpy HtoD/DtoH`, i.e. block swap and offload traffic), elementwise/other — plus the idle time of the window outside the union of all kernel intervals. Details below. |
| `--h3_validation_field_probe` | Report what the adapter did to the guidance field, measured against the frozen base on the validation items. Details below. |
| `--h3_validation_rollout_probe N` | Roll the adapter and the frozen base from the same noise for `N` Euler steps and report, at the states reached, the adapter's clean-clip error and the surviving field. The field probe measures on noised data states, which generation never visits. Details below. |
| `--h3_validation_rollout_stop` | Unshifted sigma where the validation rollout stops (default `0.5`). Lower values walk further with the same step count. |

**Validation spread.** Sample standard deviations cover `val/field`, `val/field_cos`, `val/velocity_err_rel`,
`val/drift/prompted_rel`, `val/rollout/{field,field_cos}` and `val/trigger/{drift_bare,drift_gain,err_rel_bare,err_gain,leak_share,leak_cos}`.
Binned probes pool clip × sigma bin × task observations. There is no `_std` for individual bins, `val/loss`,
`val/field_dist`, `val/velocity_err` or `val/base/*`.

**Profiling.** Overlapping streams can make category totals exceed busy time. The log and `<output_dir>/<output_name>_profile.txt`
report timings. The file also lists the 30 heaviest kernels. Allow `3 + N` steps for a full window. `0` disables profiling.

**`--h3_validation_field_probe`.** Requires a validation set and `--cache_guidance_empty`, and rejects merged `--base_weights` because they change the reference checkpoint. `val/velocity_err` divides squared velocity error by target energy (take its square root for relative RMS error). `val/velocity_err_rel` divides by the base model's squared error. On a full fine-tune the reference is taken at step 0, when the weights still are the checkpoint, and written to `<output_name>_field_probe_base.pt` beside the checkpoints: start such a run with `--validate_at_start`. A resumed run reads the file back and refuses it when the checkpoint, validation config, seed or item cap differ from the ones it was taken under; single process only. `val/drift/prompted_rel` reports how far the prompted prediction moved relative to the base field.

**`--h3_validation_rollout_probe`.** Costs `2N+4` no-grad forwards per validation. `0` (default) disables. Incompatible with merged `--base_weights` for the same reason as the field probe. Not available on a full fine-tune, which keeps no frozen base to evaluate at the walked-to state.

### Train a learned context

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
  --blocks_to_swap 30 --block_swap_h2d_only --block_swap_ring_size 2
```

Reduce `--blocks_to_swap` to reduce transfer overhead when more device memory is available.
Optional `--h3_adaln_rank 16` changes the base AdaLN approximation, independently of context length.
Backward defaults to BF16. For `--h3_convrot_int8_bwd int8` use INT8 forward with online ConvRot (requires Triton) or a pre-quantized ConvRot base.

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
context. The exported embedding stores the optimized rows under `conditioning`.

To train while a fixed LoRA is applied to H3, pass it with `--h3_overlay_weights`.

Use one process, one GPU and batch size 1. The trainer rejects `--base_weights`, `--network_weights`, `--dim_from_weights`,
`--network_args`, `--network_dropout`, `--scale_weight_norms`, base or audio preservation, guidance distillation and caption dropout.
Use separate teacher forwards. Learned contexts do not support `--h3_rollout_fused_teacher`.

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
`guidance_strength` (default `3.0`) scales the text direction. Set `batch_all_targets = true` to process every target
instead of sampling one. `audio_latent_frames` defaults to `1`. Add `[[anchors]]` with a `prompt` to preserve unrelated concepts.
`anchor_strength` (default `1`) weights the penalty and `anchor_cap_mult` (default `5`) caps it relative to a moving average.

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
Scores can depend on presentation order. Check quality against the base on held-out prompts before adopting an export.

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
Exports are ordinary H3 LoRAs. Inference needs no judge.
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
| Training | `--dtype bfloat16` is the only supported dtype and the default. `--text_encoder_quantization` defaults to `int8` here and `none` in the main trainer. `--disable_token_refiner` excludes refiner adapters. `--save_every` sets the checkpoint interval in steps. |
| Loss | `--video_loss_weight` and `--audio_loss_weight` weight the modalities. `--advantage_clip` limits reward outliers, `--beta_mix` mixes current and previous predictions and `--kl_beta` weights reference MSE to limit drift. |
| Scoring process | `--reward_python` selects the interpreter, `--reward_device` the judge device and `--reward_attn_implementation` the attention backend (`sdpa` or `eager`). |
| Scoring limits | `--reward_max_frames` and `--reward_video_max_pixels` reduce judge memory at the cost of temporal or spatial detail. `--reward_pair_batch_size` sets pairs per batch and `--reward_max_new_tokens` limits generated tokens. |
| Scoring generation | `--reward_do_sample` enables sampling (default). `--no-reward_do_sample` disables sampling for repeatable comparisons. `--reward_seed`, `--reward_temperature`, `--reward_top_k` and `--reward_top_p` configure sampling. |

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

```shell
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch \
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

For dense training, `--save_state` writes a standalone `*-state` directory containing the full transformer, optimizer,
scheduler, RNG and training position. Budget disk space for a full model in each retained state, in addition to the ordinary
weight checkpoints. Packed ring tensors are streamed without a whole-model CPU clone. Resume from the state directory,
not the neighboring weight file, which restores weights only.
An interrupted dense save retains `h3_dense_state.incomplete`; `--resume` and `--autoresume` reject that directory.

<a id="full-ft-constraints-and-incompatibilities"></a>

| Option | Purpose | Requirements and limits |
| --- | --- | --- |
| `--mixed_precision bf16 --full_bf16` | Reference BF16 configuration. Defaults include gradient checkpointing, manual-rate Adafactor, per-parameter updates during backward, stochastic rounding and streaming saves. | Single GPU and process. No quantized base, adapters, overlays, preservation or rollout. |
| `--adafactor_triton` | Update eligible contiguous BF16 matrices with Triton, otherwise use fused PyTorch Adafactor. | Triton, `--fused_backward_pass`, `--max_grad_norm 0` and `--optimizer_args scale_parameter=False relative_step=False`. `warmup_init=False` is the default. |
| `--blocks_to_swap N` | Use ordinary backward-capable transfers when weights exceed VRAM and pinned masters would exceed host RAM. | At most 48 of 50 blocks. Use `block` granularity without `--block_swap_h2d_only`. |
| `--block_swap_trainable_ring` | Coalesce transfers and write updates back to pinned CPU weights. | Block swap, gradient checkpointing, fused backward and `--use_pinned_memory_for_block_swap`. |
| `--block_swap_ring_size N` / `--h3_split_trainable_ring` | Start with two GPU buffers. Split H2D and D2H streams if transfers stall and a third buffer fits. | Split streams require the trainable ring, size 3 and at most 47 swapped blocks. |
| `--h3_defer_ring_writeback` | Delay the last writeback until the next traversal to reduce stalls on short clips. | Trainable ring. Validation, saves and accumulation boundaries flush updates. |
| `--block_swap_pin_pool_blocks N` | Group up to N CPU masters per pinned allocation to reduce allocation overhead. | N ≥ 1 (default 1). Larger values require the trainable ring. |
| `--h3_short_batch_swap SWAP MAX_LATENT_FRAMES` | Keep more blocks resident for short clips in mixed-length runs. | Trainable ring, `0 < SWAP < blocks_to_swap`, positive frame limit, `--gradient_accumulation_steps 1` and checkpointing all 50 blocks (no swapped-only mode). |
| `--gradient_checkpointing_cpu_offload` | Trade transfers for lower activation memory on long sequences. | Gradient checkpointing. Growth of 4 or 8 MiB also requires `--h3_reusable_activation_offload`. See [offload](#activation-checkpointing-and-offload). |
| `--h3_linear_cache_blocks N` | Skip replay GEMMs by staging selected linear outputs in pinned RAM for the first N checkpointed blocks (supported in dense full fine-tuning and in LoRA with BF16 or `--h3_frozen_nvfp4` bases). | 0..50 (default 0). Gradient checkpointing without CPU activation offload, selective retention, fullgraph, chunked FFNs, Quartet-II, `--h3_lora_fused_bf16`, FP8 bases, or ConvRot INT8 bases. Dense MXFP8 permits only `fc1`. |
| `--h3_linear_cache_dtype {bf16,fp8}` | BF16 (default) preserves activations exactly. Lossy FP8 with an FP32 scale per 128 values reduces pinned host RAM and D2H/H2D bandwidth. It changes cached activations only. | FP8 requires `--h3_linear_cache_blocks` above zero. The same block and base restrictions apply in LoRA and dense full fine-tuning. |
| `--h3_linear_cache_mode` / `--h3_linear_cache_max_ram_gib G` | Choose `out_fc2` (output and FC2), `fc1`, `ffn_out` (all three, default) or `all` (adds QKV). Start small. Excess projections recompute. | G caps offload per pass (0 unlimited). Positive G requires N > 0. |
| `--h3_bf16_tma_dw` | Benchmark BF16 weight gradients for QKV, output and FFN projections at ≥1808 tokens. Shorter inputs use ordinary matmul. | RTX 50-series (SM120), CUDA and Triton `TensorDescriptor.from_tensor`. No fullgraph or `--h3_checkpoint_keep` above `attention`. |
| `--h3_attention_mxfp8` | Start with `forward` for QKV and output. `forward_dx` includes input gradients, `forward_dx_tma_qkv_dw` adds BF16 TMA QKV weight gradients, and `forward_dx_dw` computes QKV and output weight gradients in MXFP8 with independent-seed stochastic rounding. Default `off`. | SM120 CUDA and Triton. TMA needs `TensorDescriptor.from_tensor`. Keep only `none` or `attention`. `forward_dx_dw` persists its SR seed stream in `h3_mxfp8_dw_rng.json`. `MUSUBI_TUNER_H3_MXFP8_WEIGHT_CACHE_MIB` budgets replay storage (default 0). |
| `--h3_quartet2_ffn` | Test NVFP4 when FFN computation dominates. `--h3_quartet2_backward nvfp4` is the only backward mode. It has no effect with Quartet-II off. | SM100/103/120, Linux, CUDA with `nvcc` and successful native preflight. No pseudoquant fallback, INT8 attention, fullgraph, chunking, `--h3_checkpoint_keep mlp`, frozen blocks or frozen main FFN weights. |
| `--h3_quartet2_attention` | Extend native NVFP4 to main-block QKV and output projections (off by default). This is separate from the attention kernel. | Requires `--h3_quartet2_ffn`, trainable attention weights, checkpoint keep `none` or `attention` and no `--h3_bf16_tma_dw`. Explicit `--h3_attention_mxfp8` modes require a positive MXFP8 tail and apply only there. |
| `--h3_quartet2_bf16_tail N` | Keep FFNs and enabled Quartet-II attention projections in BF16 for the last N blocks (default 0). The BF16 blocks always come last. | Enable Quartet-II and leave at least one Quartet-II block across both tails. |
| `--h3_quartet2_mxfp8_tail N` | Use MXFP8 for both FFN projections during training (forward, checkpoint replay and input gradients). With `--h3_quartet2_attention` the same blocks use MXFP8 QKV/Out (defaults to `forward_dx` when the projection mode is `off`). Choose `--h3_attention_mxfp8 forward_dx_dw` for MXFP8 weight gradients in both FFN and QKV/Out. Tail length defaults to 0. | Requires Quartet-II, SM120 and the MXFP8 runtime. Leave `MUSUBI_TUNER_H3_MXFP8_WEIGHT_CACHE_MIB` unset or zero. |
| `--h3_quartet2_replay_cache SPEC` | Cache selected Quartet-II linear outputs (`qkv`, `out`, `fc1`, `fc2`) on GPU during forward so gradient-checkpointed backward skips recomputation with bit-identical numerics (off by default). Example: `fc2:46,out:46` or `fc2:46,out:46,qkv:10`. | Requires `--h3_quartet2_ffn` (`qkv`/`out` also require `--h3_quartet2_attention`). Format is comma-separated `NAME:BLOCKS` (`0..50`), no duplicates; budget block counts to fit spare VRAM. |
| `--h3_multi_timestep_per_clip` | Amortize transfers across two independent noise and timestep draws per clip in one update. | batch size 1 (`[1, C, T, H, W]` video clip) and `--gradient_accumulation_steps 1`. Incompatible with `--h3_immiscible`, `--num_timestep_buckets`, `--h3_projection_scale`, `--h3_timestep_focus_probability`, `--h3_sparse_teacher_loss_weight`, and `--h3_sparse_router`. |
| `--h3_block_stationary_batch` | Run distinct batch items through one block-stationary traversal to amortize block-swap transfers without packing sequences together. | Plain video objective with dataset batch size ≥ 2; incompatible with `--h3_pack_clips`, `--h3_sequential_draws`, `--h3_multi_timestep_per_clip`, `--h3_linear_cache_blocks`, and `--h3_checkpoint_keep` above `none`. Requires ring size ≥ 3 with the trainable ring. |
| `--h3_immiscible` | For paired clips, minimize total clip-to-noise distance by swapping noise assignments. | batch size 1 or 2 with matching floating-point `[B, C, T, H, W]` video latents and noise on the same device (batch size 1 is a no-op). Incompatible with `--h3_multi_timestep_per_clip`. |
| `--h3_apollo_mini` | Try rank-one BF16 optimizer state reduction for dense matrices. Other tensors use Adafactor. | Triton Adafactor, `beta1=None` and `weight_decay=0`. Resume with the same setting. |
| `--h3_adaln_rank 16` | Reduce AdaLN storage. Export includes `adaln_t_table` and reduced weights. | Requires an unpruned BF16 source and an inference loader supporting the reduced layout. |
| `--h3_freeze_blocks 0-19,45` / `--h3_freeze_params REGEX ...` | Exclude selected blocks or parameters from updates and optimizer state. Leave unset for full training. | Valid indices and at least one match per regex (`re.search`). Selections are recorded in metadata. |
| `--no_mem_eff_save` | Switch from streaming to ordinary safetensors output. | Enough host RAM for a contiguous checkpoint. |
| `--skip_final_save` | Omit final weights and state for timing runs or when periodic checkpoints suffice. | Includes dashboard stop. Periodic and manual saves still run. Explicit save-and-stop takes priority. |

### Opt-in speed recipes for SM120

The conservative CLI defaults are unchanged. These combinations change arithmetic. Compare loss and samples with your baseline before a long run. Both use `--sdpa`, `--gradient_checkpointing` and the default `--h3_checkpoint_keep none`. Leave Triton Q/K norm with RoPE, indexed AdaLN and SwiGLU on Auto.

- **LoRA** — Combine `--h3_frozen_nvfp4 --h3_frozen_nvfp4_compute w4a4 --h3_attention_kernel sm120_fp8_hadamard --h3_linear_cache_blocks 4 --h3_linear_cache_dtype fp8 --h3_lora_triton_up_add --h3_varlen_padding`. Four cached blocks are a starting point. Increase with available host RAM. Varlen padding helps eligible padded batches with FlashAttention and otherwise falls back to masked SDPA.
- **Full fine-tuning** — With BF16 full training and manual-LR Adafactor, try `--h3_quartet2_ffn --h3_quartet2_attention --h3_quartet2_mxfp8_tail 10 --h3_attention_mxfp8 forward_dx_dw --h3_attention_kernel sm120_fp8_hadamard --fused_backward_pass --adafactor_triton`. Leave linear caching off. Adjust the tail to trade speed for precision (for example `--h3_quartet2_mxfp8_tail 4 --h3_attention_mxfp8 off` for lower overhead when MXFP8 weight gradients are not needed). When spare VRAM is available under gradient checkpointing, add `--h3_quartet2_replay_cache fc2:46,out:46` (or `fc2:46,out:46,qkv:10` on 32 GiB GPUs with `--blocks_to_swap 47`) to skip replay GEMMs without changing numerics. When resuming a plain BF16 checkpoint without `h3_mxfp8_dw_rng.json` using `--h3_resume_precision_transition bf16_to_quartet2`, set `--h3_attention_mxfp8` to `forward_dx` or `off` because `forward_dx_dw` requires that file.

With `--h3_quartet2_ffn`, the first blocks use NVFP4, followed by the MXFP8 blocks and then the BF16 blocks. On a 50-block model, the two counts can total at most 49. To switch the last ten FFNs from BF16 to MXFP8, set `--h3_quartet2_mxfp8_tail 10 --h3_quartet2_bf16_tail 0`. Setting the counts to 3 and 7 instead selects MXFP8 for blocks 40–42 and BF16 for 43–49. MXFP8 tail splits are experimental; validate quality and loss before long runs. Resume with both counts unchanged. Evaluation and sampling use the ordinary BF16 projections.

For dense training with the plain video objective, three optional modes share a single block traversal and average item losses before one backward pass. Disable `--h3_linear_cache_blocks` and `--h3_checkpoint_keep` for all three; `--h3_attention_cache_blocks` is supported with `--h3_pack_clips` (CUDA varlen O+LSE) and `--h3_block_stationary_batch`, but must be disabled with `--h3_sequential_draws`. All three are off by default.

- `--h3_sequential_draws 2` (or any K ≥ 2) uses one dataset clip, independent noise and timesteps, and shared conditioning. It implies `--h3_multi_timestep_per_clip` and requires accumulation 1. Use at least three slots with the trainable ring. Each block processes draws in sequence. Checkpoint inputs still scale with K.
- `--h3_pack_clips` uses distinct items from a video batch with independent timesteps. Set dataset batch size to at least two and disable caption dropout. The dataset still buckets latent shapes together. Text lengths may differ. The model refines text separately. Supported CUDA inputs use FlashAttention varlen by default. With `--h3_attention_kernel sm120_fp8_hadamard` or `sm120_fp8`, equal-length clips run as a batch and unequal clips run separately. FP8 attention excludes `--h3_pack_tokens` padding and zeros its output and gradients. Both CUDA paths support `--h3_attention_cache_blocks` for output and log-sum-exp caching. Packed FP8 uses an eager attention call inside compiled blocks, so use `--compile` without `--compile_fullgraph`. The fallback uses a quadratic block-diagonal SDPA mask. Custom masks and pre-padded inputs are unsupported.
- `--h3_block_stationary_batch` runs distinct items from a video batch (`batch_size ≥ 2`) sequentially inside each transformer block so every swapped block is fetched once per batch while keeping each item's attention isolated without concatenating sequences. Incompatible with `--h3_pack_clips` and repeated timesteps; requires at least three slots with the trainable ring.
- With clip packing, `--h3_pack_tokens` (for example, `3632` or `3712`) sets a fixed total row count for compiled blocks. Choose a capacity covering all media and text rows in the batch. Overflow raises an error. Spare rows form an isolated segment discarded before decoding. Zero uses the actual total. Keep clip count and timestep table shapes fixed for compilation.

Step time and VRAM usage depend heavily on the GPU, host RAM, PCIe bandwidth, clip buckets, and software stack, so benchmark candidate flag combinations on the target machine before a long run.

Use the trainable ring rather than ordinary backward-capable block swap whenever host RAM and ring buffers fit; pair pinned swap with `PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_ALLOC_CONF` set to `expandable_segments:True,pinned_max_cached_size_mb:16` when allocator fragmentation is observed.

For Ref2VA, use the Ref2VA BF16 checkpoint, a `ref2va`
conditioning cache plus reference latents, and `--h3_training_mode ref2va`.

## Training a guidance-distilled model

The released H3 checkpoints use guidance distillation. Plain flow matching can change the difference between
prompted and empty-prompt predictions. Compare held-out loss and samples with the same prompts, seeds and geometry.

The *field* is the prompted prediction minus the empty-prompt (null) prediction. Compare its length and direction separately.

| Goal | Method |
| --- | --- |
| Measure ordinary flow matching | Plain LoRA |
| Train with a matching FL2VA adapter available | Frozen training adapter, removed for previews |
| Amplify the data target relative to the empty prediction | Contrastive guidance for a moving reference or frozen-null guidance for a fixed one |
| Limit drift in the prompted-minus-empty difference | Direct field preservation |
| Fit a guided combination of both predictions | CFG-consistency |
| Transfer information available only during training | Teacher matching at noised data states or rollout supervision on sampled states |
| Separate triggered behavior from ordinary prompts | Two-teacher distillation |

### Plain LoRA

Plain LoRA uses the ordinary flow-matching objective on either checkpoint. It adds no guidance or preservation loss.
Use it as a baseline for both training cost and held-out samples.

<a id="recommended-training-adapter"></a>

### Baseline: frozen training adapter

<a id="de-distilling-adapter"></a>
<a id="de-distilling-adapter---base_weights"></a>

Use a frozen training adapter matched to the exact H3 checkpoint:

```shell
--h3_overlay_weights training_adapter.safetensors --h3_overlay_training_only
```

Use the ordinary flow-matching objective for this baseline; leave guidance, rollout, and preservation objectives off.

The frozen overlay stays separate even on an INT8 ConvRot base. Training and data-loss validation use it by default.
Training-only mode disables it for previews and excludes it from export. Load just the learned LoRA on the original checkpoint at inference.

`--h3_overlay_weights_multiplier` sets the training adapter strength (default `1.0`). Omitting
`--h3_overlay_training_only` keeps the overlay active during previews too. Full fine-tuning is unsupported.
With training-only mode, `--h3_validation_field_probe` and `--h3_validation_rollout_probe` require
`--h3_validate_without_overlay`. That flag disables the overlay for the whole validation pass, data loss included, so
every validation metric describes the learned LoRA on the original checkpoint, the configuration used at inference.
`--h3_validate_without_overlay` cannot be combined with `--base_weights`.
The overlay approximates undistilled behavior and adds LoRA computation without another transformer forward.

| Training adapter | Intended data |
| --- | --- |
| [CircleStone Labs image adapter](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Training-Adapter) (`minimax_h3_image_training_adapter.safetensors`) | Image training; validate separately for video or mixed data. |
| [Ostris v3](https://huggingface.co/ostris/minimax_h3_training_adapter/tree/main) (`minimax_h3_training_adapter_v3.safetensors`) | FL2VA training; validate on the intended data modality. |
| [DiffSynth-Studio training adapter](https://huggingface.co/DiffSynth-Studio/MiniMax-H3-TrainingAdapter) | Check compatibility with the checkpoint and task before use. |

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

#### Teacher matching

This opt-in LoRA objective fits a text-only student to the frozen checkpoint at the **same noisy state**. The teacher
receives extra conditions. The student stays text-only at inference. Budget one extra frozen forward per step and cache both presentations.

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
Use an unconditioned `t2va` student layout. Teacher matching excludes guidance distillation, rollout, two-teacher,
DOP, base preservation, null anchoring, caption dropout, observed modalities, extension, masks, keyframes, guide spans and Qwen control dropout.

#### Contrastive guidance loss

The target is the student's empty prediction plus `S` times the offset from it to data velocity. This reference moves with training.
Cache with `--cache_guidance_empty`. Set `--h3_guidance_loss_form contrastive` and choose **either**
`--h3_guidance_distillation_scale S` **or** `--h3_guidance_scale_range L,U`. See [Auxiliary objectives](#auxiliary-objectives)
for the schedule, sampling probability, audio override and CFG-Zero options.

#### Frozen-null target with the null anchor

Use a fixed or sampled guidance scale as above. The normalized loss uses the frozen checkpoint's empty prediction.
The anchor penalizes drift of the student's empty branch. Choose its weight with held-out samples with and without the trigger.

- **Flags:** `--h3_guidance_loss_form normalized`, `--h3_guidance_null_source frozen`,
  `--h3_guidance_null_anchor_weight W`; `--h3_guidance_null_anchor_sigma_min 0.9` and
  `--h3_rollout_field_floor_sigma_min 0.9` gate the anchor and rollout floor at high sigma. Other options include
  `--h3_guidance_null_anchor_weight_end`,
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
This trains the guided combination of the adapter’s prompted and empty predictions to match the frozen base’s prompted prediction by default. Dense full fine-tuning rejects this objective.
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
  video activations in early transformer attention projections (`blocks.<idx>.attn.{qkv_proj,out_proj}`). Use it to limit changes to video projections when adapting the empty branch.
  Relative projection weights are set by `--h3_attn_vid_iso_qkv_out_weights` (default `0.1,1.0,1.0,0.5`),
  targeted blocks by `--h3_attn_vid_iso_blocks` (default `0:10`, or `all` / comma list), token subsample cap by
  `--h3_attn_vid_iso_max_tokens` (default `256`), `out_proj` branch scope by `--h3_attn_vid_iso_out_mode`
  (`empty` default, or `all`), scale mode by `--h3_attn_vid_iso_loss_mode` (`mse` default, or `rms`), and
  optional empty-branch text isolation by `--h3_attn_vid_iso_empty_text_weight` (default `0`).
- Incompatible with `--h3_adapter_prompt_only` and `--h3_reusable_activation_offload`. Merged `--base_weights` require `--h3_cfg_consistency_target velocity`.
  Use `--h3_base_weights_runtime_attach` or `--h3_overlay_weights` for removable weights.

#### Orthogonal projection target

`--h3_projection_scale S` replaces the prompted data target with a projection that constrains changes
along the frozen base guidance field. Requires `--cache_guidance_empty` and adds two frozen-model passes.
Caption-dropout steps keep the ordinary objective. Removable overlays are supported; merged `--base_weights`
and other replacement objectives (guidance distillation, repair, rollout supervision, two-teacher,
teacher matching, sparse-teacher-only) are incompatible. Off when omitted.

#### One-run adapter reamplification

Set `--h3_reamplify_scale 2.0 --h3_reamplify_after N` to train normally for N updates,
then freeze a copy of the adapter at step N and amplify its prompted-minus-empty field.
Comma-separated scales select equal-width sigma bins. `--h3_reamplify_probability P` controls
the fraction of later steps using this target; other steps retain the data objective.

`--h3_reamplify_scale auto` fixes factors from validation field measurements. It requires
`--h3_validation_field_probe`, full-range validation (`0..1000`) at a positive step no later than step N,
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

Use SOAR when errors accumulate along the sampling trajectory. Set `--h3_soar_weight 1.0` to add a correction loss to H3 LoRA or full training; `0` (default) disables it.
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
  `--h3_rollout_steps` (2) and `--h3_rollout_window` (1).
- `--h3_rollout_fused_teacher` saves transfers under swap but may increase transient VRAM. It excludes block-sparse
  attention, network/rank/module dropout and learned contexts. Leave it off if memory is tight.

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
cache. Directory mode checks shared images plus `--teacher_frames` against nine **per target** before extracting that
target's frames. Earlier targets may already be written. JSONL also checks the twelve-reference total.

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

`--h3_rollout_field_floor 0.3` adds a soft penalty when the field shrinks relative to the frozen checkpoint.
It measures against the frozen empty branch, so the student's own empty prediction may still drift.
Requires `--h3_rollout_supervision` and `--cache_guidance_empty`. Budget two frozen forwards per supervised state.
See [Auxiliary objectives](#auxiliary-objectives) for direction, magnitude and sigma controls.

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
concept up to step `N`, freezes the adapter as the teacher, and distills for the rest of the run. The student keeps
its weights across the switch. The teacher is written to `<output_dir>/<output_name>-teacher-step<N>.safetensors`.

- Use with T2VA/FL2VA. Ref2VA and `--h3_adapter_prompt_only` are unsupported.
- Compare held-out prompts with and without the trigger to check whether the concept appears unintentionally.

- **Requirements:**
  - Text cached with `--h3_dop_trigger` and `--h3_dop_caption_mode bare`, the same values passed to training; cache identity is checked before the first step.
  - `--h3_two_teacher_weights` and `--h3_two_teacher_snapshot_step` are mutually exclusive; one is required.
  - `--h3_rollout_supervision` and `--h3_guidance_distillation_scale` are rejected, except under `--h3_two_teacher_snapshot_step`, where they run before the switch and stop at the switch.
  - `--h3_two_teacher_snapshot_step` is rejected with `--scale_weight_norms`, and must be below the run's resolved step count.
  - A run resumed past the snapshot step is refused because the teacher is not in the checkpoint; continue as the two-command form with the boundary checkpoint as `--h3_two_teacher_weights`.
- **Behavior and flags:** `--h3_two_teacher_weights`, `--h3_two_teacher_loss_weight`; optionally
  `--h3_two_teacher_bare_weight`, `--h3_two_teacher_data_weight` (`0` trains on the two teachers alone; above `0` mixes the ordinary data objective back in), `--h3_two_teacher_sigma_min`,
  `--h3_two_teacher_multiplier`, `--h3_two_teacher_snapshot_step`. Caption-dropout steps and steps below `--h3_two_teacher_sigma_min` train the ordinary objective. The trigger-free branch is backpropagated before the ordinary pass so variable prompt lengths stay compatible with activation checkpointing and block swapping. Reports `loss/two_teacher_trigger`, `loss/two_teacher_bare`, and `h3/two_teacher_active`.

<a id="stability-controls"></a>

#### Additional controls

- `--h3_adapter_ema_decay 0.999` smooths adapter parameters after each optimizer step. Every saved checkpoint gets an
  adjacent `<checkpoint stem>-ema.safetensors` adapter. `--h3_validate_ema` evaluates the average instead of the live adapter.
- `--h3_validation_multipliers 0.75,1.25` repeats the data-state validation at each listed LoRA multiplier and reports
  `val/m<multiplier>/velocity_err_rel`, `field`, `field_cos` and `drift/prompted_rel`. One extra pass per multiplier; the
  rollout probe is not repeated. LoRA runs only.
- `--h3_validation_bare_dataset_config bare.toml`: the trigger probe. A second validation set over the same items
  with the trigger removed from the captions (latents shared through `latent_cache_directory`, text cached
  separately). Reports whether the adapter changes the prediction more with the trigger than without, i.e. whether
  the concept is conditional. LoRA runs only; doubles the probe cost.
- See [Diagnostics](#diagnostics) for gradient, adapter and validation statistics.

### Metrics

Use `--validation_dataset_config` with a validation interval. Enable `--h3_validation_field_probe` for noised
data states and `--h3_validation_rollout_probe N` for states reached during sampling. Compare the same set of clips
and sigma bins across checkpoints. A `val/velocity_err_rel` below 1 means lower error than the base on those targets.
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
| `val/field`, `val/field_cos`, `val/field_dist` (+ `/bin{k}`) | field probe | Field length over the base's, cosine to the base's field, and a combined distance, at noised data states. |
| `val/velocity_err`, `val/velocity_err_rel` (+ `/bin{k}`) | field probe | Squared velocity error divided by target energy or by the base model's squared error, respectively. |
| `val/drift/prompted_rel` (+ `/bin{k}`) | field probe | Distance of the prompted prediction from the base's, relative to the base's field length. |
| `val/drift/prompted`, `val/drift/empty` | field probe | Absolute drift from the base on prompted and empty inputs. |
| `val/field_if_null_pinned` | field probe | Field length the adapter would have if its empty branch were held at the base's. |
| `val/base/empty_rms`, `val/base/prompted_rms`, `val/base/field_rel`, `val/base/cos_prompted_empty` (+ `/bin{k}`) | field probe | The frozen base alone: RMS of its empty-prompt and prompted predictions, field length over the prompted RMS, and the cosine between the two. A check of the reference every anchor and field metric uses. |
| `val/trigger/drift_gain`, `val/trigger/err_gain` | bare dataset config | Prompted drift with the trigger minus without; fit improvement with the trigger minus without. |
| `val/trigger/leak_share`, `val/trigger/leak_cos` (+ `/bin{k}`) | bare dataset config | The adapter's move on the bare caption projected onto its move with the trigger at the same item and state: the share of the trigger's update the bare prompt received, and the cosine between the two moves. Pairs only items at the same position in both sets; `val/trigger/leak_pairs` counts the paired item-and-sigma-bin states. |
| `val/trigger/drift_gain/bin{k}`, `val/trigger/err_gain/bin{k}`, `val/trigger/drift_bare`, `val/trigger/err_rel_bare`, `val/trigger/pairs` | bare dataset config | The same per sigma bin; the bare-caption values; the number of paired items. |
| `val/rollout/field`, `val/rollout/field_cos` | rollout probe | Field length and direction at the states the adapted sampler reaches. |
| `val/rollout/x0_err`, `/step{i}` | rollout probe | Clean-clip error along the adapted model's own sampling trajectory; growth with `i` means compounding error. |
| `loss/guidance_null_anchor`, `loss/rollout_null_anchor` | anchor weights above 0 | Data-state and rollout-state null anchor terms. |
| `loss/base_preservation`, `loss/dop` | `--h3_base_preservation_loss_weight`, `--h3_dop_loss_weight` | Base-preservation and Differential Output Preservation terms. |
| `loss/audio_preservation` | `--h3_audio_preservation_loss_weight` | Scaled audio base-preservation MSE (`h3/audio_preservation_active` marks active steps). |
| `loss/cfg_consistency`, `loss/cfg_consistency_video`, `loss/cfg_consistency_audio` | `--h3_cfg_consistency_weight` | MSE before weighting by `W / P`. `--h3_cfg_consistency_normalize inv_s` divides the residual by the guidance scale first. `none` skips division. |
| `h3/sigma_video`, `h3/sigma_audio` | always | Mean shifted sigma of the step's draw per modality. |
| `h3/video_sigma_effective`, `h3/mode_t2va`, `h3/mode_i2va`, `h3/caption_dropped` | `--h3_log_step_telemetry` | Effective video sigma, per-step `t2va`/`i2va` conditioning fractions, and empty-caption indicator. |
| `h3/*_active`, `h3/no_active_target` | the corresponding flag | 1.0 on steps where that path fired (guidance branch, base preservation, DOP, null anchor, rollout, control dropout); `no_active_target` flags a step with nothing to supervise. |
| `*_std` | `--h3_validation_std` | Sample spread for the pooled metrics listed in [Diagnostics](#diagnostics). |

Compare validation metrics with renders at the intended resolution and length. There is no universal
drift threshold for visible artifacts.

### Experimental recipe examples

These fragments supplement a working training command. Use a held-out dataset and the required empty-prompt
and teacher caches. Weights, thresholds and step counts are examples.

Common flags:

```shell
--network_module networks.lora_minimax_h3 --network_dim 16 --network_alpha 16 --h3_adaln_rank 16 \
--optimizer_type adamw8bit --learning_rate 1e-4 \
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

Use `--frame_count 1` to generate a PNG, JPEG or WebP image with a single target video latent. One-frame generation and three or more FL2VA controls are experimental; compare results with one or two controls before choosing a dataset layout.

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

For a plain image, omit the condition images and control indices. Ref2VA image references use the usual `--reference_image` option and can set `--one_frame "target_index=24"`. Standalone audio references and video keyframe/guide options cannot be used in one-frame mode. Do not mix timed FL2VA controls with Ref2VA references. Image output skips audio decoding.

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

Add `--one_frame --task fl2va` to both [cache commands](#train-fl2va), and `--one_frame --h3_training_mode fl2va` to training. Latent caching requires both `--vae` and `--audio_vae` because the dataset marks every one-frame layout as requiring the audio encoder.

For plain image training, omit controls and their indices and use `--task t2va` for caching. For Ref2VA, omit `fp_1f_clean_indices`, use image controls as untimed references, cache with `--task ref2va`, and train with `--h3_training_mode ref2va`. Use one-frame mode for a single latent per image or timed image slots. Choose `--h3_image_mode` to train a short video target from a still.

Training sample lines use repeatable `--ci` and placement through `--of`:

```text
Caption with numbered pictures --w 512 --h 512 --f 1 --s 30 --ci /images/a.png --ci /images/b.png --ci /images/c.png --of target_index=24,control_index=0;48;96
```

`--i` and `--ei` are the two-slot aliases and cannot be mixed with `--ci`.

`--skip_existing` rebuilds outdated one-frame latent caches; earlier endpoint-only caches require re-caching. Changing only timestamps rebuilds latents; changing control files also rebuilds text embeddings. Existing video caches retain their format.

In the dashboard, enable **One-frame images** for caching and training, then set the image dataset's control and target indices. For generation, enable **One-frame image**, enter the ordered condition paths and frame positions, and choose an output name; the dashboard defaults to PNG.

### One-frame images with several target slots

One-frame mode can generate and train several target images jointly in one forward pass. Each target slot is its own
single-frame latent, encoded and decoded separately by the video VAE, placed at its own 24 fps pixel-frame index. Slot
indices may be negative.

| Option | Where | Values | Effect |
| --- | --- | --- | --- |
| `fp_1f_target_indices` | dataset | TOML array of signed integers | One index per target slot, in slot order. Replaces `fp_1f_target_index`; the two cannot be combined. With it, `fp_1f_clean_indices` may also be signed. |
| `--one_frame "target_indices=A;B;...,control_index=C;..."` | inference, `--of` in `--from_file` lines | signed integers | Same placement for generation. `target_index` keeps its non-negative single-target form. |
| `--h3_target_noise_coupling` | training, inference | `independent` (default), `shared` | Use `independent` for separate random draws. To test coordination across related slots, `shared` starts every slot from slot 0's noise draw; each slot keeps an N(0, 1) marginal. Applies to every noise draw of a slot batch, rollout draws included. `shared` is rejected by training when no training dataset declares `fp_1f_target_indices`, and by inference without `target_indices`. |
| `--h3_reference_route` | text caching, training, inference | `dual` (default), `qwen_image_only`, `dit_latent_only`, `text_only` | Keep `dual` for standard conditioning. Use other routes to isolate each input's contribution. Routes show one-frame timed controls and Ref2VA image references to Qwen3-VL and as DiT latent rows (`dual`, the released presentation), to Qwen3-VL only, as DiT rows only, or to neither. A route changes only which rows are emitted: dropped controls keep their part in the slot placement and dropped image references keep their rotary span, so target positions are the same under every route. |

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
python minimax_h3_cache_latents.py --dataset_config dataset.toml --one_frame --task fl2va \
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

For PNG output, generation writes one PNG per slot, named `<output stem>_<slot>_index<index>.png` (here `layers_000_index-1.png`,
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
- Changing slot indices rebuilds latent caches with full `--skip_existing` checks. Changing slot images also rebuilds text caches;
  changing the route rebuilds text caches.
- Slots attend to each other and to the controls in one joint pass, so jointly generated slots are not equivalent to
  generating each slot on its own, and a LoRA trained with slots expects the same slot count and placement at inference.
- The dashboard dataset editor accepts a comma-separated signed target-index list and the Ordered Image Targets toggle.
  Use the list instead of the scalar target index.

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

Set **Reference route** consistently on Caching, Training and Inference. For dense training, use `--h3_reference_route`
in **Advanced dense H3 options**.

| Page | Controls |
| --- | --- |
| Caching | `--faster_check_samples`, `--debug_mode`, console settings (`console_*`) and `--disable_cudnn_backend`. |
| Training | LoRA, LoKr or LoHa. LoKr factor, NoRA, LoRA+ ratio and SDS edit **Extra network args**. Switching families removes incompatible arguments. The summary bar includes task presets for LoRA (**LoRA NVFP4**, **FL2VA Training Adapter**, **Ref2VA Omni**). |
| Adapter settings | Dedicated `--h3_lora_triton_up_add`, `--h3_token_refiner_lr_scale`, `--h3_lora_lr_multipliers`, `--h3_log_step_telemetry` and NaN guard (Automatic or Disabled via `--no_h3_nan_guard`), validation and shared training options. CFG-consistency needs empty guidance cached. |
| Inference | Set a multiplier for each LoRA. For each of `--h3_text_visual_max_pixels` and `--h3_text_visual_max_tokens` choose **Inherit from caching**, `0` for uncapped, or a positive custom cap. |

On **Full Fine-Tune**, select **MiniMax H3 (dense BF16)**. It shares dataset and cache settings but has separate
training, output and resume settings. Dedicated fields cover `--h3_attention_kernel`, `--h3_quartet2_attention`, `--h3_linear_cache_dtype`, `--h3_linear_cache_blocks`, `--h3_linear_cache_mode`,
`--h3_linear_cache_max_ram_gib`, `--h3_bf16_tma_dw`, `--h3_freeze_blocks`, `--h3_freeze_params` and `--resume_from_huggingface`.
**Defer ring writeback** needs the trainable ring. Install native prerequisites separately for Quartet-II or MXFP8.

**Advanced dense H3 options** checks allowed names, types and argument combinations before launch. The trainer checks
datasets, models and hardware during initialization. Match caption and visual limits to the text cache.
The list includes timing, conditioning, losses, offload, previews, field probes, AdaLN rank and resume-as-new-shard, plus

- `--h3_train_sigma_bins`, `--h3_log_step_telemetry` and `--no_h3_nan_guard`
- `--h3_timestep_focus_min`, `--h3_timestep_focus_max` and `--h3_timestep_focus_probability`
- `--h3_batched_microbatch`, `--h3_fused_qk_norm_rope`, `--no_h3_fused_qk_norm_rope`,
  `--h3_fused_indexed_adaln`, `--no_h3_fused_indexed_adaln` and `--h3_fused_elementwise`
- `--h3_measured_variance_weighting` and `--h3_measured_variance_weight_max`

For dense field probes, cache empty guidance and validate at start. Resume needs the step-zero reference.
Dense Qwen-control dropout is unavailable because some cache items lack a control-free counterpart.

> [!WARNING]
> The dashboard can launch arbitrary training processes with the permissions of its user. Do not bind it to a public interface unless access is protected. For remote use, keep `--host 127.0.0.1` and use an SSH tunnel.

Frontend developers can rebuild the bundled assets with `npm ci && npm run build` in `src/musubi_tuner/gui_dashboard/frontend`.
