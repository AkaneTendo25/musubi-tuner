<script>
	import FormField from '$lib/components/FormField.svelte';
	import FormSelect from '$lib/components/FormSelect.svelte';
	import FormToggle from '$lib/components/FormToggle.svelte';
	import FormGroup from '$lib/components/FormGroup.svelte';
	import PathInput from '$lib/components/PathInput.svelte';
	import { processValidation } from '$lib/stores/processes.js';
	import { projectConfig, updateSection } from '$lib/stores/project.js';

	let t = $derived($projectConfig?.h3_full_finetune || {});
	function update(key, value) { updateSection('h3_full_finetune', key, value); }
	function optionalNumber(value) { return value === '' ? null : Number(value); }
	function fieldError(path) {
		return $processValidation.full_finetune?.field_errors?.[path]?.[0] || '';
	}
</script>

<div class="grid grid-cols-1 xl:grid-cols-2 gap-4">
	<FormGroup title="H3 model and dataset">
		<div class="space-y-2 pt-2">
			<PathInput label="H3 DiT checkpoint" fieldPath="h3_full_finetune.h3_model" value={t.h3_model || ''} oninput={(e) => update('h3_model', e.target.value)} showFiles tooltip="Dense BF16 MiniMax H3 checkpoint." />
			<FormSelect label="Conditioning mode" fieldPath="h3_full_finetune.h3_training_mode" value={t.h3_training_mode || 'fl2va'} options={['fl2va', 'ref2va', 'ref2va_omni']} onchange={(e) => update('h3_training_mode', e.target.value)} />
			<PathInput label="Dataset config (optional)" fieldPath="h3_full_finetune.dataset_config" value={t.dataset_config || ''} oninput={(e) => update('dataset_config', e.target.value)} showFiles tooltip="Leave blank to use the shared H3 Dataset page." />
			<FormToggle label="One-frame image" fieldPath="h3_full_finetune.h3_one_frame" checked={t.h3_one_frame ?? false} onchange={(e) => update('h3_one_frame', e.target.checked)} />
			<p class="text-xs" style="color: var(--text-muted);">Dataset rows and conditioning caches are shared with the Dataset and Caching pages. Text-encoder and VAE paths there are used for sampling.</p>
		</div>
	</FormGroup>
	<FormGroup title="Dense optimization">
		<div class="space-y-2 pt-2">
			<p class="text-xs" style="color: var(--text-muted);">BF16 full training, gradient checkpointing, fused backward, and Adafactor are enabled by the H3 trainer.</p>
			<FormToggle label="Full BF16 (required)" fieldPath="h3_full_finetune.full_bf16" checked={t.full_bf16 ?? true} disabled />
			<div class="grid grid-cols-2 gap-2">
				<FormField label="Learning rate" type="number" fieldPath="h3_full_finetune.learning_rate" value={t.learning_rate ?? 0.000001} oninput={(e) => update('learning_rate', Number(e.target.value))} min={0} step="0.000001" />
				<FormField label="Training steps" type="number" fieldPath="h3_full_finetune.max_train_steps" value={t.max_train_steps ?? 1600} oninput={(e) => update('max_train_steps', Number(e.target.value))} min={1} />
				<FormSelect label="Learning rate schedule" fieldPath="h3_full_finetune.lr_scheduler" value={t.lr_scheduler || 'constant_with_warmup'} options={['constant', 'constant_with_warmup', 'linear', 'cosine', 'cosine_with_restarts', 'polynomial']} onchange={(e) => update('lr_scheduler', e.target.value)} />
				<FormField label="Warmup steps" type="number" fieldPath="h3_full_finetune.lr_warmup_steps" value={t.lr_warmup_steps ?? 0} oninput={(e) => update('lr_warmup_steps', Number(e.target.value))} min={0} />
				<FormField label="Gradient accumulation" type="number" fieldPath="h3_full_finetune.gradient_accumulation_steps" value={t.gradient_accumulation_steps ?? 1} oninput={(e) => update('gradient_accumulation_steps', Number(e.target.value))} min={1} />
				<FormSelect label="Timestep sampling" fieldPath="h3_full_finetune.h3_timestep_sampling" value={t.h3_timestep_sampling ?? ''} options={[{ value: '', label: 'Trainer default' }, 'uniform', 'sigmoid', 'shift', 'logsnr', 'sigma']} onchange={(e) => update('h3_timestep_sampling', e.target.value || null)} tooltip="Trainer default uses uniform for video and the resolution-aware image schedule; select uniform to use it for both." />
				<FormSelect label="Loss balance" fieldPath="h3_full_finetune.h3_loss_balance" value={t.h3_loss_balance || 'token'} options={['token', 'modality']} onchange={(e) => update('h3_loss_balance', e.target.value)} />
			</div>
			<FormField label="Adafactor arguments" fieldPath="h3_full_finetune.optimizer_args" value={t.optimizer_args || ''} oninput={(e) => update('optimizer_args', e.target.value)} tooltip="Leave blank for the H3 parser's manual-learning-rate defaults." />
			<div class="grid grid-cols-2 gap-2">
				<FormToggle label="Triton Adafactor" fieldPath="h3_full_finetune.adafactor_triton" checked={t.adafactor_triton ?? false} onchange={(e) => update('adafactor_triton', e.target.checked)} />
				<FormToggle label="APOLLO-Mini" fieldPath="h3_full_finetune.h3_apollo_mini" checked={t.h3_apollo_mini ?? false} onchange={(e) => update('h3_apollo_mini', e.target.checked)} disabled={!t.adafactor_triton && !t.h3_apollo_mini} tooltip="Requires Triton Adafactor, beta1=None and weight_decay=0." />
				<FormToggle label="Two timesteps per clip" fieldPath="h3_full_finetune.h3_multi_timestep_per_clip" checked={t.h3_multi_timestep_per_clip ?? false} onchange={(e) => update('h3_multi_timestep_per_clip', e.target.checked)} tooltip="Requires batch size 1 and accumulation 1; incompatible with immiscible noise." />
				<FormField label="Sequential draws (0 disables)" type="number" fieldPath="h3_full_finetune.h3_sequential_draws" value={t.h3_sequential_draws ?? 0} oninput={(e) => update('h3_sequential_draws', Number(e.target.value))} min={0} />
				<FormToggle label="Pack distinct clips" fieldPath="h3_full_finetune.h3_pack_clips" checked={t.h3_pack_clips ?? false} onchange={(e) => update('h3_pack_clips', e.target.checked)} tooltip="Pack distinct clips into one varlen pass; compatible with --h3_attention_cache_blocks on CUDA." />
				<FormToggle label="Block-stationary batch" fieldPath="h3_full_finetune.h3_block_stationary_batch" checked={t.h3_block_stationary_batch ?? false} onchange={(e) => update('h3_block_stationary_batch', e.target.checked)} tooltip="Run distinct batch items through one block-stationary pass; incompatible with clip packing or repeated timesteps." />
				<FormField label="Packed tokens (0 uses actual length)" type="number" fieldPath="h3_full_finetune.h3_pack_tokens" value={t.h3_pack_tokens ?? 0} oninput={(e) => update('h3_pack_tokens', Number(e.target.value))} min={0} />
				<FormToggle label="Immiscible noise" fieldPath="h3_full_finetune.h3_immiscible" checked={t.h3_immiscible ?? false} onchange={(e) => update('h3_immiscible', e.target.checked)} tooltip="Batch size 1 or 2; incompatible with two timesteps per clip." />
			</div>
		</div>
	</FormGroup>
	<FormGroup title="Attention and FFN">
		<div class="space-y-2 pt-2">
			<FormSelect label="Attention kernel" fieldPath="h3_full_finetune.h3_attention_kernel" value={t.h3_attention_kernel || 'default'} options={[{value:'default',label:'Default'},{value:'sm120_fp8_hadamard',label:'SM120 FP8 + Hadamard (recommended)'},{value:'sm120_fp8',label:'SM120 FP8'}]} onchange={(e) => update('h3_attention_kernel', e.target.value)} error={fieldError('h3_full_finetune.h3_attention_kernel')} tooltip="Default keeps the standard backend. Prefer sm120_fp8_hadamard on SM120 with SDPA and keep=none. Native SM120a PTX backward runs automatically on Linux SM120/121 with nvcc and falls back to Triton. Set H3_FP8_ATTN_NATIVE_BWD=0 to force Triton." />
			{#if t.h3_attention_kernel === 'sm120_fp8'}
				<div class="app-alert app-alert-warning" role="alert">
					<span class="app-alert-icon"></span>
					<span class="app-alert-body">Experimental sm120_fp8 without Hadamard rotation degrades convergence. Choose sm120_fp8_hadamard instead.</span>
				</div>
			{/if}
			<FormSelect label="MXFP8 attention projections" fieldPath="h3_full_finetune.h3_attention_mxfp8" value={t.h3_attention_mxfp8 || 'off'} options={['off', 'forward', 'forward_dx', 'forward_dx_tma_qkv_dw', 'forward_dx_dw']} onchange={(e) => update('h3_attention_mxfp8', e.target.value)} tooltip="Experimental; requires a supported SM120 GPU and Triton runtime." />
			<FormSelect label="Checkpoint intermediates to keep" fieldPath="h3_full_finetune.h3_checkpoint_keep" value={t.h3_checkpoint_keep || 'none'} options={['none', 'attention', 'qkv', 'adaln', 'mlp']} onchange={(e) => update('h3_checkpoint_keep', e.target.value)} />
			<FormToggle label="Quartet-II NVFP4 FFN" fieldPath="h3_full_finetune.h3_quartet2_ffn" checked={t.h3_quartet2_ffn ?? false} onchange={(e) => update('h3_quartet2_ffn', e.target.checked)} tooltip="Lossy native NVFP4 for BF16 full training. On SM120 try Quartet-II attention, an MXFP8 tail, sm120_fp8_hadamard and Triton Adafactor. Disable linear caching." />
			<FormToggle label="Quartet-II NVFP4 attention" fieldPath="h3_full_finetune.h3_quartet2_attention" checked={t.h3_quartet2_attention ?? false} onchange={(e) => update('h3_quartet2_attention', e.target.checked)} disabled={!t.h3_quartet2_ffn && !t.h3_quartet2_attention} error={fieldError('h3_full_finetune.h3_quartet2_attention')} tooltip="Extend Quartet-II FFN to QKV and output projections. Keep none or attention, disable BF16 TMA dW and set a positive MXFP8 tail for explicit MXFP8 modes." />
			<div class="grid grid-cols-2 gap-2">
				<FormSelect label="Quartet backward" fieldPath="h3_full_finetune.h3_quartet2_backward" value={t.h3_quartet2_backward || 'nvfp4'} options={['nvfp4']} onchange={(e) => update('h3_quartet2_backward', e.target.value)} disabled={!t.h3_quartet2_ffn} />
				<FormField label="Quartet MXFP8 blocks before BF16 tail" type="number" fieldPath="h3_full_finetune.h3_quartet2_mxfp8_tail" value={t.h3_quartet2_mxfp8_tail ?? 0} oninput={(e) => update('h3_quartet2_mxfp8_tail', Number(e.target.value))} min={0} max={49} disabled={!t.h3_quartet2_ffn && !t.h3_quartet2_mxfp8_tail} error={fieldError('h3_full_finetune.h3_quartet2_mxfp8_tail')} tooltip="Both tails together must leave at least one NVFP4 block. With Quartet-II attention, forward_dx_dw enables MXFP8 weight gradients for FFN and QKV/output projections." />
				<FormField label="Quartet BF16 tail blocks" type="number" fieldPath="h3_full_finetune.h3_quartet2_bf16_tail" value={t.h3_quartet2_bf16_tail ?? 0} oninput={(e) => update('h3_quartet2_bf16_tail', Number(e.target.value))} min={0} max={49} disabled={!t.h3_quartet2_ffn && !t.h3_quartet2_bf16_tail} />
			</div>
		</div>
	</FormGroup>
	<FormGroup title="Trainable block swapping">
		<div class="space-y-2 pt-2">
			<div class="grid grid-cols-2 gap-2">
				<FormField label="Blocks to swap" type="number" fieldPath="h3_full_finetune.blocks_to_swap" value={t.blocks_to_swap ?? 0} oninput={(e) => update('blocks_to_swap', Number(e.target.value))} min={0} max={49} />
				<FormField label="Ring slots" type="number" fieldPath="h3_full_finetune.block_swap_ring_size" value={t.block_swap_ring_size ?? 2} oninput={(e) => update('block_swap_ring_size', Number(e.target.value))} min={1} />
				<FormToggle label="Pinned memory" fieldPath="h3_full_finetune.use_pinned_memory_for_block_swap" checked={t.use_pinned_memory_for_block_swap ?? false} onchange={(e) => update('use_pinned_memory_for_block_swap', e.target.checked)} />
				<FormToggle label="Trainable ring" fieldPath="h3_full_finetune.block_swap_trainable_ring" checked={t.block_swap_trainable_ring ?? false} onchange={(e) => update('block_swap_trainable_ring', e.target.checked)} tooltip="Requires swapped blocks and pinned memory." />
				<FormToggle label="Defer ring writeback" fieldPath="h3_full_finetune.h3_defer_ring_writeback" checked={t.h3_defer_ring_writeback ?? false} onchange={(e) => update('h3_defer_ring_writeback', e.target.checked)} disabled={!t.block_swap_trainable_ring && !t.h3_defer_ring_writeback} tooltip="Delay the last block writeback until the next traversal. Requires the trainable ring." />
				<FormToggle label="Split trainable ring" fieldPath="h3_full_finetune.h3_split_trainable_ring" checked={t.h3_split_trainable_ring ?? false} onchange={(e) => update('h3_split_trainable_ring', e.target.checked)} tooltip="Requires a three-slot trainable ring." />
				<FormField label="Pinned pool blocks" type="number" fieldPath="h3_full_finetune.block_swap_pin_pool_blocks" value={t.block_swap_pin_pool_blocks ?? 1} oninput={(e) => update('block_swap_pin_pool_blocks', Number(e.target.value))} min={1} />
				<FormField label="Short batch swap count" type="number" fieldPath="h3_full_finetune.h3_short_batch_swap" value={t.h3_short_batch_swap ?? 0} oninput={(e) => update('h3_short_batch_swap', Number(e.target.value))} min={0} tooltip="0 disables. Reduce PCIe traffic at the cost of VRAM. Requires a trainable ring, fewer swapped blocks, all blocks checkpointed and one microbatch per step." />
				<FormField label="Short batch max latent frames" type="number" fieldPath="h3_full_finetune.h3_short_batch_max_latent_frames" value={t.h3_short_batch_max_latent_frames ?? 0} oninput={(e) => update('h3_short_batch_max_latent_frames', Number(e.target.value))} min={0} />
			</div>
		</div>
	</FormGroup>
	<FormGroup title="Dense FFT Memory &amp; Kernel Optimizations">
		<div class="space-y-2 pt-2">
			<FormField label="Linear cache blocks" type="number" fieldPath="h3_full_finetune.h3_linear_cache_blocks" value={t.h3_linear_cache_blocks ?? 0} oninput={(e) => update('h3_linear_cache_blocks', Number(e.target.value))} error={fieldError('h3_full_finetune.h3_linear_cache_blocks')} min={0} max={50} tooltip="Skip replay GEMMs using pinned RAM (0 off). Requires gradient checkpointing with keep=none. No CPU offload, fullgraph, chunking, Quartet-II or fused BF16 LoRA." />
			<FormSelect label="Linear cache dtype" fieldPath="h3_full_finetune.h3_linear_cache_dtype" value={t.h3_linear_cache_dtype ?? 'bf16'} options={['bf16', 'fp8']} onchange={(e) => update('h3_linear_cache_dtype', e.target.value)} disabled={!t.h3_linear_cache_blocks && t.h3_linear_cache_dtype !== 'fp8'} error={fieldError('h3_full_finetune.h3_linear_cache_dtype')} tooltip="Enable linear cache blocks first. BF16 is lossless by default. FP8 trades precision for lower host RAM and PCIe traffic." />
			<FormSelect label="Cached projections" fieldPath="h3_full_finetune.h3_linear_cache_mode" value={t.h3_linear_cache_mode ?? 'ffn_out'} onchange={(e) => update('h3_linear_cache_mode', e.target.value)} error={fieldError('h3_full_finetune.h3_linear_cache_mode')} options={['out_fc2', 'fc1', 'ffn_out', 'all']} />
			<FormField label="Cache RAM limit (GiB)" type="number" fieldPath="h3_full_finetune.h3_linear_cache_max_ram_gib" value={t.h3_linear_cache_max_ram_gib ?? 0} oninput={(e) => update('h3_linear_cache_max_ram_gib', Number(e.target.value))} error={fieldError('h3_full_finetune.h3_linear_cache_max_ram_gib')} min={0} step="0.5" />
			<p class="text-xs" style="color: var(--text-muted);">A positive RAM limit requires at least one cached block. MXFP8 requires fc1. Linear caching excludes Quartet-II, CPU offload, fullgraph and chunked SwiGLU.</p>
			<FormToggle label="BF16 TMA weight gradients" fieldPath="h3_full_finetune.h3_bf16_tma_dw" checked={t.h3_bf16_tma_dw ?? false} onchange={(e) => update('h3_bf16_tma_dw', e.target.checked)} error={fieldError('h3_full_finetune.h3_bf16_tma_dw')} />
			<p class="text-xs" style="color: var(--text-muted);">Requires SM120 CUDA and Triton TensorDescriptor.from_tensor. Set checkpoint_keep to none or attention. Disable fullgraph when compiling.</p>
		</div>
	</FormGroup>
	<FormGroup title="Parameter Freezing (Advanced)" collapsed={true}>
		<div class="space-y-2 pt-2">
			<FormField label="Frozen blocks" fieldPath="h3_full_finetune.h3_freeze_blocks" value={t.h3_freeze_blocks ?? ''} oninput={(e) => update('h3_freeze_blocks', e.target.value)} error={fieldError('h3_full_finetune.h3_freeze_blocks')} placeholder="0-19,45" />
			<label class="block text-xs">Frozen parameter patterns
				<textarea aria-label="Freeze parameters" class="w-full mt-1 p-2 rounded" rows="4" style="background: var(--bg-input); color: var(--text-primary); border: 1px solid var(--border);" value={t.h3_freeze_params ?? ''} oninput={(e) => update('h3_freeze_params', e.target.value)} placeholder="One regex per line"></textarea>
			</label>
			{#if fieldError('h3_full_finetune.h3_freeze_params')}
				<div class="app-field-error">{fieldError('h3_full_finetune.h3_freeze_params')}</div>
			{/if}
			<p class="text-xs" style="color: var(--text-muted);">Leave both fields empty to train all parameters. Blank lines are ignored. Freezing is incompatible with Quartet-II.</p>
		</div>
	</FormGroup>
	<FormGroup title="Output and resume">
		<div class="space-y-2 pt-2">
			<PathInput label="Output directory" fieldPath="h3_full_finetune.output_dir" value={t.output_dir || ''} oninput={(e) => update('output_dir', e.target.value)} />
			<FormField label="Output name" fieldPath="h3_full_finetune.output_name" value={t.output_name || ''} oninput={(e) => update('output_name', e.target.value)} />
			<FormField label="Save every N steps" type="number" fieldPath="h3_full_finetune.save_every_n_steps" value={t.save_every_n_steps ?? ''} oninput={(e) => update('save_every_n_steps', optionalNumber(e.target.value))} min={1} />
			<PathInput label="Resume state" fieldPath="h3_full_finetune.resume" value={t.resume || ''} oninput={(e) => update('resume', e.target.value)} />
			<div class="grid grid-cols-2 gap-2">
				<FormToggle label="Memory-efficient save" fieldPath="h3_full_finetune.mem_eff_save" checked={t.mem_eff_save ?? true} onchange={(e) => update('mem_eff_save', e.target.checked)} />
				<FormToggle label="Skip final save" fieldPath="h3_full_finetune.skip_final_save" checked={t.skip_final_save ?? false} onchange={(e) => update('skip_final_save', e.target.checked)} tooltip="Skip final checkpoint and state; periodic saves are unaffected." />
				<FormToggle label="Save training state" fieldPath="h3_full_finetune.save_state" checked={t.save_state ?? false} onchange={(e) => update('save_state', e.target.checked)} />
				<FormToggle label="Auto-resume" fieldPath="h3_full_finetune.autoresume" checked={t.autoresume ?? false} onchange={(e) => update('autoresume', e.target.checked)} />
				<FormToggle label="Resume from Hugging Face" fieldPath="h3_full_finetune.resume_from_huggingface" checked={t.resume_from_huggingface ?? false} onchange={(e) => update('resume_from_huggingface', e.target.checked)} error={fieldError('h3_full_finetune.resume_from_huggingface')} />
			</div>
		</div>
	</FormGroup>
	<FormGroup title="Sampling and validation">
		<div class="space-y-2 pt-2">
			<FormField label="Sample VAE device (cpu or cuda:1)" fieldPath="h3_full_finetune.h3_async_sample_vae_device" value={t.h3_async_sample_vae_device || ''} oninput={(e) => update('h3_async_sample_vae_device', e.target.value)} />
			<PathInput label="Sample VAE queue directory" fieldPath="h3_full_finetune.h3_sample_vae_queue_dir" value={t.h3_sample_vae_queue_dir || ''} oninput={(e) => update('h3_sample_vae_queue_dir', e.target.value)} />
			<PathInput label="Sampling prompts file" fieldPath="h3_full_finetune.sample_prompts" value={t.sample_prompts || ''} oninput={(e) => update('sample_prompts', e.target.value)} showFiles tooltip="Ref2VA and Ref2VA Omni prompts need at least one --ref image." />
			<FormField label="Sample every N steps" type="number" fieldPath="h3_full_finetune.sample_every_n_steps" value={t.sample_every_n_steps ?? ''} oninput={(e) => update('sample_every_n_steps', optionalNumber(e.target.value))} min={1} />
			<PathInput label="Validation dataset config" fieldPath="h3_full_finetune.validation_dataset_config" value={t.validation_dataset_config || ''} oninput={(e) => update('validation_dataset_config', e.target.value)} showFiles tooltip="Blank uses validation datasets from the Dataset page." />
			<FormToggle label="Validate at start" fieldPath="h3_full_finetune.validate_at_start" checked={t.validate_at_start ?? false} onchange={(e) => update('validate_at_start', e.target.checked)} />
			<FormField label="Validate every N steps" type="number" fieldPath="h3_full_finetune.validate_every_n_steps" value={t.validate_every_n_steps ?? ''} oninput={(e) => update('validate_every_n_steps', optionalNumber(e.target.value))} min={1} />
		</div>
	</FormGroup>
	<FormGroup title="Advanced dense H3 options">
		<div class="space-y-2 pt-2">
			<FormField label="Supported options" fieldPath="h3_full_finetune.h3_advanced_options" value={t.h3_advanced_options || ''} oninput={(e) => update('h3_advanced_options', e.target.value)} placeholder="--h3_reference_route qwen_image_only" tooltip="Only the exact options listed below are accepted. Values and combinations are checked before launch." />
			<p class="text-xs" style="color: var(--text-muted);">Enter exact flag names and values. Caption and visual limits must match the text cache; set them here when needed. These options cannot change the dataset, trainer, optimizer hooks, or dense training mode.</p>
			<details class="text-xs" style="color: var(--text-secondary);">
				<summary>Show supported option names</summary>
				<p class="mt-2 break-words"><strong>Conditioning:</strong> <code>--h3_reference_route --h3_reference_video_stride_rope --h3_max_caption_tokens --h3_text_visual_max_pixels --h3_text_visual_max_tokens --h3_target_noise_coupling --h3_loss_mask_normalization --h3_video_loss_weight --h3_audio_loss_weight --h3_mask_mode --h3_mask_audio --h3_mask_probability --h3_mask_min_fraction --h3_mask_max_fraction --h3_observed_modality --h3_image_timestep_sampling --h3_image_flow_shift --h3_shift_video --h3_shift_audio --h3_sigma_sqrt_max_weight --h3_caption_dropout_rate</code></p>
				<p class="mt-2 break-words"><strong>Memory:</strong> <code>--h3_gradient_checkpointing_blocks --h3_gradient_checkpointing_swapped --gradient_checkpointing_cpu_offload --h3_gradient_checkpointing_cpu_offload_pin_memory --h3_reusable_activation_offload --h3_activation_offload_growth_mib --gradient_checkpointing_cpu_offload_dtype --h3_attention_cache_blocks</code></p>
				<p class="mt-2 break-words"><strong>Preview and validation:</strong> <code>--h3_sample_keep_dit_resident --h3_profile_steps --h3_validation_field_probe --h3_validation_std --validation_seed --max_validation_items --validation_timestep_bins --validation_min_timestep --validation_max_timestep</code></p>
				<p class="mt-2 break-words"><strong>Sampling and diagnostics:</strong> <code>--h3_train_sigma_bins --h3_log_step_telemetry --no_h3_nan_guard --h3_timestep_focus_min --h3_timestep_focus_max --h3_timestep_focus_probability --h3_batched_microbatch --h3_measured_variance_weighting --h3_measured_variance_weight_max</code></p>
				<p class="mt-2 break-words"><strong>Fused operations:</strong> <code>--h3_fused_qk_norm_rope --no_h3_fused_qk_norm_rope --h3_fused_indexed_adaln --no_h3_fused_indexed_adaln --h3_fused_elementwise --h3_fused_trainable_adaln</code></p>
				<p class="mt-2 break-words"><strong>Dense kernels and resume:</strong> <code>--h3_fused_swiglu --no_h3_fused_swiglu --h3_swiglu_chunk_rows --h3_compile_attention --compile --compile_mode --compile_dynamic --compile_fullgraph --compile_cache_size_limit --compile_auto_cache_size_limit --compile_fallback_to_eager --h3_attn_auto_dispatch --h3_attn_autotune --h3_varlen_padding --h3_adaln_rank --resume_as_new_shard</code></p>
			</details>
		</div>
	</FormGroup>
</div>
