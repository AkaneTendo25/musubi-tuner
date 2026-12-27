<script>
	import { adapterRows, editMultiplier, pixelBudget } from '$lib/utils/h3Inference.js';
	import FieldResetButton from '$lib/components/FieldResetButton.svelte';
	import FormField from '$lib/components/FormField.svelte';
	import FormSelect from '$lib/components/FormSelect.svelte';
	import FormToggle from '$lib/components/FormToggle.svelte';
	import FormGroup from '$lib/components/FormGroup.svelte';
	import PathInput from '$lib/components/PathInput.svelte';
	import CheckpointInput from '$lib/components/CheckpointInput.svelte';
	import ModelPathStatus from '$lib/components/ModelPathStatus.svelte';
	import ProcessConsole from '$lib/components/ProcessConsole.svelte';
	import ProcessControls from '$lib/components/ProcessControls.svelte';
	import CommandPanel from '$lib/components/CommandPanel.svelte';
	import { defaultModelDir, describeExactModelScan, effectiveGemmaRoot, effectiveGemmaSafetensors, effectiveLtx2Checkpoint } from '$lib/utils/modelPaths.js';
	import { getModelDownloadPresets, checkPathExists, scanCheckpointsWithProgress, cancelCheckpointScan, formatCheckpointScanStatus, modelDownloadTooltip } from '$lib/utils/modelDownloads.js';
	import { cancelSharedModelDownload, modelDownloadState, resumeModelDownloadPolling, startSharedModelDownload } from '$lib/stores/modelDownloads.js';
	import { projectConfig, projectLoaded, updateSection, saveProjectNow } from '$lib/stores/project.js';
	import { processStatuses, processLogs, startProcess, stopProcess, preloadLogsIfActive, startLogPolling } from '$lib/stores/processes.js';
	import { advancedMode } from '$lib/stores/uiMode.js';
	import { onMount } from 'svelte';

	let cwd = $state('');
	let downloadPresets = $state({});
	let ltxDownloadExists = $state(false);
	let gemmaDownloadExists = $state(false);
	let gemmaSafetensorsExists = $state(false);
	let foundLtxPath = $state('');
	let foundGemmaPath = $state('');
	let foundGemmaSafetensorsPath = $state('');
	let scanningLtx = $state(false);
	let scanningGemma = $state(false);
	let scanningGemmaSafetensors = $state(false);
	let ltxScanMessage = $state('');
	let ltxScanTone = $state('muted');
	let gemmaScanMessage = $state('');
	let gemmaScanTone = $state('muted');
	let gemmaSafetensorsScanMessage = $state('');
	let gemmaSafetensorsScanTone = $state('muted');
	let ltxScanJobId = $state('');
	let gemmaScanJobId = $state('');
	let gemmaSafetensorsScanJobId = $state('');

	onMount(() => {
		fetch('/api/fs/cwd').then((res) => res.ok ? res.json() : null).then((data) => { cwd = data?.cwd || ''; }).catch(() => {});
		getModelDownloadPresets().then((presets) => { downloadPresets = presets; }).catch(() => {});
		resumeModelDownloadPolling();
		preloadLogsIfActive('inference');
		const logInterval = startLogPolling('inference', 1000);
		return () => {
			clearInterval(logInterval);
			if (ltxScanJobId) cancelCheckpointScan(ltxScanJobId).catch(() => {});
			if (gemmaScanJobId) cancelCheckpointScan(gemmaScanJobId).catch(() => {});
			if (gemmaSafetensorsScanJobId) cancelCheckpointScan(gemmaSafetensorsScanJobId).catch(() => {});
		};
	});

	function update(key, value) { updateSection('inference', key, value); }
	function updateTextQuantization(value) {
		if (value !== 'inherit') update('h3_text_encoder_quantization', value);
		update('h3_text_encoder_quantization_inherit', value === 'inherit');
	}
	function updateH3ReferenceShortEdge(value) {
		updateSection('caching', 'h3_reference_image_short_edge', value);
		updateSection('training', 'reference_image_short_edge', value);
		updateSection('inference', 'h3_reference_image_short_edge', value);
	}
	function updateH3ReferenceVideoSizing(key, value) {
		updateSection('caching', `h3_reference_video_${key}`, value);
		updateSection('training', `reference_video_${key}`, value);
		updateSection('inference', `h3_reference_video_${key}`, value);
	}
	function updateH3ReferenceVideoStride(value) {
		updateSection('training', 'h3_reference_video_stride_rope', value);
		updateSection('inference', 'h3_reference_video_stride_rope', value);
	}

	let s = $derived($projectConfig?.inference || {});
	let adapters = $derived(adapterRows(s.lora_weight, s.lora_multiplier));

	function updateSampler(sampler) {
		update('h3_sampler', sampler || null);
		if (sampler !== 'sde' && s.h3_sde_eta != null) update('h3_sde_eta', null);
		if (sampler !== 'res_2s' && s.h3_res_c2 != null) update('h3_res_c2', null);
	}

	let textQuantInherit = $derived(s.h3_text_encoder_quantization_inherit ?? ((s.h3_text_encoder_quantization || 'none') === 'none'));
	let textStreamInherit = $derived(s.h3_text_encoder_blocks_to_stream_inherit ?? ((s.h3_text_encoder_blocks_to_stream ?? 0) === 0));
	let effectiveTextQuant = $derived(textQuantInherit ? ($projectConfig?.caching?.h3_text_encoder_quantization || 'none') : s.h3_text_encoder_quantization);
	let inheritedScaledMm = $derived(Boolean($projectConfig?.caching?.h3_nvfp4_scaled_mm) && (s.h3_text_encoder_quantization_inherit == null || textQuantInherit || effectiveTextQuant === 'nvfp4_awq'));
	let inferenceStatus = $derived($processStatuses.inference || { state: 'idle', exit_code: null });
	let inferenceLogs = $derived($processLogs.inference || []);
	let modelDir = $derived(defaultModelDir(cwd, $projectConfig));
	let resolvedLtx = $derived(effectiveLtx2Checkpoint(cwd, $projectConfig, s.ltx2_checkpoint || ''));
	let activeGemmaSafetensors = $derived(effectiveGemmaSafetensors($projectConfig, s.gemma_safetensors || '', s.gemma_root || ''));
	let gemmaRootDisabled = $derived(Boolean(s.gemma_safetensors));
	let resolvedGemma = $derived(effectiveGemmaRoot(cwd, $projectConfig, s.gemma_root || '', s.gemma_safetensors || ''));
	let scanTargetGemmaRoot = $derived(effectiveGemmaRoot(cwd, $projectConfig, s.gemma_root || '', ''));
	let downloadState = $derived($modelDownloadState.state || '');
	let modelStatus = $derived($modelDownloadState.message || '');
	let modelStatusTone = $derived($modelDownloadState.tone || 'muted');
	let hasActiveDownload = $derived(Boolean($modelDownloadState.jobId) && ['queued', 'running', 'cancelling'].includes(downloadState));

	function relatedScanTargets() {
		return {
			ltx2: resolvedLtx,
			gemma: scanTargetGemmaRoot,
			gemma_safetensors: activeGemmaSafetensors
		};
	}

	$effect(() => {
		const path = resolvedLtx;
		foundLtxPath = '';
		ltxScanMessage = '';
		let cancelled = false;
		checkPathExists(path).then((exists) => { if (!cancelled) ltxDownloadExists = exists; }).catch(() => { if (!cancelled) ltxDownloadExists = false; });
		return () => { cancelled = true; };
	});

	$effect(() => {
		const path = resolvedGemma;
		foundGemmaPath = '';
		gemmaScanMessage = '';
		let cancelled = false;
		checkPathExists(path).then((exists) => { if (!cancelled) gemmaDownloadExists = exists; }).catch(() => { if (!cancelled) gemmaDownloadExists = false; });
		return () => { cancelled = true; };
	});

	$effect(() => {
		const path = activeGemmaSafetensors;
		foundGemmaSafetensorsPath = '';
		gemmaSafetensorsScanMessage = '';
		if (!path) {
			gemmaSafetensorsExists = false;
			return;
		}
		let cancelled = false;
		checkPathExists(path).then((exists) => { if (!cancelled) gemmaSafetensorsExists = exists; }).catch(() => { if (!cancelled) gemmaSafetensorsExists = false; });
		return () => { cancelled = true; };
	});

	async function scanLtx() {
		if (scanningLtx) return;
		if (!cwd) {
			ltxScanMessage = 'Working directory not loaded yet';
			ltxScanTone = 'danger';
			return;
		}
		scanningLtx = true;
		foundLtxPath = '';
		ltxScanMessage = '';
		try {
			const status = await scanCheckpointsWithProgress('ltx2', modelDir, resolvedLtx, (scanStatus) => {
				ltxScanJobId = scanStatus.job_id || ltxScanJobId;
				ltxScanMessage = formatCheckpointScanStatus(scanStatus);
				ltxScanTone = scanStatus.state === 'failed' ? 'danger' : 'muted';
			}, relatedScanTargets());
			if (status.state === 'completed') {
				const result = describeExactModelScan(status.results || [], resolvedLtx);
				foundLtxPath = result.match;
				ltxScanMessage = result.message;
				ltxScanTone = result.tone;
			}
		} catch (e) {
			foundLtxPath = '';
			ltxScanMessage = e?.message || 'Scan failed';
			ltxScanTone = 'danger';
		} finally {
			scanningLtx = false;
			ltxScanJobId = '';
		}
	}

	async function scanGemma() {
		if (scanningGemma) return;
		if (!cwd) {
			gemmaScanMessage = 'Working directory not loaded yet';
			gemmaScanTone = 'danger';
			return;
		}
		scanningGemma = true;
		foundGemmaPath = '';
		gemmaScanMessage = '';
		try {
			const status = await scanCheckpointsWithProgress('gemma', modelDir, scanTargetGemmaRoot, (scanStatus) => {
				gemmaScanJobId = scanStatus.job_id || gemmaScanJobId;
				gemmaScanMessage = formatCheckpointScanStatus(scanStatus);
				gemmaScanTone = scanStatus.state === 'failed' ? 'danger' : 'muted';
			}, relatedScanTargets());
			if (status.state === 'completed') {
				const result = describeExactModelScan(status.results || [], scanTargetGemmaRoot);
				foundGemmaPath = result.match;
				gemmaScanMessage = result.message;
				gemmaScanTone = result.tone;
			}
		} catch (e) {
			foundGemmaPath = '';
			gemmaScanMessage = e?.message || 'Scan failed';
			gemmaScanTone = 'danger';
		} finally {
			scanningGemma = false;
			gemmaScanJobId = '';
		}
	}

	async function scanGemmaSafetensors() {
		if (scanningGemmaSafetensors) return;
		if (!activeGemmaSafetensors) {
			gemmaSafetensorsScanMessage = 'Set Gemma Safetensors path first';
			gemmaSafetensorsScanTone = 'danger';
			return;
		}
		scanningGemmaSafetensors = true;
		foundGemmaSafetensorsPath = '';
		gemmaSafetensorsScanMessage = '';
		try {
			const status = await scanCheckpointsWithProgress('gemma_safetensors', modelDir, activeGemmaSafetensors, (scanStatus) => {
				gemmaSafetensorsScanJobId = scanStatus.job_id || gemmaSafetensorsScanJobId;
				gemmaSafetensorsScanMessage = formatCheckpointScanStatus(scanStatus);
				gemmaSafetensorsScanTone = scanStatus.state === 'failed' ? 'danger' : 'muted';
			}, relatedScanTargets());
			if (status.state === 'completed') {
				const result = describeExactModelScan(status.results || [], activeGemmaSafetensors);
				foundGemmaSafetensorsPath = result.match;
				gemmaSafetensorsScanMessage = result.message;
				gemmaSafetensorsScanTone = result.tone;
			}
		} catch (e) {
			foundGemmaSafetensorsPath = '';
			gemmaSafetensorsScanMessage = e?.message || 'Scan failed';
			gemmaSafetensorsScanTone = 'danger';
		} finally {
			scanningGemmaSafetensors = false;
			gemmaSafetensorsScanJobId = '';
		}
	}

	async function stopLtxScan() {
		if (!ltxScanJobId) return;
		try {
			const status = await cancelCheckpointScan(ltxScanJobId);
			ltxScanMessage = formatCheckpointScanStatus(status);
		} catch (e) {
			ltxScanMessage = e?.message || 'Cancel failed';
			ltxScanTone = 'danger';
		}
	}

	async function stopGemmaScan() {
		if (!gemmaScanJobId) return;
		try {
			const status = await cancelCheckpointScan(gemmaScanJobId);
			gemmaScanMessage = formatCheckpointScanStatus(status);
		} catch (e) {
			gemmaScanMessage = e?.message || 'Cancel failed';
			gemmaScanTone = 'danger';
		}
	}

	async function stopGemmaSafetensorsScan() {
		if (!gemmaSafetensorsScanJobId) return;
		try {
			const status = await cancelCheckpointScan(gemmaSafetensorsScanJobId);
			gemmaSafetensorsScanMessage = formatCheckpointScanStatus(status);
		} catch (e) {
			gemmaSafetensorsScanMessage = e?.message || 'Cancel failed';
			gemmaSafetensorsScanTone = 'danger';
		}
	}

	async function downloadModel(preset) {
		if (hasActiveDownload) return;
		const targetPath = preset === 'ltxav' ? resolvedLtx : resolvedGemma;
		if (!targetPath) return;
		projectConfig.update((config) => config ? { ...config, model_dir: modelDir } : config);
		await saveProjectNow();
		await startSharedModelDownload({ preset, targetPath, modelDir, section: 'inference' });
	}

	async function stopDownload() {
		await cancelSharedModelDownload();
	}
</script>

{#if !$projectLoaded}
	<div class="text-center py-16" style="color: var(--text-muted);">
		<p>No project loaded. Go to <a href="/" style="color: var(--accent);">Project</a> to create or load one.</p>
	</div>
{:else}
	<div class="space-y-4">
		<!-- Two-column layout -->
		<div class="grid grid-cols-1 xl:grid-cols-2 gap-4">
			<!-- Left column -->
			<div class="space-y-3">
				<FormGroup title="Model">
					<div class="space-y-2 pt-2">

						{#if s.model_type === 'minimax_h3'}
							<PathInput fieldPath="inference.h3_model" value={s.h3_model || ''} oninput={(e) => update('h3_model', e.target.value)} showFiles tooltip="MiniMax H3 model checkpoint" />
							<PathInput fieldPath="inference.h3_text_encoder" value={s.h3_text_encoder || ''} oninput={(e) => update('h3_text_encoder', e.target.value)} showFiles inheritFromCache={$projectConfig.caching?.h3_text_encoder || 'Not configured'} tooltip="H3 Qwen3-VL text encoder; blank reuses the Caching page value" />
							<PathInput fieldPath="inference.h3_tokenizer" value={s.h3_tokenizer || ''} oninput={(e) => update('h3_tokenizer', e.target.value)} showFiles inheritFromCache={$projectConfig.caching?.h3_tokenizer || 'Bundled tokenizer'} tooltip="Optional H3 tokenizer/processor directory; blank uses the Caching value or bundled metadata." />
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.h3_video_vae" value={s.h3_video_vae || ''} oninput={(e) => update('h3_video_vae', e.target.value)} showFiles inheritFromCache={$projectConfig.caching?.h3_video_vae || 'Not configured'} tooltip="H3 video VAE; blank reuses the Caching page value" />
								<PathInput fieldPath="inference.h3_audio_vae" value={s.h3_audio_vae || ''} oninput={(e) => update('h3_audio_vae', e.target.value)} showFiles inheritFromCache={$projectConfig.caching?.h3_audio_vae || 'Not configured'} tooltip="H3 audio VAE; blank reuses the Caching page value" />
							</div>
							<FormSelect label="Text encoder quantization" value={textQuantInherit ? 'inherit' : s.h3_text_encoder_quantization} options={[{ value: 'inherit', label: 'From Caching' }, { value: 'none', label: 'Qwen3-VL BF16' }, { value: 'int8', label: 'Qwen3-VL INT8' }, { value: 'nf4', label: 'Qwen3-VL NF4' }, { value: 'nvfp4', label: 'Qwen3-VL NVFP4 W4A16 · on the fly' }, { value: 'nvfp4_awq', label: 'Qwen3-VL NVFP4/AWQ · pre-quantized' }]} onchange={(e) => updateTextQuantization(e.target.value)} tooltip="Choose whether to reuse the Caching setting or override it for inference." />
							{#if textQuantInherit || textStreamInherit}
								<p class="text-sm break-words">
									<span class="cache-badge">From Caching</span>
									{#if textQuantInherit}Quantization · {effectiveTextQuant}{/if}
									{#if textStreamInherit} · Stream {$projectConfig.caching?.h3_text_encoder_blocks_to_stream ?? 0} blocks{/if}
								</p>
							{/if}
							<div class="grid grid-cols-2 gap-2">
								<FormSelect label="Text block streaming" value={textStreamInherit ? 'inherit' : 'override'} options={[{ value: 'inherit', label: 'From Caching' }, { value: 'override', label: 'Set for inference' }]} onchange={(e) => update('h3_text_encoder_blocks_to_stream_inherit', e.target.value === 'inherit')} tooltip="Reuse the Caching setting or set a separate stream count for inference." />
								<FormField label="Text blocks to stream" type="number" fieldPath="inference.h3_text_encoder_blocks_to_stream" value={s.h3_text_encoder_blocks_to_stream ?? 0} oninput={(e) => update('h3_text_encoder_blocks_to_stream', Number(e.target.value))} min={0} max={50} disabled={textStreamInherit} tooltip="Stream this many Qwen3-VL blocks from CPU during prompt encoding. 0 keeps them resident." />
								<FormToggle label="NVFP4 scaled GEMM" fieldPath="inference.h3_nvfp4_scaled_mm" checked={Boolean(s.h3_nvfp4_scaled_mm || inheritedScaledMm)} onchange={(e) => update('h3_nvfp4_scaled_mm', e.target.checked)} disabled={!s.h3_nvfp4_scaled_mm && (inheritedScaledMm || effectiveTextQuant !== 'nvfp4_awq')} tooltip={inheritedScaledMm ? 'Enabled by the Caching setting; change it there.' : 'Use scaled NVFP4 matrix multiplication for a compatible NVFP4/AWQ text encoder.'} />
								<FormField label="Visual max pixels" type="number" fieldPath="inference.h3_text_visual_max_pixels" value={s.h3_text_visual_max_pixels ?? ''} oninput={(e) => update('h3_text_visual_max_pixels', pixelBudget(e.target.value))} min={0} step={1} placeholder="Inherit from caching" tooltip="Blank inherits the caching budget. Enter 0 for uncapped or a positive pixel limit." />
								<FormField label="Visual max tokens" type="number" fieldPath="inference.h3_text_visual_max_tokens" value={s.h3_text_visual_max_tokens ?? ''} oninput={(e) => update('h3_text_visual_max_tokens', pixelBudget(e.target.value))} min={0} step={1} placeholder="Inherit from caching" tooltip="Blank inherits the caching budget. Enter 0 for uncapped or a positive token limit." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormToggle label="One-frame image" fieldPath="inference.h3_one_frame" checked={s.h3_one_frame ?? false} onchange={(e) => update('h3_one_frame', e.target.checked)} tooltip="Generate one image as a PNG. Three or more timed controls are experimental." />
								<FormField type="number" fieldPath="inference.h3_duration" value={s.h3_duration ?? 5} oninput={(e) => update('h3_duration', Number(e.target.value || 5))} min={5} max={15} disabled={s.h3_one_frame || s.h3_frame_count != null} tooltip="Video duration in seconds (5-15), used when frame count is blank." />
								<FormField label="Frame count" type="number" fieldPath="inference.h3_frame_count" value={s.h3_one_frame ? 1 : s.h3_frame_count ?? ''} oninput={(e) => update('h3_frame_count', e.target.value === '' ? null : Number(e.target.value))} min={1} placeholder="From duration" disabled={s.h3_one_frame} tooltip="Optional explicit frame count: 1 or 5 plus a multiple of 17. Overrides duration." />
										<FormSelect label="Conditioned image mode" fieldPath="inference.h3_image_mode" value={s.h3_image_mode || 'none'} options={['none', 'first', 'first_last']} onchange={(e) => update('h3_image_mode', e.target.value)} tooltip="Legacy image mode; use first or first and last frame controls. Cannot be combined with native one-frame mode." />
									<FormField label="Image frame count" type="number" fieldPath="inference.h3_image_frame_count" value={s.h3_image_frame_count ?? 5} oninput={(e) => update('h3_image_frame_count', Number(e.target.value))} min={5} disabled={s.h3_image_mode === 'none'} tooltip="Must be 5 plus a multiple of 17." />
									<FormField label="Select image frame" type="number" fieldPath="inference.h3_select_frame" value={s.h3_select_frame ?? 0} oninput={(e) => update('h3_select_frame', Number(e.target.value))} min={0} disabled={s.h3_image_mode === 'none'} tooltip="Zero-based generated frame to save." />
								{#if s.h3_one_frame}
									<p class="col-span-full text-xs" style="color: var(--text-muted);">One-frame mode sets frame_count=1. Use condition images or first/last images, never both. Supply one control index per condition image. Timed FL2VA controls cannot be combined with Ref2VA references. Non-default reference routes require image conditions. Remove keyframes and guides.</p>
									<FormField label="Frame positions" fieldPath="inference.h3_one_frame_options" value={s.h3_one_frame_options || ''} oninput={(e) => update('h3_one_frame_options', e.target.value)} placeholder="target_index=24,control_index=0;48;96" tooltip="Positions in 24 fps pixel frames. Supply one control index per image, in list order." />
									<label class="block text-xs">Condition images, one path per line
										<textarea aria-label="Condition images" class="w-full mt-1 p-2 rounded" rows="3" style="background: var(--bg-elevated); color: var(--text-primary); border: 1px solid var(--border-subtle);" value={s.h3_condition_images || ''} oninput={(e) => update('h3_condition_images', e.target.value)} placeholder="/images/first.png&#10;/images/middle.png&#10;/images/last.png"></textarea>
									</label>
								{/if}
								<FormSelect fieldPath="inference.h3_ratio" value={s.h3_ratio || '16:9'} options={['adaptive', '21:9', '16:9', '4:3', '1:1', '3:4', '9:16']} onchange={(e) => update('h3_ratio', e.target.value)} tooltip="Output aspect ratio" />
								<FormField label="Steps" type="number" fieldPath="inference.sample_steps" value={s.sample_steps ?? 20} oninput={(e) => update('sample_steps', Number(e.target.value || 20))} min={2} tooltip="Sigma grid points including terminal zero" />
								<FormSelect label="DiT dtype" fieldPath="inference.h3_dtype" value={s.h3_dtype || 'bfloat16'} options={['bfloat16', 'float16', 'float32']} onchange={(e) => update('h3_dtype', e.target.value)} />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="inference.width" value={s.width ?? ''} oninput={(e) => update('width', e.target.value ? Number(e.target.value) : null)} min={64} step={32} placeholder="Native ratio" tooltip="Explicit width; set height too" />
								<FormField type="number" fieldPath="inference.height" value={s.height ?? ''} oninput={(e) => update('height', e.target.value ? Number(e.target.value) : null)} min={64} step={32} placeholder="Native ratio" tooltip="Explicit height; set width too" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.h3_first_frame" value={s.h3_first_frame || ''} oninput={(e) => update('h3_first_frame', e.target.value)} showFiles tooltip="Optional first-frame image" />
								<PathInput fieldPath="inference.h3_last_frame" value={s.h3_last_frame || ''} oninput={(e) => update('h3_last_frame', e.target.value)} showFiles tooltip="Optional last-frame image" />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<PathInput fieldPath="inference.h3_reference_image" value={s.h3_reference_image || ''} oninput={(e) => update('h3_reference_image', e.target.value)} showFiles tooltip="Optional reference image" />
								<PathInput fieldPath="inference.h3_reference_video" value={s.h3_reference_video || ''} oninput={(e) => update('h3_reference_video', e.target.value)} showFiles tooltip="Optional reference video" />
								<PathInput fieldPath="inference.h3_reference_audio" value={s.h3_reference_audio || ''} oninput={(e) => update('h3_reference_audio', e.target.value)} showFiles tooltip="Optional reference audio" />
							</div>
							<FormField label="Interior keyframes" fieldPath="inference.h3_keyframes" value={s.h3_keyframes || ''} oninput={(e) => update('h3_keyframes', e.target.value)} placeholder="4:/path/a.png 8:/path/b.png" tooltip="Repeatable INDEX:PATH entries; quote paths containing spaces" />
							<div class="grid grid-cols-2 gap-2">
								<FormSelect label="Reference route" fieldPath="inference.h3_reference_route" value={s.h3_reference_route || ''} options={[{value:'',label:'Default (dual)'}, 'dual', 'qwen_image_only', 'dit_latent_only', 'text_only']} onchange={(e) => update('h3_reference_route', e.target.value || null)} tooltip="Match the reference route used during training. Custom routes may not be reproduced by stock ComfyUI." />
								<FormSelect label="Ref2VA compression" fieldPath="inference.h3_ref_visual_token_compress_mode" value={s.h3_ref_visual_token_compress_mode ?? 'merge'} options={['merge', 'drop']} onchange={(e) => update('h3_ref_visual_token_compress_mode', e.target.value)} tooltip="Merge or drop visual tokens when keeping less than 100%. Stock ComfyUI cannot reproduce this compression." />
								<FormField type="number" label="Visual keep ratio" fieldPath="inference.h3_ref_visual_token_keep_ratio" value={s.h3_ref_visual_token_keep_ratio ?? 1} oninput={(e) => update('h3_ref_visual_token_keep_ratio', e.target.value === '' ? 1 : Number(e.target.value))} min={0} max={1} step="any" placeholder="1" tooltip="Enter a fraction greater than 0 and up to 1. Qwen and VAE inherit the visual ratio when blank." />
								<FormField type="number" label="Qwen keep ratio" fieldPath="inference.h3_ref_qwen_visual_keep_ratio" value={s.h3_ref_qwen_visual_keep_ratio ?? ''} oninput={(e) => update('h3_ref_qwen_visual_keep_ratio', e.target.value === '' ? null : Number(e.target.value))} min={0} max={1} step="any" placeholder="Inherit" tooltip="Enter a fraction greater than 0 and up to 1. Qwen and VAE inherit the visual ratio when blank." />
								<FormField type="number" label="VAE keep ratio" fieldPath="inference.h3_ref_vae_visual_keep_ratio" value={s.h3_ref_vae_visual_keep_ratio ?? ''} oninput={(e) => update('h3_ref_vae_visual_keep_ratio', e.target.value === '' ? null : Number(e.target.value))} min={0} max={1} step="any" placeholder="Inherit" tooltip="Enter a fraction greater than 0 and up to 1. Qwen and VAE inherit the visual ratio when blank." />
								<FormSelect label="Target noise coupling" fieldPath="inference.h3_target_noise_coupling" value={s.h3_target_noise_coupling || ''} options={[{value:'',label:'Default (independent)'}, 'independent', 'shared']} onchange={(e) => update('h3_target_noise_coupling', e.target.value || null)} tooltip="Shared noise requires one-frame target_indices and is a custom H3 mode." />
							</div>
							<FormField type="number" fieldPath="inference.h3_reference_image_short_edge" value={s.h3_reference_image_short_edge ?? 2048} oninput={(e) => updateH3ReferenceShortEdge(Number(e.target.value || 2048))} min={32} step={8} tooltip="Shared reference-image size for caching, training, and inference. Changing it here updates all three stages." />
							<div class="grid grid-cols-2 gap-2">
								<FormSelect label="Reference image sizing" fieldPath="inference.h3_reference_image_size_mode" value={s.h3_reference_image_size_mode || 'short_edge'} options={['short_edge', 'target_area']} onchange={(e) => update('h3_reference_image_size_mode', e.target.value)} tooltip="Match the image sizing used for training." />
								<FormField label="Reference image max pixels" type="number" fieldPath="inference.h3_reference_image_max_pixels" value={s.h3_reference_image_max_pixels ?? 0} oninput={(e) => update('h3_reference_image_max_pixels', Number(e.target.value))} min={0} tooltip="Target-area pixel cap; 0 uses the output canvas area." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="inference.h3_reference_video_short_edge" value={s.h3_reference_video_short_edge ?? 768} oninput={(e) => updateH3ReferenceVideoSizing('short_edge', Number(e.target.value || 768))} min={16} step={16} tooltip="Shared reference-video short edge. Match the LoRA training cache." />
								<FormField type="number" fieldPath="inference.h3_reference_video_max_pixels" value={s.h3_reference_video_max_pixels ?? 1032192} oninput={(e) => updateH3ReferenceVideoSizing('max_pixels', Number(e.target.value || 1032192))} min={256} step={256} tooltip="Shared maximum pixels per reference-video frame." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="inference.h3_reference_video_fps" value={s.h3_reference_video_fps ?? 0} oninput={(e) => updateH3ReferenceVideoSizing('fps', Number(e.target.value))} min={0} step="0.1" tooltip="Reference video samples per source second; 0 uses legacy truncation. Shared with caching and training." />
								<FormToggle label="Reference source-time RoPE" fieldPath="inference.h3_reference_video_stride_rope" checked={s.h3_reference_video_stride_rope ?? false} onchange={(e) => updateH3ReferenceVideoStride(e.target.checked)} tooltip="Space sampled video reference positions on the source timeline. Match the training setting." />
							</div>
							<div class="grid grid-cols-2 gap-x-4 gap-y-1">
								<FormToggle label="Scaled FP8 base" fieldPath="inference.fp8_base" checked={s.fp8_base ?? false} onchange={(e) => { update('fp8_base', e.target.checked); if (e.target.checked) update('h3_int8_convrot_base', false); }} tooltip="Quantize H3 transformer blocks to scaled FP8" />
								<FormToggle label="Pruned INT8 ConvRot" fieldPath="inference.h3_int8_convrot_base" checked={s.h3_int8_convrot_base ?? false} onchange={(e) => { update('h3_int8_convrot_base', e.target.checked); if (e.target.checked) update('fp8_base', false); }} tooltip="Load the pruned H3 ConvRot checkpoint" />
							</div>
							{#if $advancedMode}
								<div class="h3-control-cluster">
									<div class="h3-control-cluster-title">H3 memory and compile</div>
									<div class="grid grid-cols-1 md:grid-cols-2 gap-2">
										<FormField type="number" fieldPath="inference.h3_blocks_to_swap" value={s.h3_blocks_to_swap ?? 0} oninput={(e) => update('h3_blocks_to_swap', Number(e.target.value || 0))} min={0} max={50} />
										<FormField type="number" fieldPath="inference.h3_block_swap_ring_size" value={s.h3_block_swap_ring_size ?? 2} oninput={(e) => update('h3_block_swap_ring_size', Number(e.target.value || 2))} min={1} disabled={!s.h3_blocks_to_swap} />
										<FormSelect fieldPath="inference.h3_block_swap_granularity" value={s.h3_block_swap_granularity || 'block'} options={['block', 'layer']} onchange={(e) => update('h3_block_swap_granularity', e.target.value)} disabled={!s.h3_blocks_to_swap} />
										<FormToggle fieldPath="inference.h3_block_swap_h2d_only" checked={s.h3_block_swap_h2d_only ?? false} onchange={(e) => update('h3_block_swap_h2d_only', e.target.checked)} disabled={!s.h3_blocks_to_swap} />
										<FormToggle fieldPath="inference.h3_use_pinned_memory_for_block_swap" checked={s.h3_use_pinned_memory_for_block_swap ?? false} onchange={(e) => update('h3_use_pinned_memory_for_block_swap', e.target.checked)} disabled={!s.h3_blocks_to_swap} />
										<FormToggle fieldPath="inference.h3_fused_qk_norm_rope" checked={s.h3_fused_qk_norm_rope ?? false} onchange={(e) => update('h3_fused_qk_norm_rope', e.target.checked)} />
										<FormToggle fieldPath="inference.h3_compile" checked={s.h3_compile ?? false} onchange={(e) => update('h3_compile', e.target.checked)} />
										<FormSelect fieldPath="inference.h3_compile_mode" value={s.h3_compile_mode || 'max-autotune-no-cudagraphs'} options={['default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs']} onchange={(e) => update('h3_compile_mode', e.target.value)} disabled={!s.h3_compile} />
										<FormField fieldPath="inference.h3_compile_backend" value={s.h3_compile_backend || 'inductor'} oninput={(e) => update('h3_compile_backend', e.target.value)} disabled={!s.h3_compile} />
										<FormSelect fieldPath="inference.h3_compile_dynamic" value={s.h3_compile_dynamic || ''} options={[{value:'',label:'Default'}, 'true', 'false', 'auto']} onchange={(e) => update('h3_compile_dynamic', e.target.value || null)} disabled={!s.h3_compile} />
										<FormField type="number" fieldPath="inference.h3_compile_cache_size_limit" value={s.h3_compile_cache_size_limit ?? ''} oninput={(e) => update('h3_compile_cache_size_limit', e.target.value ? Number(e.target.value) : null)} placeholder="Automatic" disabled={!s.h3_compile} />
										<FormToggle fieldPath="inference.h3_compile_fullgraph" checked={s.h3_compile_fullgraph ?? false} onchange={(e) => update('h3_compile_fullgraph', e.target.checked)} disabled={!s.h3_compile} />
										<FormToggle fieldPath="inference.h3_compile_auto_cache_size_limit" checked={s.h3_compile_auto_cache_size_limit ?? false} onchange={(e) => update('h3_compile_auto_cache_size_limit', e.target.checked)} disabled={!s.h3_compile} />
										<FormToggle fieldPath="inference.h3_compile_fallback_to_eager" checked={s.h3_compile_fallback_to_eager ?? false} onchange={(e) => update('h3_compile_fallback_to_eager', e.target.checked)} disabled={!s.h3_compile} />
									</div>
									<FormField fieldPath="inference.h3_inductor_config" value={s.h3_inductor_config || ''} oninput={(e) => update('h3_inductor_config', e.target.value)} placeholder="max_autotune=true" disabled={!s.h3_compile} />
								</div>
							{/if}
							<FormField fieldPath="inference.device" value={s.device || ''} oninput={(e) => update('device', e.target.value)} placeholder="Auto" tooltip="Force cpu or cuda" />
						{:else}
						<CheckpointInput fieldPath="inference.ltx2_checkpoint" label="LTX-2 Checkpoint" value={s.ltx2_checkpoint || ''} onchange={(v) => update('ltx2_checkpoint', v)} showFiles tooltip="Path to LTX-2 checkpoint" actionLabel="D" actionBusyLabel="..." actionDisabled={hasActiveDownload || ltxDownloadExists} actionTooltip={modelDownloadTooltip(downloadPresets, 'ltxav', resolvedLtx, ltxDownloadExists)} onaction={() => downloadModel('ltxav')} />
						<ModelPathStatus exists={ltxDownloadExists} foundPath={foundLtxPath} disabled={hasActiveDownload} scanning={scanningLtx} scanMessage={ltxScanMessage} scanTone={ltxScanTone} onscan={scanLtx} oncancel={stopLtxScan} onusefound={(path) => update('ltx2_checkpoint', path)} />
						<PathInput fieldPath="inference.vae" value={s.vae || ''} oninput={(e) => update('vae', e.target.value)} showFiles tooltip="Optional separate VAE checkpoint. Leave blank to reuse the LTX-2 checkpoint." />
						<CheckpointInput fieldPath="inference.gemma_root" label="Gemma Root" value={s.gemma_root || ''} onchange={(v) => update('gemma_root', v)} disabled={gemmaRootDisabled} tooltip={gemmaRootDisabled ? 'Ignored while Gemma Safetensors is set' : 'Gemma text encoder directory'} actionLabel="D" actionBusyLabel="..." actionDisabled={gemmaRootDisabled || hasActiveDownload || gemmaDownloadExists} actionTooltip={gemmaRootDisabled ? 'Gemma Safetensors is active' : modelDownloadTooltip(downloadPresets, 'gemma-unsloth', resolvedGemma, gemmaDownloadExists)} onaction={() => downloadModel('gemma-unsloth')} />
						<ModelPathStatus exists={gemmaRootDisabled || gemmaDownloadExists} foundPath={foundGemmaPath} disabled={gemmaRootDisabled || hasActiveDownload} scanning={scanningGemma} scanMessage={gemmaScanMessage} scanTone={gemmaScanTone} onscan={scanGemma} oncancel={stopGemmaScan} onusefound={(path) => { update('gemma_root', path); update('gemma_safetensors', ''); }} />
						<PathInput fieldPath="inference.gemma_safetensors" value={s.gemma_safetensors || ''} oninput={(e) => update('gemma_safetensors', e.target.value)} showFiles tooltip="Single safetensors file (alternative to Gemma Root)" />
						{#if activeGemmaSafetensors}
							<ModelPathStatus exists={gemmaSafetensorsExists} foundPath={foundGemmaSafetensorsPath} disabled={hasActiveDownload} scanning={scanningGemmaSafetensors} scanMessage={gemmaSafetensorsScanMessage} scanTone={gemmaSafetensorsScanTone} onscan={scanGemmaSafetensors} oncancel={stopGemmaSafetensorsScan} onusefound={(path) => update('gemma_safetensors', path)} />
						{/if}
						{#if modelStatus}
							<div class="flex items-center justify-between gap-3 text-[11px] px-3 py-2" style="color: {modelStatusTone === 'success' ? 'var(--success)' : modelStatusTone === 'accent' ? 'var(--accent)' : modelStatusTone === 'danger' ? 'var(--danger)' : 'var(--text-secondary)'}; background: {modelStatusTone === 'success' ? 'var(--success-muted, rgba(34,197,94,0.1))' : modelStatusTone === 'accent' ? 'var(--accent-muted)' : modelStatusTone === 'danger' ? 'var(--danger-muted)' : 'var(--bg-elevated)'}; border-radius: var(--radius-sm);">
								<span>{modelStatus}</span>
								{#if hasActiveDownload}
									<button
										type="button"
										onclick={stopDownload}
										disabled={downloadState === 'cancelling'}
										class="px-2 py-1 text-[11px] font-medium disabled:opacity-40"
										style="background: var(--bg-elevated); border: 1px solid var(--border); color: var(--text-secondary); border-radius: var(--radius-sm);"
									>Stop</button>
								{/if}
							</div>
						{/if}
						<div class="grid grid-cols-3 gap-2">
							<FormField fieldPath="inference.device" value={s.device || ''} oninput={(e) => update('device', e.target.value)} placeholder="Auto" tooltip="Force `cpu` or `cuda`" />
							<FormSelect fieldPath="inference.ltx2_mode" value={s.ltx2_mode || 'video'} options={['video', 'av', 'audio']} onchange={(e) => update('ltx2_mode', e.target.value)} tooltip="Video/AV/Audio" />
							<FormSelect fieldPath="inference.mixed_precision" value={s.mixed_precision || 'bf16'} options={['no', 'fp16', 'bf16']} onchange={(e) => update('mixed_precision', e.target.value)} tooltip="Mixed precision mode" />
							<FormSelect fieldPath="inference.attn_mode" value={s.attn_mode || 'torch'} options={['torch', 'xformers', 'flash', 'flash3', 'sdpa', 'sage']} onchange={(e) => update('attn_mode', e.target.value)} tooltip="Attention implementation" />
						</div>
						{#if $advancedMode}
							<div class="grid grid-cols-2 gap-2">
								<FormSelect fieldPath="inference.vae_dtype" value={s.vae_dtype || ''} options={[{ value: '', label: 'Default' }, 'bfloat16', 'float16', 'float32']} onchange={(e) => update('vae_dtype', e.target.value || null)} tooltip="Optional dtype override for a separate VAE checkpoint" />
							</div>
						{/if}
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="inference.fp8_base" checked={s.fp8_base ?? false} onchange={(e) => update('fp8_base', e.target.checked)} tooltip="FP8 precision (VRAM savings)" />
							<FormToggle fieldPath="inference.fp8_scaled" checked={s.fp8_scaled ?? false} onchange={(e) => update('fp8_scaled', e.target.checked)} tooltip="Scaled FP8 for stability" />
							<FormToggle fieldPath="inference.gemma_load_in_8bit" checked={s.gemma_load_in_8bit ?? false} onchange={(e) => update('gemma_load_in_8bit', e.target.checked)} tooltip="8-bit quantization" />
							<FormToggle fieldPath="inference.gemma_load_in_4bit" checked={s.gemma_load_in_4bit ?? false} onchange={(e) => update('gemma_load_in_4bit', e.target.checked)} tooltip="4-bit quantization" />
							<FormToggle fieldPath="inference.gemma_fp8_weight_offload" checked={s.gemma_fp8_weight_offload ?? true} onchange={(e) => update('gemma_fp8_weight_offload', e.target.checked)} tooltip="For FP8 Gemma safetensors, offload FP8 linear weights to CPU RAM. Disable this to keep more weights on VRAM and reduce RAM/pagefile pressure." />
						</div>
						{#if $advancedMode}
							<FormField fieldPath="inference.fp8_keep_blocks" value={s.fp8_keep_blocks || ''} oninput={(e) => update('fp8_keep_blocks', e.target.value)} placeholder="0,1,2,45" tooltip="Transformer block indices to keep in high precision when FP8 Scaled is enabled. Ranges like 0-2,45 are accepted." />
							<div class="grid grid-cols-2 gap-2">
								<FormSelect fieldPath="inference.gemma_bnb_4bit_quant_type" value={s.gemma_bnb_4bit_quant_type || 'nf4'} options={['nf4', 'fp4']} onchange={(e) => update('gemma_bnb_4bit_quant_type', e.target.value)} tooltip="bitsandbytes 4-bit quant type" />
								<div class="flex items-end">
									<FormToggle fieldPath="inference.gemma_bnb_4bit_disable_double_quant" checked={s.gemma_bnb_4bit_disable_double_quant ?? false} onchange={(e) => update('gemma_bnb_4bit_disable_double_quant', e.target.checked)} tooltip="Disable bitsandbytes nested quantization" />
								</div>
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField fieldPath="inference.w8a8_mode" value={s.w8a8_mode || 'int8'} oninput={(e) => update('w8a8_mode', e.target.value)} placeholder="int8 or fp8" tooltip="W8A8 quantization mode" />
								<FormField type="number" fieldPath="inference.network_dim" value={s.network_dim ?? 0} oninput={(e) => update('network_dim', Number(e.target.value || 0))} min={0} tooltip="LoRA rank for LoftQ initialization" />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="inference.nf4_block_size" value={s.nf4_block_size ?? 64} oninput={(e) => update('nf4_block_size', Number(e.target.value || 64))} min={1} tooltip="NF4 block size" />
								<FormField type="number" fieldPath="inference.loftq_iters" value={s.loftq_iters ?? 2} oninput={(e) => update('loftq_iters', Number(e.target.value || 2))} min={1} tooltip="LoftQ iteration count" />
								<FormField type="number" fieldPath="inference.awq_num_batches" value={s.awq_num_batches ?? 8} oninput={(e) => update('awq_num_batches', Number(e.target.value || 8))} min={1} tooltip="AWQ calibration batches" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="inference.awq_alpha" value={s.awq_alpha ?? 0.25} oninput={(e) => update('awq_alpha', Number(e.target.value || 0.25))} step="0.01" tooltip="AWQ alpha" />
								<FormField type="number" fieldPath="inference.fp8_upcast_seed" value={s.fp8_upcast_seed ?? 0} oninput={(e) => update('fp8_upcast_seed', Number(e.target.value || 0))} min={0} tooltip="Seed for stochastic FP8 upcast" />
							</div>
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="inference.flash_attn" checked={s.flash_attn ?? false} onchange={(e) => update('flash_attn', e.target.checked)} tooltip="Emit `--flash_attn`" />
								<FormToggle fieldPath="inference.flash3" checked={s.flash3 ?? false} onchange={(e) => update('flash3', e.target.checked)} tooltip="Emit `--flash3`" />
								<FormToggle fieldPath="inference.sdpa" checked={s.sdpa ?? false} onchange={(e) => update('sdpa', e.target.checked)} tooltip="Emit `--sdpa`" />
								<FormToggle fieldPath="inference.xformers" checked={s.xformers ?? false} onchange={(e) => update('xformers', e.target.checked)} tooltip="Emit `--xformers`" />
								<FormToggle fieldPath="inference.fp8_w8a8" checked={s.fp8_w8a8 ?? false} onchange={(e) => update('fp8_w8a8', e.target.checked)} tooltip="Use W8A8 quantization for DiT" />
								<FormToggle fieldPath="inference.nf4_base" checked={s.nf4_base ?? false} onchange={(e) => update('nf4_base', e.target.checked)} tooltip="Use NF4 quantization for DiT" />
								<FormToggle fieldPath="inference.loftq_init" checked={s.loftq_init ?? false} onchange={(e) => update('loftq_init', e.target.checked)} tooltip="Initialize DiT quantization with LoftQ" />
								<FormToggle fieldPath="inference.awq_calibration" checked={s.awq_calibration ?? false} onchange={(e) => update('awq_calibration', e.target.checked)} tooltip="Run AWQ calibration" />
								<FormToggle fieldPath="inference.fp8_upcast" checked={s.fp8_upcast ?? false} onchange={(e) => update('fp8_upcast', e.target.checked)} tooltip="Upcast FP8 quantization during load" />
								<FormToggle fieldPath="inference.fp8_upcast_stochastic" checked={s.fp8_upcast_stochastic ?? false} onchange={(e) => update('fp8_upcast_stochastic', e.target.checked)} tooltip="Use stochastic FP8 upcast" />
							</div>
						{/if}
						{/if}
					</div>
				</FormGroup>

				<FormGroup title="LoRA">
					<div class="space-y-2 pt-2">
						<PathInput fieldPath="inference.lora_weight" value={s.lora_weight || ''} oninput={(e) => update('lora_weight', e.target.value)} showFiles tooltip={s.model_type === 'minimax_h3' ? 'Separate paths with spaces. Quote each path that contains spaces.' : 'Path to LoRA safetensors file'} />
						{#if s.model_type === 'minimax_h3'}
							<p class="text-xs" style="color: var(--text-muted);">Separate adapters with spaces. Quote paths containing spaces. Multipliers follow list order. <FieldResetButton fieldPath="inference.lora_multiplier" /></p>
							{#each adapters as adapter, index}
								<FormField type="number" label={adapter.name ? (index + 1) + '. ' + adapter.name : 'LoRA multiplier'} value={adapter.multiplier} oninput={(e) => update('lora_multiplier', editMultiplier(adapters, index, e.target.value))} step="any" />
							{/each}
						{:else}
							<FormField type="number" fieldPath="inference.lora_multiplier" value={adapters[0].multiplier} oninput={(e) => update('lora_multiplier', Number(e.target.value))} step="0.1" min={0} tooltip="LoRA weight multiplier" />
						{/if}
						{#if $advancedMode}
							<FormField fieldPath="inference.include_patterns" value={s.include_patterns || ''} oninput={(e) => update('include_patterns', e.target.value)} placeholder="Comma or space separated" tooltip="Optional module include filters for LoRA" />
							<FormField fieldPath="inference.exclude_patterns" value={s.exclude_patterns || ''} oninput={(e) => update('exclude_patterns', e.target.value)} placeholder="Comma or space separated" tooltip="Optional module exclude filters for LoRA" />
						{/if}
					</div>
				</FormGroup>

				<FormGroup title="Prompt">
					<div class="space-y-2 pt-2">
						{#if s.model_type === 'minimax_h3'}
							<!-- svelte-ignore a11y_label_has_associated_control -->
							<label class="block">
								<span class="block text-[11px] font-medium mb-1" style="color: var(--text-muted);">Prompt</span>
								<textarea aria-label="Prompt" class="w-full text-[12px] px-3 py-2 resize-y" rows="4" value={s.prompt || ''} oninput={(e) => update('prompt', e.target.value)} placeholder="Describe the MiniMax H3 video..." style="background: var(--bg-elevated); border: 1px solid var(--border); border-radius: var(--radius-sm); color: var(--text-primary); outline: none;"></textarea>
							</label>
							<PathInput fieldPath="inference.from_file" label="Prompt file" value={s.from_file || ''} oninput={(e) => update('from_file', e.target.value)} showFiles tooltip="Generate each non-empty prompt line into the output directory. Clear the prompt field when using a file." />
						{:else}
						<!-- svelte-ignore a11y_label_has_associated_control -->
						<label class="block">
							<span class="block text-[11px] font-medium mb-1" style="color: var(--text-muted);">Prompt</span>
							<textarea aria-label="Prompt"
								class="w-full text-[12px] px-3 py-2 resize-y"
								rows="3"
								value={s.prompt || ''}
								oninput={(e) => update('prompt', e.target.value)}
								placeholder="Describe what you want to generate..."
								style="background: var(--bg-elevated); border: 1px solid var(--border); border-radius: var(--radius-sm); color: var(--text-primary); outline: none;"
								onfocus={(e) => e.currentTarget.style.borderColor = 'var(--accent)'}
								onblur={(e) => e.currentTarget.style.borderColor = 'var(--border)'}
							></textarea>
						</label>
						<!-- svelte-ignore a11y_label_has_associated_control -->
						<label class="block">
							<span class="block text-[11px] font-medium mb-1" style="color: var(--text-muted);">Negative Prompt</span>
							<textarea aria-label="Negative prompt"
								class="w-full text-[12px] px-3 py-2 resize-y"
								rows="2"
								value={s.negative_prompt || ''}
								oninput={(e) => update('negative_prompt', e.target.value)}
								placeholder="Optional negative prompt..."
								style="background: var(--bg-elevated); border: 1px solid var(--border); border-radius: var(--radius-sm); color: var(--text-primary); outline: none;"
								onfocus={(e) => e.currentTarget.style.borderColor = 'var(--accent)'}
								onblur={(e) => e.currentTarget.style.borderColor = 'var(--border)'}
							></textarea>
						</label>
						<PathInput fieldPath="inference.from_file" value={s.from_file || ''} oninput={(e) => update('from_file', e.target.value)} showFiles tooltip="Text file with prompts (one per line, overrides prompt field)" />
						{#if $advancedMode}
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="inference.use_precached_sample_prompts" checked={s.use_precached_sample_prompts ?? false} onchange={(e) => update('use_precached_sample_prompts', e.target.checked)} tooltip="Read prompt embeddings from cache instead of encoding text prompts" />
							</div>
							<PathInput fieldPath="inference.sample_prompts_cache" value={s.sample_prompts_cache || ''} oninput={(e) => update('sample_prompts_cache', e.target.value)} tooltip="Path to precached prompt embeddings" />
						{/if}
						{/if}
					</div>
				</FormGroup>
			</div>

			<!-- Right column -->
			<div class="space-y-3">
				{#if s.model_type === 'minimax_h3'}
					<FormGroup title="Generation">
						<div class="space-y-2 pt-2">
							<FormField type="number" fieldPath="inference.seed" value={s.seed ?? ''} oninput={(e) => update('seed', e.target.value ? Number(e.target.value) : null)} placeholder="42" tooltip="Random seed" />
							<div class="grid grid-cols-2 gap-2">
								<FormSelect label="Sampler" fieldPath="inference.h3_sampler" value={s.h3_sampler || ''} options={[{value:'',label:'Default (euler)'}, 'euler', 'sde', 'res_2s', 'res_2m']} onchange={(e) => updateSampler(e.target.value)} tooltip="Ref2VA reference generation currently requires Euler with the released schedule and shifts." />
								<FormSelect label="Base schedule" fieldPath="inference.h3_base_schedule" value={s.h3_base_schedule || ''} options={[{value:'',label:'Default (linear)'}, 'linear', 'beta', 'beta57']} onchange={(e) => update('h3_base_schedule', e.target.value || null)} />


								<FormField label="Video flow shift" type="number" fieldPath="inference.h3_video_shift" value={s.h3_video_shift ?? ''} oninput={(e) => update('h3_video_shift', e.target.value === '' ? null : Number(e.target.value))} min={0.001} step="any" placeholder="12" />
								<FormField label="Audio flow shift" type="number" fieldPath="inference.h3_audio_shift" value={s.h3_audio_shift ?? ''} oninput={(e) => update('h3_audio_shift', e.target.value === '' ? null : Number(e.target.value))} min={0.001} step="any" placeholder="3" />




							</div>
						<details>
							<summary class="cursor-pointer py-2">Advanced generation</summary>
							<div class="grid grid-cols-2 gap-2">
								<FormField label="SDE eta" type="number" fieldPath="inference.h3_sde_eta" value={s.h3_sde_eta ?? ''} oninput={(e) => update('h3_sde_eta', e.target.value === '' ? null : Number(e.target.value))} min={0} max={1} step="0.01" placeholder="0" tooltip="Fresh-noise share for the SDE sampler." disabled={s.h3_sampler !== 'sde'} />
								<FormField label="RES node c2" type="number" fieldPath="inference.h3_res_c2" value={s.h3_res_c2 ?? ''} oninput={(e) => update('h3_res_c2', e.target.value === '' ? null : Number(e.target.value))} min={0.001} max={1} step="any" placeholder="0.5" tooltip="Interior node for res_2s; must be greater than 0 and at most 1." disabled={s.h3_sampler !== 'res_2s'} />
								<p class="col-span-full text-xs" style="color: var(--text-muted);">Eta applies only to SDE and c2 only to res_2s. Switching samplers clears unused overrides.</p>
								{#if (s.h3_sampler !== 'sde' && s.h3_sde_eta) || (s.h3_sampler !== 'res_2s' && s.h3_res_c2 != null && s.h3_res_c2 !== 0.5)}
									<button type="button" class="text-xs underline" onclick={() => updateSampler(s.h3_sampler)}>Clear incompatible sampler overrides</button>
								{/if}
							</div>
								<div class="grid grid-cols-2 gap-2">
									<FormField label="First-pass scale" type="number" fieldPath="inference.h3_first_pass_scale" value={s.h3_first_pass_scale ?? 0} oninput={(e) => update('h3_first_pass_scale', Number(e.target.value))} min={0} step="0.05" tooltip="0 disables the smaller first pass." />
									<FormField label="First-pass steps" type="number" fieldPath="inference.h3_first_pass_steps" value={s.h3_first_pass_steps ?? 0} oninput={(e) => update('h3_first_pass_steps', Number(e.target.value))} min={0} tooltip="0 uses the main step count." />
									<FormField label="Second-pass strength" type="number" fieldPath="inference.h3_second_pass_strength" value={s.h3_second_pass_strength ?? 0.5} oninput={(e) => update('h3_second_pass_strength', Number(e.target.value))} min={0} max={1} step="0.05" />
									<FormToggle label="Use LoRA in first pass" fieldPath="inference.h3_first_pass_lora" checked={s.h3_first_pass_lora ?? false} onchange={(e) => update('h3_first_pass_lora', e.target.checked)} />
									<PathInput label="Latent upscaler" fieldPath="inference.h3_latent_upscaler" value={s.h3_latent_upscaler || ''} oninput={(e) => update('h3_latent_upscaler', e.target.value)} showFiles />
									<FormField label="Latent upscale factor" type="number" fieldPath="inference.h3_latent_upscale_scale" value={s.h3_latent_upscale_scale ?? 1} oninput={(e) => update('h3_latent_upscale_scale', Number(e.target.value))} min={1} step="0.1" />
									{#if s.h3_latent_upscaler?.trim() && (s.h3_latent_upscale_scale ?? 1) <= 1}
										<p class="col-span-full text-xs" style="color: var(--warning);">Latent upscaler inactive. Set the upscale factor above 1 to enable it.</p>
									{/if}
								</div>
						</details>
						</div>
					</FormGroup>
				{:else}
				<FormGroup title="Generation">
					<div class="space-y-2 pt-2">
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="inference.sampling_preset" value={s.sampling_preset || 'defaults'} options={[
								{ value: 'legacy', label: 'Legacy' },
								{ value: 'defaults', label: 'Defaults' },
								{ value: 'ltx20', label: 'LTX 2.0' },
								{ value: 'ltx23', label: 'LTX 2.3' },
								{ value: 'ltx23_hq', label: 'LTX 2.3 HQ' },
								{ value: 'distilled_two_stage', label: 'Distilled Two-Stage' }
							]} onchange={(e) => update('sampling_preset', e.target.value)} tooltip="Generation preset. Blank numeric fields below inherit from this preset." />
							<FormSelect fieldPath="inference.use_default_negative_prompt" value={s.use_default_negative_prompt === true ? 'true' : s.use_default_negative_prompt === false ? 'false' : ''} options={[
								{ value: '', label: 'Auto' },
								{ value: 'true', label: 'On' },
								{ value: 'false', label: 'Off' }
							]} onchange={(e) => update('use_default_negative_prompt', e.target.value === '' ? null : e.target.value === 'true')} tooltip="Use the built-in negative prompt when the preset enables CFG and no negative prompt is typed." />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="inference.sample_sampler" value={s.sample_sampler || 'auto'} options={[
								{ value: 'auto', label: 'Auto' },
								{ value: 'res_2s', label: 'RES 2S' },
								{ value: 'euler', label: 'Euler' }
							]} onchange={(e) => update('sample_sampler', e.target.value)} tooltip="Denoising sampler. Auto uses RES 2S for full LTX presets and Euler for distilled two-stage." />
							<FormSelect fieldPath="inference.sample_sigma_schedule" value={s.sample_sigma_schedule || 'auto'} options={[
								{ value: 'auto', label: 'Auto' },
								{ value: 'ltx', label: 'LTX Shifted' },
								{ value: 'ltx_latent', label: 'LTX Latent Shift' },
								{ value: 'ltx23_distilled', label: 'LTX 2.3 Distilled' }
							]} onchange={(e) => update('sample_sigma_schedule', e.target.value)} tooltip="Sigma schedule. Auto uses latent-aware LTX sigmas, LTX Latent Shift is the explicit compatibility spelling, and distilled presets can use the distilled schedule." />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="inference.width" value={s.width ?? ''} oninput={(e) => update('width', e.target.value ? Number(e.target.value) : null)} min={64} step={64} placeholder="Preset" tooltip="Output width override" />
							<FormField type="number" fieldPath="inference.height" value={s.height ?? ''} oninput={(e) => update('height', e.target.value ? Number(e.target.value) : null)} min={64} step={64} placeholder="Preset" tooltip="Output height override" />
							<FormField type="number" fieldPath="inference.frame_count" value={s.frame_count ?? ''} oninput={(e) => update('frame_count', e.target.value ? Number(e.target.value) : null)} min={1} placeholder="Preset" tooltip="Frame count override" />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="inference.frame_rate" value={s.frame_rate ?? ''} oninput={(e) => update('frame_rate', e.target.value ? Number(e.target.value) : null)} min={1} step={1} placeholder="Preset" tooltip="Frame rate override" />
							<FormField type="number" fieldPath="inference.sample_steps" value={s.sample_steps ?? ''} oninput={(e) => update('sample_steps', e.target.value ? Number(e.target.value) : null)} min={1} placeholder="Preset" tooltip="Sampling steps override" />
							<FormField type="number" fieldPath="inference.seed" value={s.seed ?? ''} oninput={(e) => update('seed', e.target.value ? Number(e.target.value) : null)} placeholder="Random" tooltip="Random seed" />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="inference.guidance_scale" value={s.guidance_scale ?? ''} oninput={(e) => update('guidance_scale', e.target.value ? Number(e.target.value) : null)} step="0.1" min={0} placeholder="Preset" tooltip="Guidance scale override" />
							<FormField type="number" fieldPath="inference.cfg_scale" value={s.cfg_scale ?? ''} oninput={(e) => update('cfg_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" step="0.1" tooltip="Classifier-free guidance (optional)" />
							<FormField type="number" fieldPath="inference.discrete_flow_shift" value={s.discrete_flow_shift ?? 5.0} oninput={(e) => update('discrete_flow_shift', Number(e.target.value))} step="0.1" tooltip="Discrete flow shift" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="inference.video_cfg_scale" value={s.video_cfg_scale ?? ''} oninput={(e) => update('video_cfg_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Video CFG scale override" />
							<FormField type="number" fieldPath="inference.audio_cfg_scale" value={s.audio_cfg_scale ?? ''} oninput={(e) => update('audio_cfg_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Audio CFG scale override" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="inference.stg_scale" value={s.stg_scale ?? ''} oninput={(e) => update('stg_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Spatiotemporal guidance scale override" />
							<FormSelect fieldPath="inference.stg_mode" value={s.stg_mode || ''} options={[{ value: '', label: 'Preset' }, 'video', 'audio', 'both']} onchange={(e) => update('stg_mode', e.target.value || null)} tooltip="STG application mode override" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField fieldPath="inference.stg_blocks" value={s.stg_blocks || ''} oninput={(e) => update('stg_blocks', e.target.value)} placeholder="Comma or space separated" tooltip="Blocks targeted by STG" />
							<FormField type="number" fieldPath="inference.rescale_scale" value={s.rescale_scale ?? ''} oninput={(e) => update('rescale_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Guidance rescale override" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="inference.video_rescale_scale" value={s.video_rescale_scale ?? ''} oninput={(e) => update('video_rescale_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Video CFG rescale override" />
							<FormField type="number" fieldPath="inference.audio_rescale_scale" value={s.audio_rescale_scale ?? ''} oninput={(e) => update('audio_rescale_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Audio CFG rescale override" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="inference.video_modality_scale" value={s.video_modality_scale ?? ''} oninput={(e) => update('video_modality_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Video A2V modality guidance override" />
							<FormField type="number" fieldPath="inference.audio_modality_scale" value={s.audio_modality_scale ?? ''} oninput={(e) => update('audio_modality_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Audio V2A modality guidance override" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="inference.av_bimodal_cfg" value={s.av_bimodal_cfg === true ? 'true' : s.av_bimodal_cfg === false ? 'false' : ''} options={[{ value: '', label: 'Preset' }, { value: 'true', label: 'On' }, { value: 'false', label: 'Off' }]} onchange={(e) => update('av_bimodal_cfg', e.target.value === '' ? null : e.target.value === 'true')} tooltip="Cross-modal CFG mode override" />
							<FormField type="number" fieldPath="inference.av_bimodal_scale" value={s.av_bimodal_scale ?? ''} oninput={(e) => update('av_bimodal_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="AV bimodal CFG scale override" />
						</div>
					</div>
				</FormGroup>

				<FormGroup title="Memory">
					<div class="space-y-2 pt-2">
						<FormToggle fieldPath="inference.offloading" checked={s.offloading ?? false} onchange={(e) => update('offloading', e.target.checked)} tooltip="Emit `--sample_with_offloading` to reduce VRAM pressure during inference" />
						<FormField type="number" fieldPath="inference.blocks_to_swap" value={s.blocks_to_swap ?? ''} oninput={(e) => update('blocks_to_swap', e.target.value ? Number(e.target.value) : null)} placeholder="0-40" min={0} max={40} tooltip="Number of DiT blocks swapped to CPU" />
						{#if $advancedMode}
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="inference.use_pinned_memory_for_block_swap" checked={s.use_pinned_memory_for_block_swap ?? false} onchange={(e) => update('use_pinned_memory_for_block_swap', e.target.checked)} tooltip="Use pinned CPU memory for block swapping" />
								<FormToggle fieldPath="inference.sample_disable_flash_attn" checked={s.sample_disable_flash_attn ?? false} onchange={(e) => update('sample_disable_flash_attn', e.target.checked)} tooltip="Disable FlashAttention in VAE decode" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField fieldPath="inference.split_attn_target" value={s.split_attn_target || ''} oninput={(e) => update('split_attn_target', e.target.value)} placeholder="Comma or space separated" tooltip="Attention modules to chunk" />
								<FormField fieldPath="inference.split_attn_mode" value={s.split_attn_mode || ''} oninput={(e) => update('split_attn_mode', e.target.value)} placeholder="row or batch" tooltip="Split attention mode" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="inference.split_attn_chunk_size" value={s.split_attn_chunk_size ?? 0} oninput={(e) => update('split_attn_chunk_size', Number(e.target.value || 0))} min={0} tooltip="Attention chunk size" />
								<FormField fieldPath="inference.ffn_chunk_target" value={s.ffn_chunk_target || ''} oninput={(e) => update('ffn_chunk_target', e.target.value)} placeholder="Comma or space separated" tooltip="FFN modules to chunk" />
							</div>
							<FormField type="number" fieldPath="inference.ffn_chunk_size" value={s.ffn_chunk_size ?? 0} oninput={(e) => update('ffn_chunk_size', Number(e.target.value || 0))} min={0} tooltip="FFN chunk size" />
						{/if}
					</div>
				</FormGroup>

				{#if $advancedMode}
					<FormGroup title="Reference Conditioning">
						<div class="space-y-2 pt-2">
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.reference_image" value={s.reference_image || ''} oninput={(e) => update('reference_image', e.target.value)} showFiles tooltip="Global I2V reference image" />
								<PathInput fieldPath="inference.reference_video" value={s.reference_video || ''} oninput={(e) => update('reference_video', e.target.value)} showFiles tooltip="Global V2V reference video" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="inference.reference_downscale" value={s.reference_downscale ?? 1} oninput={(e) => update('reference_downscale', Number(e.target.value || 1))} min={1} tooltip="Downscale factor for reference conditioning" />
								<FormField type="number" fieldPath="inference.reference_frames" value={s.reference_frames ?? 1} oninput={(e) => update('reference_frames', Number(e.target.value || 1))} min={1} tooltip="Number of V2V reference frames" />
							</div>
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="inference.sample_i2v_token_timestep_mask" checked={s.sample_i2v_token_timestep_mask ?? true} onchange={(e) => update('sample_i2v_token_timestep_mask', e.target.checked)} tooltip="Enable I2V token timestep masking" />
								<FormToggle fieldPath="inference.sample_include_reference" checked={s.sample_include_reference ?? false} onchange={(e) => update('sample_include_reference', e.target.checked)} tooltip="Append reference media to output preview" />
							</div>
						</div>
					</FormGroup>
				{/if}

				{#if $advancedMode}
					<FormGroup title="Composable Conditioning">
						<div class="space-y-2 pt-2">
							<div class="grid grid-cols-2 gap-2">
								<FormSelect fieldPath="inference.ic_lora_strategy" value={s.ic_lora_strategy || 'auto'} options={['auto', 'none', 'v2v', 'av_ic', 'video_ref_only_av', 'audio_ref_ic']} onchange={(e) => update('ic_lora_strategy', e.target.value)} tooltip="IC-LoRA inference strategy to drive a trained reference / audio-reference LoRA. auto infers from the LoRA target preset; av_ic / video_ref_only_av / audio_ref_ic need AV mode." />
								<FormSelect fieldPath="inference.av_cross_attention_mode" value={s.av_cross_attention_mode || 'both'} options={['both', 'a2v_only', 'v2a_only', 'none']} onchange={(e) => update('av_cross_attention_mode', e.target.value)} tooltip="AV cross-attention direction within av_ic." />
							</div>
							<PathInput fieldPath="inference.reference_audio" value={s.reference_audio || ''} oninput={(e) => update('reference_audio', e.target.value)} showFiles tooltip="Reference audio clip for audio-reference conditioning (AV mode + ic_lora_strategy audio_ref_ic or av_ic)." />
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.inpaint_mask" value={s.inpaint_mask || ''} oninput={(e) => update('inpaint_mask', e.target.value)} showFiles tooltip="Inpaint mask (image/video) for masked V2V; needs an inpaint source." />
								<PathInput fieldPath="inference.inpaint_source" value={s.inpaint_source || ''} oninput={(e) => update('inpaint_source', e.target.value)} showFiles tooltip="Source video the kept region is clean-pasted from. Defaults to the reference video." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormToggle fieldPath="inference.inpaint_invert" checked={s.inpaint_invert ?? false} onchange={(e) => update('inpaint_invert', e.target.checked ? true : null)} tooltip="Invert the inpaint mask polarity." />
								<FormField type="number" fieldPath="inference.inpaint_threshold" value={s.inpaint_threshold ?? ''} oninput={(e) => update('inpaint_threshold', e.target.value ? Number(e.target.value) : null)} min={0} max={1} step="0.05" placeholder="0.5" tooltip="Inpaint mask binarization threshold." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.extend_prefix" value={s.extend_prefix || ''} oninput={(e) => update('extend_prefix', e.target.value)} showFiles tooltip="Prefix video to continue (extend): its first frames are locked, the rest generated." />
								<FormField type="number" fieldPath="inference.extend_prefix_frames" value={s.extend_prefix_frames ?? ''} oninput={(e) => update('extend_prefix_frames', e.target.value ? Number(e.target.value) : null)} min={1} placeholder="~half" tooltip="Pixel frames of the prefix to lock." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.outpaint_source" value={s.outpaint_source || ''} oninput={(e) => update('outpaint_source', e.target.value)} showFiles tooltip="Source video whose kept region is preserved during outpaint." />
								<FormField fieldPath="inference.outpaint_region" value={s.outpaint_region || ''} oninput={(e) => update('outpaint_region', e.target.value)} placeholder="x,y,w,h" tooltip="Outpaint keep-region in pixels; the surrounding area is generated." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.drive_video" value={s.drive_video || ''} oninput={(e) => update('drive_video', e.target.value)} showFiles tooltip="Video-to-audio (v2a): lock this full video and generate its audio. Needs AV mode." />
								<PathInput fieldPath="inference.drive_audio" value={s.drive_audio || ''} oninput={(e) => update('drive_audio', e.target.value)} showFiles tooltip="Audio-to-video (a2v): lock this full audio and generate video from it. Needs AV mode." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.audio_prefix" value={s.audio_prefix || ''} oninput={(e) => update('audio_prefix', e.target.value)} showFiles tooltip="Audio extend: lock the start of this audio, generate the continuation. Needs AV mode." />
								<FormField type="number" fieldPath="inference.audio_prefix_seconds" value={s.audio_prefix_seconds ?? ''} oninput={(e) => update('audio_prefix_seconds', e.target.value ? Number(e.target.value) : null)} min={0} step="0.1" placeholder="~half" tooltip="Seconds of the audio prefix to lock." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<PathInput fieldPath="inference.audio_inpaint_audio" value={s.audio_inpaint_audio || ''} oninput={(e) => update('audio_inpaint_audio', e.target.value)} showFiles tooltip="Audio inpaint: keep this audio except the interval below, which is regenerated. Needs AV mode." />
								<FormField fieldPath="inference.audio_inpaint_interval" value={s.audio_inpaint_interval || ''} oninput={(e) => update('audio_inpaint_interval', e.target.value)} placeholder="start,end" tooltip="Seconds interval of audio to regenerate." />
							</div>
						</div>
					</FormGroup>
				{/if}

				{#if $advancedMode}
					<FormGroup title="Decode">
						<div class="space-y-2 pt-2">
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="inference.sample_disable_audio" checked={s.sample_disable_audio ?? false} onchange={(e) => update('sample_disable_audio', e.target.checked)} tooltip="Skip audio decode in AV mode" />
								<FormToggle fieldPath="inference.sample_audio_only" checked={s.sample_audio_only ?? false} onchange={(e) => update('sample_audio_only', e.target.checked)} tooltip="Output audio only" />
								<FormToggle fieldPath="inference.sample_merge_audio" checked={s.sample_merge_audio ?? false} onchange={(e) => update('sample_merge_audio', e.target.checked)} tooltip="Mux generated audio into video output" />
								<FormToggle fieldPath="inference.sample_audio_subprocess" checked={s.sample_audio_subprocess ?? true} onchange={(e) => update('sample_audio_subprocess', e.target.checked)} tooltip="Decode audio in a subprocess" />
								<FormToggle fieldPath="inference.sample_two_stage" checked={s.sample_two_stage ?? false} onchange={(e) => update('sample_two_stage', e.target.checked)} tooltip="Enable a second sampling stage using the spatial and/or temporal upsampler checkpoints provided below." />
								<FormToggle fieldPath="inference.sample_tiled_vae" checked={s.sample_tiled_vae ?? false} onchange={(e) => update('sample_tiled_vae', e.target.checked)} tooltip="Enable tiled VAE decode" />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<PathInput fieldPath="inference.spatial_upsampler_path" value={s.spatial_upsampler_path || ''} oninput={(e) => update('spatial_upsampler_path', e.target.value)} showFiles tooltip="Spatial upsampler checkpoint for two-stage decode" />
								<PathInput fieldPath="inference.temporal_upsampler_path" value={s.temporal_upsampler_path || ''} oninput={(e) => update('temporal_upsampler_path', e.target.value)} showFiles tooltip="Temporal upsampler checkpoint for two-stage decode" />
								<PathInput fieldPath="inference.distilled_lora_path" value={s.distilled_lora_path || ''} oninput={(e) => update('distilled_lora_path', e.target.value)} showFiles tooltip="Distilled LoRA for stage two" />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="inference.sample_stage2_steps" value={s.sample_stage2_steps ?? 3} oninput={(e) => update('sample_stage2_steps', Number(e.target.value || 3))} min={1} tooltip="Second-stage denoising steps" />
								<FormField type="number" fieldPath="inference.sample_stage1_distilled_lora_multiplier" value={s.sample_stage1_distilled_lora_multiplier ?? ''} oninput={(e) => update('sample_stage1_distilled_lora_multiplier', e.target.value ? Number(e.target.value) : null)} min={0} step="0.05" placeholder="Auto" tooltip="Distilled LoRA multiplier for stage 1. Auto uses 0.25 with RES 2S." />
								<FormField type="number" fieldPath="inference.sample_stage2_distilled_lora_multiplier" value={s.sample_stage2_distilled_lora_multiplier ?? ''} oninput={(e) => update('sample_stage2_distilled_lora_multiplier', e.target.value ? Number(e.target.value) : null)} min={0} step="0.05" placeholder="Auto" tooltip="Distilled LoRA multiplier for stage 2. Auto uses 0.5 with RES 2S." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="inference.sample_vae_tile_size" value={s.sample_vae_tile_size ?? 512} oninput={(e) => update('sample_vae_tile_size', Number(e.target.value || 512))} min={1} tooltip="Spatial tile size" />
								<FormField type="number" fieldPath="inference.sample_vae_tile_overlap" value={s.sample_vae_tile_overlap ?? 64} oninput={(e) => update('sample_vae_tile_overlap', Number(e.target.value || 64))} min={0} tooltip="Spatial tile overlap" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="inference.sample_vae_temporal_tile_size" value={s.sample_vae_temporal_tile_size ?? 0} oninput={(e) => update('sample_vae_temporal_tile_size', Number(e.target.value || 0))} min={0} tooltip="Temporal tile size, 0 disables temporal tiling" />
								<FormField type="number" fieldPath="inference.sample_vae_temporal_tile_overlap" value={s.sample_vae_temporal_tile_overlap ?? 8} oninput={(e) => update('sample_vae_temporal_tile_overlap', Number(e.target.value || 8))} min={0} tooltip="Temporal tile overlap" />
							</div>
						</div>
					</FormGroup>
				{/if}
				{/if}

				<FormGroup title="Output">
					<div class="space-y-2 pt-2">
						<PathInput fieldPath="inference.output_dir" value={s.output_dir || 'output'} oninput={(e) => update('output_dir', e.target.value)} tooltip="Output directory" />
						<FormField fieldPath="inference.output_name" value={s.output_name || 'ltx2_sample'} oninput={(e) => update('output_name', e.target.value)} tooltip="Output filename prefix; H3 prompt-file generation uses the output directory and names each item." />
						{#if $advancedMode}
							{#if s.model_type === 'minimax_h3'}
								<div class="grid grid-cols-2 gap-2">
									<FormField label="Learned context files" fieldPath="inference.h3_learned_contexts" value={s.h3_learned_contexts || ''} oninput={(e) => update('h3_learned_contexts', e.target.value)} placeholder="path1.safetensors path2.safetensors" tooltip="Quote paths containing spaces. Contexts are applied in order; stock ComfyUI may not reproduce combined custom conditioning." />
									<FormSelect label="Learned context composition" fieldPath="inference.h3_learned_context_composition" value={s.h3_learned_context_composition || ''} options={[{value:'',label:'Default (prepend)'}, 'prepend', 'replace']} onchange={(e) => update('h3_learned_context_composition', e.target.value || null)} />
									<FormField fieldPath="inference.h3_guide_images" value={s.h3_guide_images || ''} oninput={(e) => update('h3_guide_images', e.target.value)} placeholder="FRAME:PATH (repeat with spaces)" tooltip="Repeatable --guide_image values." />
									<FormField fieldPath="inference.h3_guide_videos" value={s.h3_guide_videos || ''} oninput={(e) => update('h3_guide_videos', e.target.value)} placeholder="FRAME:PATH (repeat with spaces)" tooltip="Repeatable --guide_video values." />
									<FormField fieldPath="inference.h3_guide_audios" value={s.h3_guide_audios || ''} oninput={(e) => update('h3_guide_audios', e.target.value)} placeholder="FRAME:PATH (repeat with spaces)" tooltip="Repeatable --guide_audio values." />
									<FormField fieldPath="inference.h3_learned_context_multipliers" value={s.h3_learned_context_multipliers || ''} oninput={(e) => update('h3_learned_context_multipliers', e.target.value)} placeholder="1.0 0.5" tooltip="One multiplier per learned context, in command-line order." />
									<FormField type="number" fieldPath="inference.h3_null_guidance_scale" value={s.h3_null_guidance_scale ?? 0} oninput={(e) => update('h3_null_guidance_scale', Number(e.target.value))} min={0} step="0.1" tooltip="Sampling-time guidance against the base checkpoint's empty-prompt branch." />
									<FormToggle fieldPath="inference.h3_inspect" checked={s.h3_inspect ?? false} onchange={(e) => update('h3_inspect', e.target.checked)} tooltip="Validate inputs and print checkpoint metadata without loading weights or generating." />
								</div>
							{/if}
							{#if s.model_type !== 'minimax_h3'}
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="inference.use_precached_sample_latents" checked={s.use_precached_sample_latents ?? false} onchange={(e) => update('use_precached_sample_latents', e.target.checked)} tooltip="Use precached latent tensors for inference" />
							</div>
							<PathInput fieldPath="inference.sample_latents_cache" value={s.sample_latents_cache || ''} oninput={(e) => update('sample_latents_cache', e.target.value)} tooltip="Path to precached latent tensors" />
							{/if}
							<FormField fieldPath="inference.extra_args" value={s.extra_args || ''} oninput={(e) => update('extra_args', e.target.value)} placeholder="--flag value --other_flag" tooltip="Extra arguments appended to the inference command. Use this for any CLI option without a dedicated dashboard control." />
						{/if}
					</div>
				</FormGroup>
			</div>
		</div>

		<!-- Controls -->
		<div class="py-4">
			<ProcessControls processType="inference" status={inferenceStatus} onStart={() => startProcess('inference')} onStop={(options) => stopProcess('inference', options)} />
		</div>

		<ProcessConsole lines={inferenceLogs} processType="inference" />
		<CommandPanel processType="inference" defaultFilename="inference.bat" />
	</div>
{/if}
