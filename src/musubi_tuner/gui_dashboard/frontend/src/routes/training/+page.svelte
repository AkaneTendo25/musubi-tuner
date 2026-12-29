<script>
	import { setContext } from 'svelte';
	import H3RunSummary from '$lib/components/H3RunSummary.svelte';
	import { uiMode } from '$lib/stores/uiMode.js';

	let searching = $state(false);
	setContext('expandForSearch', () => searching);
	import { adapterOptions, editAdapter } from '$lib/utils/h3Adapter.js';
	import FormField from '$lib/components/FormField.svelte';
	import FormCombobox from '$lib/components/FormCombobox.svelte';
	import FormSelect from '$lib/components/FormSelect.svelte';
	import FormToggle from '$lib/components/FormToggle.svelte';
	import FormGroup from '$lib/components/FormGroup.svelte';
	import PathInput from '$lib/components/PathInput.svelte';
	import CheckpointInput from '$lib/components/CheckpointInput.svelte';
	import ModelPathStatus from '$lib/components/ModelPathStatus.svelte';
	import SliderTrainingPanel from '$lib/components/SliderTrainingPanel.svelte';
	import ProcessControls from '$lib/components/ProcessControls.svelte';
	import CommandPanel from '$lib/components/CommandPanel.svelte';
	import { defaultModelDir, describeExactModelScan, effectiveGemmaRoot, effectiveGemmaSafetensors, effectiveLtx2Checkpoint } from '$lib/utils/modelPaths.js';
	import { getModelDownloadPresets, checkPathExists, scanCheckpointsWithProgress, cancelCheckpointScan, formatCheckpointScanStatus, modelDownloadTooltip } from '$lib/utils/modelDownloads.js';
	import { cancelSharedModelDownload, modelDownloadState, resumeModelDownloadPolling, startSharedModelDownload } from '$lib/stores/modelDownloads.js';
	import { projectConfig, projectLoaded, updateSection, saveProjectNow } from '$lib/stores/project.js';
	import { processStatuses, processValidation, startProcess, stopProcess, validateProcess } from '$lib/stores/processes.js';
	import { advancedMode } from '$lib/stores/uiMode.js';
	import { getModeEffectiveConditioningRecipe, recipeHasActive } from '$lib/utils/conditioningStatus.js';
	import { goto } from '$app/navigation';
	import { onMount } from 'svelte';

	function update(key, value) { updateSection('training', key, value); }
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
	const quantizedBaseModeKeys = [
		'int8_base',
		'int8_base_dynamic',
		'int8_convrot_base',
		'int8_convrot_dynamic',
		'int4_convrot_base',
		'int4_convrot_dynamic',
		'w4a4g4',
		'w4a8',
		'w4a4g8',
	];
	function updateQuantizedBaseMode(key, enabled) {
		if (enabled) {
			for (const modeKey of quantizedBaseModeKeys) {
				if (modeKey !== key) update(modeKey, false);
			}
			update('fp8_base', false);
			update('fp8_scaled', false);
			update('fp8_w8a8', false);
			update('nf4_base', false);
			update('loftq_init', false);
			update('h3_convrot_int8', false);
		}
		update(key, enabled);
	}
	function updateRemoteStageLauncher(key, value) { updateSection('remote_stage_launcher', key, value); }
	function updateRemoteStageServer(key, value) { updateSection('remote_stage_server', key, value); }
	async function startTraining() {
		await startProcess(activeTrainingProcessType);
		if (activeTrainingProcessType === 'training') await goto('/training/dashboard');
	}
	async function startRemoteStageLauncher() {
		await startProcess('remote_stage_launcher');
	}
	async function startRemoteStageServer() {
		await startProcess('remote_stage_server');
	}

	// Common optimizer presets
	const optimizerOptions = [
		'Automagic3',
		'CAdamW',
		'AdamWCWD',
		'CMuon',
		'adamw8bit',
		'adamw',
		'adafactor',
		'adagrad',
		'lion8bit',
		'lion',
		'sgd',
		'sgdnesterov',
		'rmsprop',
		'adadelta',
		'adamax',
		'prodigy',
		'ProdigyPlusScheduleFree',
		'came',
		'came8bit',
		'SinkSGD_adv',
		'SinkSGD',
		'torchao_adamw8bit',
		'torchao_adamw4bit',
		'torchao_adamwfp8',
		'torchao_adamw',
		'optimi_stableadamw',
		'optimi_adamw',
		'optimi_lion',
		'optimi_adan',
	];
	const prodigyPlusOptimizerArgs = 'betas=(0.9,0.99) beta3=None weight_decay=0.0 weight_decay_by_lr=True use_bias_correction=False d0=1e-6 d_coef=1.0 prodigy_steps=0 use_speed=False eps=1e-8 split_groups=True split_groups_mean=False factored=True factored_fp32=True use_stableadamw=True use_cautious=False use_grams=False use_adopt=False d_limiter=True stochastic_rounding=True use_schedulefree=True schedulefree_c=0.0 use_orthograd=False';
	const weightNoiseModeOptions = [
		{ value: 'none', label: 'Off' },
		{ value: 'relative', label: 'Relative' },
		{ value: 'absolute', label: 'Absolute' },
	];
	const saveStateModeOptions = [
		{ value: 'full', label: 'Full' },
		{ value: 'minimal', label: 'Minimal' },
	];
	const boundaryCodecOptions = ['none', 'int8', 'int4'];
	const remoteActivationCodecOptions = ['none', 'int8', 'int4', 'aq-int8', 'aq-int4'];
	const lycorisAlgoOptions = [
		{ value: '', label: 'Disabled' },
		{ value: 'lora', label: 'LoRA' },
		{ value: 'loha', label: 'LoHa' },
		{ value: 'lokr', label: 'LoKr' },
		{ value: 'locon', label: 'LoCon' },
		{ value: 'ia3', label: 'IA3' },
		{ value: 'full', label: 'Full' },
	];

	let t = $derived($projectConfig?.training || {});
	let research = $derived(t.model_type !== 'minimax_h3' || $uiMode === 'research');
	let adapter = $derived(adapterOptions(t.network_args));
	function setAdapter(key, value) {
		update('network_args', editAdapter(t.network_args, key, value));
	}
	let effectiveConditioningRecipe = $derived(getModeEffectiveConditioningRecipe(t));
	// A conditioning recipe is authoritative + mutually exclusive: when set, the individual
	// conditioning controls are disabled (and the command builder omits the flags it owns).
	let recipeActive = $derived(
		(t.ltx2_conditioning_config || '').trim().length > 0 ||
		recipeHasActive(effectiveConditioningRecipe)
	);
	// Only a REFERENCE recipe derives the LoRA target preset; an intrinsic-only / directional recipe
	// leaves the user's preset in effect, so the control must stay enabled for those.
	let recipeDerivesPreset = $derived(
		(t.ltx2_conditioning_config || '').trim().length > 0 ||
		(recipeHasActive(effectiveConditioningRecipe) && (
			(effectiveConditioningRecipe.video?.conditions || []).some((c) => c.type === 'reference') ||
			(effectiveConditioningRecipe.audio?.conditions || []).some((c) => c.type === 'reference')
		))
	);
	// Mirror derive_ic_lora_strategy() so a manual override can pre-seed the preset the recipe would
	// derive. '' = no introspectable inline reference recipe (an external recipe file cannot be read here).
	let recipeReferencePreset = $derived.by(() => {
		const r = effectiveConditioningRecipe;
		if (!r?.enabled) return '';
		const v = r.video || {}, a = r.audio || {};
		const vConds = v.conditions || [], aConds = a.conditions || [];
		// A modality's TOML block exists iff it has a condition or is frozen (mirrors export_conditioning_toml).
		const hasVideo = vConds.length > 0 || v.is_generated === false;
		const hasAudio = aConds.length > 0 || a.is_generated === false;
		const vHasRef = vConds.some((c) => c.type === 'reference');
		const aHasRef = aConds.some((c) => c.type === 'reference');
		const vRef = hasVideo && v.is_generated !== false && vHasRef;
		const aRef = hasAudio && a.is_generated !== false && aHasRef;
		let strat = 'none';
		if (vRef && aRef) strat = 'av_ic';
		else if (vRef && hasAudio && !aHasRef) strat = 'video_ref_only_av';
		else if (vRef && !hasAudio) strat = 'v2v';
		else if (aRef && !vHasRef) strat = 'audio_ref_ic';
		if (strat === 'none') return '';
		// Audio-only mode forces the 'audio' preset (mode precedence in resolve_ic_lora_target_preset).
		return (t.ltx2_mode || 'video') === 'audio' ? 'audio' : strat;
	});
	let rl = $derived($projectConfig?.remote_stage_launcher || {});
	let rs = $derived($projectConfig?.remote_stage_server || {});
	let sliderTrainingSelected = $derived(t.model_type === 'minimax_h3' && t.h3_training_type === 'slider');
	let activeTrainingProcessType = $derived(sliderTrainingSelected ? 'slider_training' : 'training');
	let trainingStatus = $derived($processStatuses[activeTrainingProcessType] || { state: 'idle', exit_code: null });
	let remoteStageLauncherStatus = $derived($processStatuses.remote_stage_launcher || { state: 'idle', exit_code: null });
	let remoteStageServerStatus = $derived($processStatuses.remote_stage_server || { state: 'idle', exit_code: null });
	let remoteStageEnabled = $derived(Boolean(t.ltx2_remote_stage));
	let trainingValidation = $derived($processValidation[activeTrainingProcessType] || { ok: true, summary: '', errors: [], warnings: [], field_errors: {}, field_warnings: {} });
	let remoteStageLauncherValidation = $derived($processValidation.remote_stage_launcher || { ok: true, summary: '', errors: [], warnings: [], field_errors: {}, field_warnings: {} });
	let remoteStageServerValidation = $derived($processValidation.remote_stage_server || { ok: true, summary: '', errors: [], warnings: [], field_errors: {}, field_warnings: {} });
	let hasValidationIssues = $derived((trainingValidation.errors?.length || 0) > 0 || (trainingValidation.warnings?.length || 0) > 0);
	let hasRemoteStageLauncherValidationIssues = $derived(remoteStageEnabled && ((remoteStageLauncherValidation.errors?.length || 0) > 0 || (remoteStageLauncherValidation.warnings?.length || 0) > 0));
	let hasRemoteStageServerValidationIssues = $derived(remoteStageEnabled && ((remoteStageServerValidation.errors?.length || 0) > 0 || (remoteStageServerValidation.warnings?.length || 0) > 0));
	let hasDatasetValidationErrors = $derived((trainingValidation.errors || []).some((issue) => issue.page === 'dataset'));
	let validationTimer = null;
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

	onMount(async () => {
		try {
			const res = await fetch('/api/fs/cwd');
			if (res.ok) cwd = (await res.json()).cwd || '';
		} catch {}
		try {
			downloadPresets = await getModelDownloadPresets();
		} catch {}
		resumeModelDownloadPolling();
		return () => {
			if (ltxScanJobId) cancelCheckpointScan(ltxScanJobId).catch(() => {});
			if (gemmaScanJobId) cancelCheckpointScan(gemmaScanJobId).catch(() => {});
			if (gemmaSafetensorsScanJobId) cancelCheckpointScan(gemmaSafetensorsScanJobId).catch(() => {});
		};
	});

	let modelDir = $derived(defaultModelDir(cwd, $projectConfig));
	let resolvedLtx = $derived(effectiveLtx2Checkpoint(cwd, $projectConfig, t.ltx2_checkpoint || ''));
	let activeGemmaSafetensors = $derived(effectiveGemmaSafetensors($projectConfig, t.gemma_safetensors || '', t.gemma_root || ''));
	let gemmaRootDisabled = $derived(Boolean(t.gemma_safetensors));
	let resolvedGemma = $derived(effectiveGemmaRoot(cwd, $projectConfig, t.gemma_root || '', t.gemma_safetensors || ''));
	let scanTargetGemmaRoot = $derived(effectiveGemmaRoot(cwd, $projectConfig, t.gemma_root || '', ''));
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
		await startSharedModelDownload({ preset, targetPath, modelDir, section: 'training' });
	}

	async function stopDownload() {
		await cancelSharedModelDownload();
	}

	function optimizerAlias(value) {
		return String(value || '').toLowerCase().replace(/[-_\s]/g, '');
	}

	function isProdigyPlusOptimizer(value) {
		const alias = optimizerAlias(value);
		return alias === 'pplus' || alias === 'prodigyplus' || alias === 'prodigyplusschedulefree';
	}

	function isAutomagic3Optimizer(value) {
		const alias = optimizerAlias(value);
		return alias === 'automagic3' || alias === 'automagicv3';
	}

	function applyRecommendedOptimizerArgs() {
		if (isAutomagic3Optimizer(t.optimizer_type)) {
			update('optimizer_type', 'Automagic3');
			update('optimizer_args', 'fused=False weight_decay=0.0001');
			update('learning_rate', 1e-4);
			update('lr_scheduler', 'constant');
			update('lr_warmup_steps', 0);
			update('lr_decay_steps', 0);
			update('max_grad_norm', 0.0);
		} else if (isProdigyPlusOptimizer(t.optimizer_type)) {
			update('optimizer_type', 'ProdigyPlusScheduleFree');
			update('optimizer_args', prodigyPlusOptimizerArgs);
			update('learning_rate', 1.0);
			update('lr_scheduler', 'constant');
			update('lr_warmup_steps', 0);
			update('lr_decay_steps', 0);
			update('max_grad_norm', 0.0);
		}
	}

	function fieldError(field) {
		return trainingValidation.field_errors?.[field]?.[0] || '';
	}

	function fieldInvalid(field) {
		return Boolean(fieldError(field));
	}
	function enableLycorisMode() {
		if (!String(t.network_module || '').toLowerCase().includes('lycoris')) {
			update('network_module', 'lycoris.kohya');
		}
		if ((t.lora_target_preset || 't2v') !== 'lycoris') {
			update('lora_target_preset', 'lycoris');
		}
	}
	function updateLoraTargetPreset(value) {
		update('lora_target_preset', value);
		if (value === 'lycoris') enableLycorisMode();
	}
	function enableManualPreset() {
		update('lora_target_preset_manual', true);
		// Seed with the preset the recipe would have derived, so manual mode starts from the sensible value.
		if (recipeReferencePreset && (t.lora_target_preset || 't2v') !== recipeReferencePreset) {
			updateLoraTargetPreset(recipeReferencePreset);
		}
	}
	function disableManualPreset() {
		update('lora_target_preset_manual', false);
	}
	function updateLycorisAlgo(value) {
		update('lycoris_algo', value);
		if (value) enableLycorisMode();
	}
	function updateLycorisConfig(value) {
		update('lycoris_config', value);
		if (value) enableLycorisMode();
	}

	function remoteFieldError(field) {
		if (!remoteStageEnabled) return '';
		return remoteStageServerValidation.field_errors?.[field]?.[0] || '';
	}

	function remoteFieldInvalid(field) {
		return Boolean(remoteFieldError(field));
	}

	$effect(() => {
		if (!$projectLoaded || !$projectConfig) return;

		clearTimeout(validationTimer);
		const configSnapshot = $projectConfig;
		validationTimer = setTimeout(() => {
			const processType = configSnapshot.training?.model_type === 'minimax_h3' && configSnapshot.training?.h3_training_type === 'slider'
				? 'slider_training'
				: 'training';
			validateProcess(processType, configSnapshot).catch(() => {});
			if (configSnapshot.training?.ltx2_remote_stage) {
				validateProcess('remote_stage_launcher', configSnapshot).catch(() => {});
				validateProcess('remote_stage_server', configSnapshot).catch(() => {});
			}
		}, 250);

		return () => clearTimeout(validationTimer);
	});
</script>

{#snippet learnedContextFields(basic = false)}
	<FormField fieldPath="training.h3_learned_context_init_prompt" value={t.h3_learned_context_init_prompt || ''} oninput={(e) => update('h3_learned_context_init_prompt', e.target.value)} placeholder="Semantic initializer prompt" tooltip="Encode this prompt once with frozen Qwen and train its complete hidden-state sequence. Set either this field or an existing checkpoint, not both." invalid={fieldInvalid('training.h3_learned_context_init_prompt')} error={fieldError('training.h3_learned_context_init_prompt')} />
	<PathInput fieldPath="training.h3_learned_context_init" value={t.h3_learned_context_init || ''} oninput={(e) => update('h3_learned_context_init', e.target.value)} showFiles placeholder="Existing learned context checkpoint" tooltip="Continue training a post-Qwen H3 context. Multimodal composition requires our inference; stock ComfyUI supports the text-only Load Conditioning path. Set either this field or a prompt, not both." />
	<div class={basic ? 'sm:col-span-2' : 'grid grid-cols-2 gap-2'}>
		{#if !basic}
			<FormSelect fieldPath="training.h3_learned_context_composition" value={t.h3_learned_context_composition || 'prepend'} options={[{value:'prepend',label:'Prepend to captions'},{value:'replace',label:'Replace captions'}]} onchange={(e) => update('h3_learned_context_composition', e.target.value)} tooltip="Prepend preserves each dataset caption and is normally best for transferable concepts; replace substitutes text rows while keeping visual conditioning rows." />
		{/if}
		<FormField label="Context learning rate" type="number" fieldPath="training.h3_learned_context_learning_rate" value={t.h3_learned_context_learning_rate ?? 0.0001} oninput={(e) => update('h3_learned_context_learning_rate', Number(e.target.value))} min={0} step="any" tooltip="Dedicated learning rate for the learned context. It does not alter the saved LoRA learning-rate setting." invalid={fieldInvalid('training.h3_learned_context_learning_rate')} error={fieldError('training.h3_learned_context_learning_rate')} />
	</div>
{/snippet}

{#if !$projectLoaded}
	<div class="text-center py-16" style="color: var(--text-muted);">
		<p>No project loaded. Go to <a href="/" style="color: var(--accent);">Project</a> to create or load one.</p>
	</div>
{:else}
	<div class="space-y-4">
		{#if t.model_type === 'minimax_h3'}
			<H3RunSummary validation={trainingValidation} bind:searching />
		{/if}
		{#if t.model_type === 'minimax_h3' && !$advancedMode}
			<div class="grid xl:grid-cols-2 gap-4">
				<FormGroup title="Model and data">
					<div class="grid sm:grid-cols-2 gap-3 pt-3">
						<FormSelect label="Training method" fieldPath="training.h3_training_type" value={t.h3_training_type || 'lora'} options={[{value:'lora',label:'LoRA adapter'},{value:'learned_context',label:'Learned context'},{value:'slider',label:'Slider LoRA'}]} onchange={(e) => update('h3_training_type', e.target.value)} tooltip="Train a normal H3 LoRA, freeze H3 and learn a Qwen context tensor, or train a controllable slider LoRA." />
						<FormSelect label="Conditioning mode" fieldPath="training.h3_training_mode" value={t.h3_training_mode || 'fl2va'} options={['fl2va', 'ref2va', 'ref2va_omni']} onchange={(e) => update('h3_training_mode', e.target.value)} tooltip="FL2VA, strict reference conditioning, or experimental zero-or-more-reference training" />
						<PathInput label="H3 model checkpoint" fieldPath="training.h3_model" value={t.h3_model || ''} oninput={(e) => update('h3_model', e.target.value)} showFiles tooltip="MiniMax H3 DiT checkpoint" invalid={fieldInvalid('training.h3_model')} error={fieldError('training.h3_model')} />
						<PathInput label="Dataset config" fieldPath="training.dataset_config" value={t.dataset_config || ''} oninput={(e) => update('dataset_config', e.target.value)} showFiles tooltip="Optional dataset TOML path passed as --dataset_config instead of the dashboard-generated dataset config. Leave blank to use dashboard datasets." />
					</div>
				</FormGroup>
				<FormGroup title="Training">
					<div class="grid sm:grid-cols-2 gap-3 pt-3">
						{#if t.h3_training_type === 'learned_context'}
							{@render learnedContextFields(true)}
						{:else}
							{#if sliderTrainingSelected}
								<div class="sm:col-span-2">
									<SliderTrainingPanel />
								</div>
							{:else}
								<FormField type="number" label="LoRA rank" fieldPath="training.network_dim" value={t.network_dim ?? 32} oninput={(e) => update('network_dim', e.target.value ? Number(e.target.value) : null)} min={1} tooltip="MiniMax H3 LoRA rank" />
								<FormField type="number" label="LoRA alpha" fieldPath="training.network_alpha" value={t.network_alpha ?? 32} oninput={(e) => update('network_alpha', Number(e.target.value))} min={0} step="0.1" tooltip="MiniMax H3 LoRA alpha" />
							{/if}
							<FormField type="number" fieldPath="training.learning_rate" value={t.learning_rate ?? 2e-6} oninput={(e) => update('learning_rate', Number(e.target.value))} step="any" tooltip="Learning rate" />
						{/if}
						<FormField type="number" fieldPath="training.gradient_accumulation_steps" value={t.gradient_accumulation_steps ?? 1} oninput={(e) => update('gradient_accumulation_steps', Number(e.target.value))} min={1} tooltip="Gradient accumulation" />
						<FormField type="number" fieldPath="training.max_train_steps" value={t.max_train_steps ?? 1600} oninput={(e) => update('max_train_steps', Number(e.target.value))} min={1} tooltip="Total training steps" />
						<FormField type="number" fieldPath="training.max_train_epochs" value={t.max_train_epochs ?? ''} oninput={(e) => update('max_train_epochs', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Epochs (overrides steps)" />
					</div>
				</FormGroup>
				<FormGroup title="Output">
					<div class="grid sm:grid-cols-2 gap-3 pt-3">
						<PathInput fieldPath="training.output_dir" value={t.output_dir || ''} oninput={(e) => update('output_dir', e.target.value)} tooltip="Checkpoint save directory" invalid={fieldInvalid('training.output_dir')} error={fieldError('training.output_dir')} />
						<FormField fieldPath="training.output_name" value={t.output_name ?? 'minimax_h3_lora'} oninput={(e) => update('output_name', e.target.value)} tooltip="Checkpoint filename" />
						<FormField type="number" fieldPath="training.save_every_n_epochs" value={t.save_every_n_epochs ?? ''} oninput={(e) => update('save_every_n_epochs', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Save every N epochs" />
						<FormField type="number" fieldPath="training.save_every_n_steps" value={t.save_every_n_steps ?? ''} oninput={(e) => update('save_every_n_steps', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Save every N steps" />
					</div>
				</FormGroup>
				<FormGroup title="Sampling">
					<div class="grid sm:grid-cols-2 gap-3 pt-3">
						<FormField type="number" fieldPath="training.sample_every_n_steps" value={t.sample_every_n_steps ?? ''} oninput={(e) => update('sample_every_n_steps', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Generate an H3 validation sample every N steps" />
						<FormField type="number" fieldPath="training.sample_every_n_epochs" value={t.sample_every_n_epochs ?? ''} oninput={(e) => update('sample_every_n_epochs', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Generate an H3 validation sample every N epochs" />
					</div>
				</FormGroup>
			</div>
		{:else}
		<!-- Two-column layout -->
		<div class="grid grid-cols-1 xl:grid-cols-2 gap-4">
			<!-- Left column -->
			<div class="space-y-3">
				<FormGroup title="Model">
					<div class="space-y-2 pt-2">

						{#if t.model_type === 'minimax_h3'}
							<PathInput label="Dataset config" fieldPath="training.dataset_config" value={t.dataset_config || ''} oninput={(e) => update('dataset_config', e.target.value)} showFiles tooltip="Optional dataset TOML path passed as --dataset_config instead of the dashboard-generated dataset config. Leave blank to use dashboard datasets." />
							<p class="text-sm" style="color:var(--text-secondary)">Training precision · BF16</p>
								<FormSelect fieldPath="training.vae_dtype" value={t.vae_dtype || ''} options={[{ value: '', label: 'Default' }, 'bfloat16', 'float16', 'float32']} onchange={(e) => update('vae_dtype', e.target.value || null)} tooltip="Optional VAE dtype passed to the trainer." />
							<PathInput label="H3 model checkpoint" fieldPath="training.h3_model" value={t.h3_model || ''} oninput={(e) => update('h3_model', e.target.value)} showFiles tooltip="MiniMax H3 DiT checkpoint" invalid={fieldInvalid('training.h3_model')} error={fieldError('training.h3_model')} />
							<FormSelect label="Training method" fieldPath="training.h3_training_type" value={t.h3_training_type || 'lora'} options={[{value:'lora',label:'LoRA adapter'},{value:'learned_context',label:'Learned context'},{value:'slider',label:'Slider LoRA'}]} onchange={(e) => update('h3_training_type', e.target.value)} tooltip="Train a normal H3 LoRA, freeze H3 and learn a Qwen context tensor, or train a controllable slider LoRA." />
							<div class="grid grid-cols-2 gap-2">
							<FormSelect label="Conditioning mode" fieldPath="training.h3_training_mode" value={t.h3_training_mode || 'fl2va'} options={['fl2va', 'ref2va', 'ref2va_omni']} onchange={(e) => update('h3_training_mode', e.target.value)} tooltip="FL2VA, strict reference conditioning, or experimental zero-or-more-reference training" />
							<FormToggle label="One-frame images" fieldPath="training.h3_one_frame" checked={t.h3_one_frame ?? false} onchange={(e) => update('h3_one_frame', e.target.checked)} tooltip="Accept caches created with one-frame image mode, including ordered timed FL2VA controls." />
								<FormSelect fieldPath="training.h3_loss_balance" value={t.h3_loss_balance || 'modality'} options={['modality', 'token']} onchange={(e) => update('h3_loss_balance', e.target.value)} tooltip="Balance video and audio loss by modality or token count" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="training.h3_video_loss_weight" value={t.h3_video_loss_weight ?? 1} oninput={(e) => update('h3_video_loss_weight', Number(e.target.value || 1))} min={0} step="0.1" tooltip="Video loss weight" />
								<FormField type="number" fieldPath="training.h3_audio_loss_weight" value={t.h3_audio_loss_weight ?? 1} oninput={(e) => update('h3_audio_loss_weight', Number(e.target.value || 1))} min={0} step="0.1" tooltip="Audio loss weight" />
							</div>
							<FormField label="Spatial Density Jitter" type="number" fieldPath="training.h3_spatial_density_jitter" value={t.h3_spatial_density_jitter ?? 0} oninput={(e) => update('h3_spatial_density_jitter', Number(e.target.value))} min={0} step="0.05" tooltip="Perturb spatial RoPE density each step; 0 disables it. Enable only as an explicit regularizer." invalid={fieldInvalid('training.h3_spatial_density_jitter')} error={fieldError('training.h3_spatial_density_jitter')} />
							{#if $advancedMode}
								<div class="h3-control-cluster">
									<div class="h3-control-cluster-title">{research ? 'Conditioning curriculum' : 'Conditioning'}</div>
									<div class="grid grid-cols-1 md:grid-cols-2 gap-2">
										<FormSelect fieldPath="training.h3_observed_modality" value={t.h3_observed_modality || ''} options={[{value:'',label:'Joint video + audio'},{value:'video',label:'Observe video · train audio'},{value:'audio',label:'Observe audio · train video'},{value:'random',label:'Random task each step'}]} onchange={(e) => update('h3_observed_modality', e.target.value || null)} tooltip="Train joint generation, Foley, audio-driven video, or randomly mix all three tasks" />
										<FormField type="number" fieldPath="training.h3_caption_dropout_rate" value={t.h3_caption_dropout_rate ?? 0} oninput={(e) => update('h3_caption_dropout_rate', Number(e.target.value || 0))} min={0} max={1} step="0.05" tooltip="Probability of using cached empty conditioning; requires Cache Guidance Empty" />
									<FormField type="number" fieldPath="training.h3_frame_sigma_jitter" value={t.h3_frame_sigma_jitter ?? 0} oninput={(e) => update('h3_frame_sigma_jitter', Number(e.target.value || 0))} min={0} max={1} step="0.01" tooltip="Spread per-frame noise positions around the shared schedule. Incompatible with observed-modality, extension, keyframe, and masked conditioning." />
									{#if research}
									<FormField type="number" fieldPath="training.h3_timestep_focus_probability" value={t.h3_timestep_focus_probability ?? 0} oninput={(e) => update('h3_timestep_focus_probability', Number(e.target.value || 0))} min={0} max={1} step="0.05" tooltip="Optional share of video/AV timesteps sampled from the focus band. Zero preserves the native uniform schedule; image batches keep their resolution-aware schedule." />
									<FormField type="number" fieldPath="training.h3_timestep_focus_min" value={t.h3_timestep_focus_min ?? 0.4} oninput={(e) => update('h3_timestep_focus_min', Number(e.target.value))} min={0} max={1} step="0.05" tooltip="Lower edge of the unshifted video/AV base-sigma focus band." />
									<FormField type="number" fieldPath="training.h3_timestep_focus_max" value={t.h3_timestep_focus_max ?? 0.8} oninput={(e) => update('h3_timestep_focus_max', Number(e.target.value))} min={0} max={1} step="0.05" tooltip="Upper edge of the unshifted video/AV base-sigma focus band." />
									{/if}
										<FormField type="number" fieldPath="training.h3_image_flow_shift" value={t.h3_image_flow_shift ?? ''} oninput={(e) => update('h3_image_flow_shift', e.target.value ? Number(e.target.value) : null)} min={0} step="0.1" placeholder="Automatic" tooltip="Optional image-batch flow-shift override" />
										<FormField type="number" fieldPath="training.h3_shift_video" value={t.h3_shift_video ?? 12} oninput={(e) => update('h3_shift_video', Number(e.target.value || 12))} min={0} step="0.1" tooltip="Released H3 video flow shift" />
										<FormField type="number" fieldPath="training.h3_shift_audio" value={t.h3_shift_audio ?? 3} oninput={(e) => update('h3_shift_audio', Number(e.target.value || 3))} min={0} step="0.1" tooltip="Released H3 audio flow shift" />
										<FormField type="number" fieldPath="training.h3_extension_video_frames" value={t.h3_extension_video_frames ?? 0} oninput={(e) => update('h3_extension_video_frames', Number(e.target.value || 0))} min={0} tooltip="Leading latent video frames observed as extension context" />
										<FormField type="number" fieldPath="training.h3_extension_audio_latents" value={t.h3_extension_audio_latents ?? 0} oninput={(e) => update('h3_extension_audio_latents', Number(e.target.value || 0))} min={0} tooltip="Leading audio latents observed as extension context" />
										<FormSelect fieldPath="training.h3_extension_route" value={t.h3_extension_route || 'condition_rows'} options={['condition_rows', 'per_row_sigma']} onchange={(e) => update('h3_extension_route', e.target.value)} tooltip="How observed extension context is represented" />
										<FormField type="number" fieldPath="training.h3_extension_probability" value={t.h3_extension_probability ?? 1} oninput={(e) => update('h3_extension_probability', Number(e.target.value || 1))} min={0} max={1} step="0.05" disabled={!(t.h3_extension_video_frames || t.h3_extension_audio_latents)} tooltip="Train the extension recipe on this synchronized fraction of steps; the rest train the plain objective. With masking also configured the two probabilities must not exceed 1 together." invalid={fieldInvalid('training.h3_extension_probability')} error={fieldError('training.h3_extension_probability')} />
									<FormField type="number" fieldPath="training.reference_image_short_edge" value={t.reference_image_short_edge ?? 2048} oninput={(e) => updateH3ReferenceShortEdge(Number(e.target.value || 2048))} min={64} step={8} tooltip="Shared reference-image size for caching, training, and inference. Changing it here updates all three stages." />
									<FormField type="number" fieldPath="training.reference_video_short_edge" value={t.reference_video_short_edge ?? 768} oninput={(e) => updateH3ReferenceVideoSizing('short_edge', Number(e.target.value || 768))} min={16} step={16} tooltip="Shared reference-video short edge. Lower values reduce Ref2VA compute and VRAM." />
									<FormField type="number" fieldPath="training.reference_video_max_pixels" value={t.reference_video_max_pixels ?? 1032192} oninput={(e) => updateH3ReferenceVideoSizing('max_pixels', Number(e.target.value || 1032192))} min={256} step={256} tooltip="Shared maximum pixels per reference-video frame." />
									</div>
								</div>
								{#if research}
								<div class="h3-control-cluster">
									<div class="h3-control-cluster-title">Temporal representation alignment</div>
									<div class="grid grid-cols-1 md:grid-cols-2 gap-2">
										<FormToggle label="Enable H3 CREPA" fieldPath="training.crepa" checked={t.crepa ?? false} onchange={(e) => update('crepa', e.target.checked)} tooltip="Align temporal representations between H3 student and teacher blocks" />
										<FormSelect fieldPath="training.crepa_mode" value={t.crepa_mode || 'backbone'} options={['backbone', 'dino']} onchange={(e) => update('crepa_mode', e.target.value)} disabled={!t.crepa} />
										<FormField type="number" fieldPath="training.crepa_student_block_idx" value={t.crepa_student_block_idx ?? 16} oninput={(e) => update('crepa_student_block_idx', Number(e.target.value || 16))} min={0} max={49} disabled={!t.crepa} />
										<FormField type="number" fieldPath="training.h3_crepa_teacher_block_idx" value={t.h3_crepa_teacher_block_idx ?? 33} oninput={(e) => update('h3_crepa_teacher_block_idx', Number(e.target.value || 33))} min={0} max={49} disabled={!t.crepa || t.crepa_mode !== 'backbone'} />
										<FormField type="number" fieldPath="training.crepa_lambda" value={t.crepa_lambda ?? 0.1} oninput={(e) => update('crepa_lambda', Number(e.target.value || 0.1))} min={0} step="0.01" disabled={!t.crepa} />
										<FormField fieldPath="training.crepa_args" value={t.crepa_args || ''} oninput={(e) => update('crepa_args', e.target.value)} placeholder="tau=1.0 num_neighbors=2" disabled={!t.crepa} tooltip="Additional H3 CREPA KEY=VALUE options" />
									</div>
								</div>
								{/if}
								<div class="h3-control-cluster">
									<div class="h3-control-cluster-title">Keyframes and masks</div>
									<div class="grid grid-cols-1 md:grid-cols-2 gap-2">
										<FormField fieldPath="training.h3_keyframe_anchors" value={t.h3_keyframe_anchors || ''} oninput={(e) => update('h3_keyframe_anchors', e.target.value)} placeholder="first,last or 0,11,21" tooltip="Clean conditioning frames used as interpolation anchors" />
										<FormField type="number" fieldPath="training.h3_keyframe_random_count" value={t.h3_keyframe_random_count ?? 0} oninput={(e) => update('h3_keyframe_random_count', Number(e.target.value || 0))} min={0} tooltip="Random conditioning frames drawn each step" />
										<FormField fieldPath="training.h3_guide_specs" value={t.h3_guide_specs || ''} oninput={(e) => update('h3_guide_specs', e.target.value)} placeholder="0:2:4;21:0:8" tooltip="Ref2VA pixel-start:video-latents:audio-latents guides. Visual starts use VAE boundaries; audio starts are multiples of 3 pixel frames." invalid={fieldInvalid('training.h3_guide_specs')} error={fieldError('training.h3_guide_specs')} />
										<FormSelect fieldPath="training.h3_mask_mode" value={t.h3_mask_mode || 'off'} options={['off', 'box', 'border', 'segment', 'dataset']} onchange={(e) => update('h3_mask_mode', e.target.value)} tooltip="Procedural H3 inpaint, outpaint, or temporal mask. Dataset instead reads the region authored by each dataset's conditioning mask directory." invalid={fieldInvalid('training.h3_mask_mode')} error={fieldError('training.h3_mask_mode')} />
									<FormToggle fieldPath="training.h3_mask_audio" checked={t.h3_mask_audio ?? false} onchange={(e) => update('h3_mask_audio', e.target.checked)} tooltip="Mask a contiguous audio span. This can be used alone or alongside a video mask." />
									<FormField type="number" fieldPath="training.h3_mask_min_fraction" value={t.h3_mask_min_fraction ?? 0.25} oninput={(e) => update('h3_mask_min_fraction', Number(e.target.value))} min={0} max={1} step="0.05" disabled={(t.h3_mask_mode === 'off' || t.h3_mask_mode === 'dataset') && !t.h3_mask_audio} />
									<FormField type="number" fieldPath="training.h3_mask_max_fraction" value={t.h3_mask_max_fraction ?? 0.75} oninput={(e) => update('h3_mask_max_fraction', Number(e.target.value))} min={0} max={1} step="0.05" disabled={(t.h3_mask_mode === 'off' || t.h3_mask_mode === 'dataset') && !t.h3_mask_audio} />
									<FormField type="number" fieldPath="training.h3_mask_probability" value={t.h3_mask_probability ?? 1} oninput={(e) => update('h3_mask_probability', Number(e.target.value || 1))} min={0} max={1} step="0.05" disabled={t.h3_mask_mode === 'off' && !t.h3_mask_audio} tooltip="Train the masked recipe on this synchronized fraction of steps; the rest train the plain objective. With extension also configured the two probabilities must not exceed 1 together." invalid={fieldInvalid('training.h3_mask_probability')} error={fieldError('training.h3_mask_probability')} />
									</div>
								</div>
								{#if research}
								<div class="grid grid-cols-1 md:grid-cols-2 gap-2">
									<FormField type="number" fieldPath="training.h3_guidance_distillation_scale" value={t.h3_guidance_distillation_scale ?? ''} oninput={(e) => update('h3_guidance_distillation_scale', e.target.value ? Number(e.target.value) : null)} min={1.01} step="0.1" placeholder="Optional" tooltip="Enable two-pass guidance-consistent training at this target scale" />
									<FormField fieldPath="training.h3_guidance_scale_range" value={t.h3_guidance_scale_range || ''} oninput={(e) => update('h3_guidance_scale_range', e.target.value)} placeholder="e.g. 2.5,3.5" disabled={t.h3_guidance_distillation_scale != null} tooltip="Draw the guidance scale uniformly in LOWER,UPPER per sample and step instead of pinning one value. Replaces the single distillation scale; 1 &lt; LOWER ≤ UPPER." invalid={fieldInvalid('training.h3_guidance_scale_range')} error={fieldError('training.h3_guidance_scale_range')} />
										<FormField type="number" fieldPath="training.h3_guidance_distillation_probability" value={t.h3_guidance_distillation_probability ?? 1} oninput={(e) => update('h3_guidance_distillation_probability', Number(e.target.value || 1))} min={0.01} max={1} step="0.05" disabled={!(t.h3_guidance_distillation_scale > 1) && !t.h3_guidance_scale_range} tooltip="Run the guidance empty forward on this fraction of steps. Active losses are scaled automatically by 1/probability; 0.25–0.5 is the recommended faster range." invalid={fieldInvalid('training.h3_guidance_distillation_probability')} error={fieldError('training.h3_guidance_distillation_probability')} />
									<FormSelect fieldPath="training.h3_guidance_loss_form" value={t.h3_guidance_loss_form || 'normalized'} options={['normalized', 'contrastive']} onchange={(e) => update('h3_guidance_loss_form', e.target.value)} tooltip="Contrastive directly supervises the extrapolated guided target; normalized has the same optimum with normalized gradients" />
									<FormSelect fieldPath="training.h3_guidance_loss_schedule" value={t.h3_guidance_loss_schedule || 'sigma'} options={['sigma', 'constant']} onchange={(e) => update('h3_guidance_loss_schedule', e.target.value)} tooltip="Sigma decays guidance toward 1 at the clean endpoint; constant uses the configured scale everywhere" />
									<FormSelect fieldPath="training.h3_guidance_null_source" value={t.h3_guidance_null_source || 'live'} options={['live', 'frozen']} onchange={(e) => update('h3_guidance_null_source', e.target.value)} disabled={!(t.h3_guidance_distillation_scale > 1) && !t.h3_guidance_scale_range} tooltip="Live evaluates the null branch with the trainable adapter active; frozen disables the adapter for that forward so the guidance correction inverts a fixed base field" invalid={fieldInvalid('training.h3_guidance_null_source')} error={fieldError('training.h3_guidance_null_source')} />
									<FormToggle fieldPath="training.h3_guidance_cfg_zero" checked={t.h3_guidance_cfg_zero ?? false} onchange={(e) => update('h3_guidance_cfg_zero', e.target.checked)} disabled={!(t.h3_guidance_distillation_scale > 1) && !t.h3_guidance_scale_range} tooltip="CFG-Zero* rescale: project the null branch onto the conditional field per sample and modality before the guidance form is applied" />
									<FormField type="number" fieldPath="training.h3_base_preservation_loss_weight" value={t.h3_base_preservation_loss_weight ?? 0} oninput={(e) => update('h3_base_preservation_loss_weight', Number(e.target.value || 0))} min={0} step="0.01" tooltip="Penalize drift from the frozen base prediction; 0.02 is the recommended starting value and adds one no-grad transformer forward on active batches" invalid={fieldInvalid('training.h3_base_preservation_loss_weight')} error={fieldError('training.h3_base_preservation_loss_weight')} />
									<FormField type="number" fieldPath="training.h3_base_preservation_probability" value={t.h3_base_preservation_probability ?? 1} oninput={(e) => update('h3_base_preservation_probability', Number(e.target.value || 1))} min={0.01} max={1} step="0.05" disabled={!(t.h3_base_preservation_loss_weight > 0)} tooltip="Run the frozen-base forward on this fraction of batches. Active losses are scaled automatically by 1/probability; 0.25–0.5 is the recommended faster range." invalid={fieldInvalid('training.h3_base_preservation_probability')} error={fieldError('training.h3_base_preservation_probability')} />
									<FormToggle label="Fuse Frozen Teachers" fieldPath="training.h3_fuse_frozen_teachers" checked={t.h3_fuse_frozen_teachers ?? false} onchange={(e) => update('h3_fuse_frozen_teachers', e.target.checked)} disabled={t.h3_guidance_null_source !== 'frozen' || !(t.h3_base_preservation_loss_weight > 0) || (!(t.h3_guidance_distillation_scale > 1) && !t.h3_guidance_scale_range)} tooltip="Batch the frozen empty-guidance and preservation teachers into one forward. This reduces auxiliary overhead but can raise transient teacher memory." invalid={fieldInvalid('training.h3_fuse_frozen_teachers')} error={fieldError('training.h3_fuse_frozen_teachers')} />
								</div>
								{/if}
								<PathInput fieldPath="training.h3_overlay_weights" value={t.h3_overlay_weights || ''} oninput={(e) => update('h3_overlay_weights', e.target.value)} showFiles tooltip="Optional frozen LoRA kept live on top of the base by default: never merged, never trained, never saved into the trained adapter. Works with an INT8 ConvRot base, where merging would have to requantize." />
								<div class="grid grid-cols-2 gap-2">
									<FormField type="number" fieldPath="training.h3_overlay_weights_multiplier" value={t.h3_overlay_weights_multiplier ?? 1} oninput={(e) => update('h3_overlay_weights_multiplier', Number(e.target.value || 1))} step="0.05" disabled={!t.h3_overlay_weights} tooltip="Strength of the live overlay LoRA (default 1.0)." invalid={fieldInvalid('training.h3_overlay_weights_multiplier')} error={fieldError('training.h3_overlay_weights_multiplier')} />
									<FormToggle label="Training Only" fieldPath="training.h3_overlay_training_only" checked={t.h3_overlay_training_only ?? false} onchange={(e) => update('h3_overlay_training_only', e.target.checked)} disabled={!t.h3_overlay_weights} tooltip="Keep the frozen overlay active for training and, unless Validate Without Overlay is enabled, data-loss validation, but turn it off for previews. The overlay is always excluded from the saved LoRA." invalid={fieldInvalid('training.h3_overlay_training_only')} error={fieldError('training.h3_overlay_training_only')} />
									<FormToggle label="Validate Without Overlay" fieldPath="training.h3_validate_without_overlay" checked={t.h3_validate_without_overlay ?? false} onchange={(e) => update('h3_validate_without_overlay', e.target.checked)} disabled={!t.h3_overlay_training_only} tooltip="Disable the overlay for the whole validation pass, data loss included, so validation metrics and the field and rollout probes describe the learned LoRA on the original checkpoint." invalid={fieldInvalid('training.h3_validate_without_overlay')} error={fieldError('training.h3_validate_without_overlay')} />
								</div>
								{#if t.dataset_manifest}
									<PathInput fieldPath="training.dataset_manifest" value={t.dataset_manifest} oninput={(e) => update('dataset_manifest', e.target.value)} showFiles tooltip="H3 does not support dataset manifests. Clear this value and use a dataset config." invalid={true} error="Clear this unsupported H3 manifest." />
								{/if}
								{#if research}
								<PathInput fieldPath="training.config_file" value={t.config_file || ''} oninput={(e) => update('config_file', e.target.value)} showFiles tooltip="Optional trainer TOML config" />
								{/if}
							{/if}
							<div class="grid grid-cols-2 gap-2">
								<FormToggle fieldPath="training.fp8_base" checked={(t.fp8_base ?? false) || (t.fp8_scaled ?? false)} onchange={(e) => { if (e.target.checked) { update('int8_convrot_base', false); update('h3_convrot_int8', false); } update('fp8_base', e.target.checked); update('fp8_scaled', false); }} tooltip="Quantize the full H3 checkpoint to scaled FP8 while loading" />
								{#if research}
								<FormToggle label="Pruned INT8 ConvRot Base" fieldPath="training.int8_convrot_base" checked={t.int8_convrot_base ?? false} onchange={(e) => updateQuantizedBaseMode('int8_convrot_base', e.target.checked)} tooltip="Load the pruned Comfy INT8 ConvRot checkpoint and train LoRA adapters with W8A8 compute" />
								{/if}
							</div>
						{:else}
						<CheckpointInput fieldPath="training.ltx2_checkpoint" label="LTX-2 Checkpoint" value={t.ltx2_checkpoint || ''} onchange={(v) => update('ltx2_checkpoint', v)} showFiles tooltip="Path to LTX-2 checkpoint" invalid={fieldInvalid('training.ltx2_checkpoint')} error={fieldError('training.ltx2_checkpoint')} actionLabel="D" actionBusyLabel="..." actionDisabled={hasActiveDownload || ltxDownloadExists} actionTooltip={modelDownloadTooltip(downloadPresets, 'ltxav', resolvedLtx, ltxDownloadExists)} onaction={() => downloadModel('ltxav')} />
						{#if $advancedMode}
							<PathInput fieldPath="training.vae" value={t.vae || ''} oninput={(e) => update('vae', e.target.value)} showFiles tooltip="Optional separate VAE checkpoint. Leave blank to use the VAE bundled with the LTX checkpoint." />
						{/if}
						<ModelPathStatus exists={ltxDownloadExists} foundPath={foundLtxPath} disabled={hasActiveDownload} scanning={scanningLtx} scanMessage={ltxScanMessage} scanTone={ltxScanTone} onscan={scanLtx} oncancel={stopLtxScan} onusefound={(path) => update('ltx2_checkpoint', path)} />
						<CheckpointInput fieldPath="training.gemma_root" label="Gemma Root" value={t.gemma_root || ''} onchange={(v) => update('gemma_root', v)} disabled={gemmaRootDisabled} tooltip={gemmaRootDisabled ? 'Ignored while Gemma Safetensors is set' : 'Gemma text encoder directory'} invalid={fieldInvalid('training.gemma_root')} error={fieldError('training.gemma_root')} actionLabel="D" actionBusyLabel="..." actionDisabled={gemmaRootDisabled || hasActiveDownload || gemmaDownloadExists} actionTooltip={gemmaRootDisabled ? 'Gemma Safetensors is active' : modelDownloadTooltip(downloadPresets, 'gemma-unsloth', resolvedGemma, gemmaDownloadExists)} onaction={() => downloadModel('gemma-unsloth')} />
						<ModelPathStatus exists={gemmaRootDisabled || gemmaDownloadExists} foundPath={foundGemmaPath} disabled={gemmaRootDisabled || hasActiveDownload} scanning={scanningGemma} scanMessage={gemmaScanMessage} scanTone={gemmaScanTone} onscan={scanGemma} oncancel={stopGemmaScan} onusefound={(path) => { update('gemma_root', path); update('gemma_safetensors', ''); }} />
						<PathInput fieldPath="training.gemma_safetensors" value={t.gemma_safetensors || ''} oninput={(e) => update('gemma_safetensors', e.target.value)} showFiles tooltip="Single safetensors file (alternative to Gemma Root)" invalid={fieldInvalid('training.gemma_safetensors')} error={fieldError('training.gemma_safetensors')} />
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
						{#if $advancedMode}
							<PathInput fieldPath="training.dataset_manifest" value={t.dataset_manifest || ''} oninput={(e) => update('dataset_manifest', e.target.value)} showFiles tooltip="Optional manifest file. If set, training uses this instead of regenerating dataset_config.toml." invalid={fieldInvalid('training.dataset_manifest')} error={fieldError('training.dataset_manifest')} />
							<PathInput fieldPath="training.config_file" value={t.config_file || ''} oninput={(e) => update('config_file', e.target.value)} showFiles tooltip="Optional trainer TOML config passed as --config_file. Dashboard values still appear on the command line and can override config-file values." />
							<PathInput fieldPath="training.dataset_config" value={t.dataset_config || ''} oninput={(e) => update('dataset_config', e.target.value)} showFiles tooltip="Optional dataset TOML path passed as --dataset_config instead of the dashboard-generated dataset config. Leave blank to use dashboard datasets." />
						{/if}
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="training.ltx2_mode" value={t.ltx2_mode || 'video'} options={['video', 'av', 'audio']} onchange={(e) => update('ltx2_mode', e.target.value)} tooltip="Video/AV/Audio" />
							<FormSelect fieldPath="training.mixed_precision" value={t.mixed_precision || 'no'} options={['no', 'fp16', 'bf16']} onchange={(e) => update('mixed_precision', e.target.value)} tooltip="Mixed precision mode" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="training.ltx_version" value={t.ltx_version || '2.3'} options={['2.0', '2.3']} onchange={(e) => update('ltx_version', e.target.value)} tooltip="Target LTX version behavior" />
							<FormSelect fieldPath="training.ltx_version_check_mode" value={t.ltx_version_check_mode || 'warn'} options={['off', 'warn', 'error']} onchange={(e) => update('ltx_version_check_mode', e.target.value)} tooltip="Behavior when the checkpoint and selected LTX version do not match." />
						</div>
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="training.fp8_base" checked={t.fp8_base ?? false} onchange={(e) => update('fp8_base', e.target.checked)} tooltip="FP8 precision (VRAM savings)" />
							<FormToggle fieldPath="training.fp8_scaled" checked={t.fp8_scaled ?? false} onchange={(e) => update('fp8_scaled', e.target.checked)} tooltip="Scaled FP8 for stability" />
							<FormToggle fieldPath="training.flash_attn" checked={t.flash_attn ?? false} onchange={(e) => update('flash_attn', e.target.checked)} tooltip="Flash Attention 2" />
							<FormToggle fieldPath="training.sdpa" checked={t.sdpa ?? false} onchange={(e) => update('sdpa', e.target.checked)} tooltip="PyTorch SDPA attention" />
							<FormToggle fieldPath="training.gemma_load_in_8bit" checked={t.gemma_load_in_8bit ?? false} onchange={(e) => update('gemma_load_in_8bit', e.target.checked)} tooltip="8-bit quantization" />
							<FormToggle fieldPath="training.gemma_load_in_4bit" checked={t.gemma_load_in_4bit ?? false} onchange={(e) => update('gemma_load_in_4bit', e.target.checked)} tooltip="4-bit quantization" />
							<FormToggle fieldPath="training.gemma_fp8_weight_offload" checked={t.gemma_fp8_weight_offload ?? true} onchange={(e) => update('gemma_fp8_weight_offload', e.target.checked)} tooltip="For FP8 Gemma safetensors, offload FP8 linear weights to CPU RAM. Disable this to keep more weights on VRAM and reduce RAM/pagefile pressure." />
						</div>
						{#if $advancedMode}
							<FormField fieldPath="training.fp8_keep_blocks" value={t.fp8_keep_blocks || ''} oninput={(e) => update('fp8_keep_blocks', e.target.value)} placeholder="0,1,2,45" tooltip="Transformer block indices to keep in high precision when FP8 Scaled is enabled. Ranges like 0-2,45 are accepted." />
							<div class="grid grid-cols-2 gap-2">
								<FormSelect fieldPath="training.vae_dtype" value={t.vae_dtype || ''} options={[{ value: '', label: 'Default' }, 'bfloat16', 'float16', 'float32']} onchange={(e) => update('vae_dtype', e.target.value || null)} tooltip="Optional VAE dtype passed to the trainer." />
								<FormSelect fieldPath="training.gemma_bnb_4bit_quant_type" value={t.gemma_bnb_4bit_quant_type || 'nf4'} options={['nf4', 'fp4']} onchange={(e) => update('gemma_bnb_4bit_quant_type', e.target.value)} tooltip="bitsandbytes 4-bit quant type for Gemma." />
							</div>
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="training.flash3" checked={t.flash3 ?? false} onchange={(e) => update('flash3', e.target.checked)} tooltip="FlashAttention 3 backend" />
								<FormToggle label="FlashAttention 4" fieldPath="training.flash4" checked={t.flash4 ?? false} onchange={(e) => update('flash4', e.target.checked)} tooltip="H3 FlashAttention 4 backend; requires a compatible installation and GPU." />
								<FormToggle label="cuDNN Attention" fieldPath="training.cudnn_attn" checked={t.cudnn_attn ?? false} onchange={(e) => update('cudnn_attn', e.target.checked)} tooltip="PyTorch cuDNN SDPA attention backend." />
								<FormToggle fieldPath="training.sage_attn" checked={t.sage_attn ?? false} onchange={(e) => update('sage_attn', e.target.checked)} tooltip="Sage Attention backend" />
								<FormToggle fieldPath="training.xformers" checked={t.xformers ?? false} onchange={(e) => update('xformers', e.target.checked)} tooltip="xFormers attention" />
								<FormToggle fieldPath="training.gemma_bnb_4bit_disable_double_quant" checked={t.gemma_bnb_4bit_disable_double_quant ?? false} onchange={(e) => update('gemma_bnb_4bit_disable_double_quant', e.target.checked)} tooltip="Disable double quantization (4-bit)" />
								<FormToggle label="Gemma LOCAL_RANK" fieldPath="training.gemma_bnb_use_local_rank" checked={t.gemma_bnb_use_local_rank ?? false} onchange={(e) => update('gemma_bnb_use_local_rank', e.target.checked)} tooltip="Pin bitsandbytes Gemma loading to LOCAL_RANK for multi-GPU runs." />
								<FormToggle fieldPath="training.ltx2_audio_only_model" checked={t.ltx2_audio_only_model ?? false} onchange={(e) => update('ltx2_audio_only_model', e.target.checked)} tooltip="Audio-only model architecture" />
							</div>
						{/if}
						{/if}
					</div>
				</FormGroup>

				<FormGroup title={t.model_type === 'minimax_h3' && t.h3_training_type === 'learned_context' ? 'Learned Context' : t.model_type === 'minimax_h3' && t.h3_training_type === 'slider' ? 'Slider LoRA' : 'LoRA'}>
					<div class="space-y-2 pt-2">
						{#if t.model_type === 'minimax_h3' && t.h3_training_type === 'learned_context'}
							<div class="text-[11px] px-3 py-2" style="color: var(--text-secondary); background: var(--bg-elevated); border-radius: var(--radius-sm);">
								H3 and Qwen stay frozen. Qwen is loaded only once to encode a prompt initializer, then unloaded before context training begins.
							</div>
							{@render learnedContextFields()}
							{#if t.h3_learned_context_init_prompt}
								<div class="h3-control-cluster">
									<div class="h3-control-cluster-title">One-time Qwen initializer</div>
									<PathInput fieldPath="caching.h3_text_encoder" value={$projectConfig.caching?.h3_text_encoder || ''} oninput={(e) => updateSection('caching', 'h3_text_encoder', e.target.value)} showFiles tooltip="Qwen3-VL checkpoint used once to encode the initializer." invalid={fieldInvalid('caching.h3_text_encoder')} error={fieldError('caching.h3_text_encoder')} />
									<PathInput fieldPath="caching.h3_tokenizer" value={$projectConfig.caching?.h3_tokenizer || ''} oninput={(e) => updateSection('caching', 'h3_tokenizer', e.target.value)} showFiles placeholder="Bundled tokenizer when blank" tooltip="Optional H3 tokenizer directory; blank uses bundled metadata." invalid={fieldInvalid('caching.h3_tokenizer')} error={fieldError('caching.h3_tokenizer')} />
									<div class="grid grid-cols-2 gap-2">
										<FormSelect label="Qwen quantization" fieldPath="caching.h3_text_encoder_quantization" value={$projectConfig.caching?.h3_text_encoder_quantization || 'none'} options={[{value:'none',label:'BF16'},{value:'int8',label:'INT8'},{value:'nf4',label:'NF4'},{value:'nvfp4',label:'NVFP4 W4A16 · on the fly'},{value:'nvfp4_awq',label:'NVFP4/AWQ · pre-quantized'}]} onchange={(e) => updateSection('caching', 'h3_text_encoder_quantization', e.target.value)} tooltip="On-the-fly NVFP4 converts an ordinary BF16 Qwen checkpoint layer by layer and keeps BF16 activations. NVFP4/AWQ loads the released pre-quantized file." />
										<FormField label="Blocks to stream" type="number" fieldPath="caching.h3_text_encoder_blocks_to_stream" value={$projectConfig.caching?.h3_text_encoder_blocks_to_stream ?? 0} oninput={(e) => updateSection('caching', 'h3_text_encoder_blocks_to_stream', Number(e.target.value))} min={0} max={50} disabled={['int8', 'nf4'].includes($projectConfig.caching?.h3_text_encoder_quantization)} tooltip="Stream this many Qwen blocks from CPU during the one-time prompt encode. Use 50 for minimum resident Qwen VRAM. Streaming supports BF16 and both NVFP4 modes." />
									</div>
									<FormToggle label="NVFP4 scaled GEMM" fieldPath="caching.h3_nvfp4_scaled_mm" checked={$projectConfig.caching?.h3_nvfp4_scaled_mm ?? false} onchange={(e) => updateSection('caching', 'h3_nvfp4_scaled_mm', e.target.checked)} disabled={$projectConfig.caching?.h3_text_encoder_quantization !== 'nvfp4_awq'} tooltip="Use scaled NVFP4 GEMM when supported by the GPU and checkpoint." />
								</div>
							{/if}
						{:else if t.model_type === 'minimax_h3' && t.h3_training_type === 'slider'}
							<SliderTrainingPanel />
						{:else if t.model_type === 'minimax_h3'}
							<div class="grid grid-cols-2 gap-2">
								{#if research}
								{#if adapter.invalid}
									<p class="col-span-2 text-xs">Check quotes and escapes in Advanced options → Extra network args before editing the adapter.</p>
								{:else}
									<FormSelect label="Adapter" value={adapter.algo || 'lora'} options={[{value:'lora',label:'LoRA'}, {value:'lokr',label:'LoKr'}, {value:'loha',label:'LoHa'}]} onchange={(e) => setAdapter('algo', e.target.value)} tooltip="Changing adapter family removes incompatible network arguments. Review Extra network args in Advanced mode." />
									{#if adapter.algo === 'lokr'}
										<FormField type="number" label="LoKr factor" min={1} step="1" value={adapter.factor ?? adapter.fraction ?? 8} oninput={(e) => setAdapter('factor', e.target.value)} tooltip="Full-matrix LoKr ignores rank and alpha." />
									{:else if !adapter.algo || adapter.algo === 'lora'}
										<FormSelect label="NoRA" value={adapter.nora || 'off'} options={['off', 'init', 'forward']} onchange={(e) => setAdapter('nora', e.target.value)} tooltip="Normalize down-projection columns at initialization or on every forward pass." />
										<FormField label="LoRA+ learning rate ratio" type="number" min={0} step="any" value={adapter.loraplus_lr_ratio ?? ''} placeholder="Off" oninput={(e) => setAdapter('loraplus_lr_ratio', e.target.value)} />
										<FormToggle label="SDS-LoRA" checked={['true','1'].includes(adapter.sds?.toLowerCase())} onchange={(e) => setAdapter('sds', e.target.checked ? 'True' : '')} tooltip="Incompatible with Owned 2-D LoRA." />
									{/if}
								{/if}
								<PathInput label="Initial weights (LoRA / EVA)" fieldPath="training.network_weights" value={t.network_weights || ''} oninput={(e) => update('network_weights', e.target.value)} showFiles tooltip="Load a calibrated EVA checkpoint or an existing adapter." />
								<FormToggle label="Infer rank from weights" fieldPath="training.dim_from_weights" checked={t.dim_from_weights ?? false} onchange={(e) => update('dim_from_weights', e.target.checked)} />
								{/if}
								{#if adapter.algo !== 'lokr'}
									<FormField type="number" label="LoRA rank" fieldPath="training.network_dim" value={t.network_dim ?? 32} oninput={(e) => update('network_dim', e.target.value ? Number(e.target.value) : null)} min={1} tooltip="MiniMax H3 LoRA rank" />
									<FormField type="number" label="LoRA alpha" fieldPath="training.network_alpha" value={t.network_alpha ?? 32} oninput={(e) => update('network_alpha', Number(e.target.value))} min={0} step="0.1" tooltip="MiniMax H3 LoRA alpha" />
								{/if}
							</div>
							{#if $advancedMode}
								<FormField fieldPath="training.base_weights" value={t.base_weights || ''} oninput={(e) => update('base_weights', e.target.value)} placeholder="path1 path2 ..." tooltip="Optional H3 base adapters merged before training." />
								<FormField fieldPath="training.base_weights_multiplier" value={t.base_weights_multiplier || ''} oninput={(e) => update('base_weights_multiplier', e.target.value)} placeholder="1.0 0.5 ..." tooltip="Optional multipliers paired with H3 base adapters." />
							{/if}
						{:else}
						{#if $advancedMode}
							<FormField fieldPath="training.network_module" value={t.network_module || ''} oninput={(e) => update('network_module', e.target.value || 'networks.lora_ltx2')} placeholder="networks.lora_ltx2" tooltip="LTX-2 LoRA network module. Clearing this resets it to the LTX-2 default." />
						{/if}
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="training.network_dim" value={t.network_dim ?? ''} oninput={(e) => update('network_dim', e.target.value ? Number(e.target.value) : null)} min={1} placeholder="4 for default LoRA" tooltip="LoRA rank. Blank uses the network module default; for the standard LoRA module that is `4`." />
							<FormField type="number" fieldPath="training.network_alpha" value={t.network_alpha ?? 1.0} oninput={(e) => update('network_alpha', Number(e.target.value))} min={0} step="0.1" tooltip="LoRA alpha" />
							<FormSelect fieldPath="training.lora_target_preset" value={t.lora_target_preset || 't2v'} options={[
								{ value: 't2v', label: 't2v (all attn)' },
								{ value: 'v2v', label: 'v2v (all attn+FFN)' },
								{ value: 'lycoris', label: 'lycoris (attn)' },
								{ value: 'video_sa', label: 'V:SA' },
								{ value: 'video_sa_ff', label: 'V:SA+FF' },
								{ value: 'video_sa_ca_ff', label: 'V:SA+CA+FF' },
								{ value: 'audio', label: 'audio' },
								{ value: 'audio_v2a', label: 'audio+V2A' },
								{ value: 'audio_ref_ic', label: 'audio ref IC' },
								{ value: 'av_ic', label: 'AV IC' },
								{ value: 'video_ref_only_av', label: 'AV video-ref' },
								{ value: 'full', label: 'full (all)' }
							]} onchange={(e) => updateLoraTargetPreset(e.target.value)} disabled={recipeDerivesPreset && !t.lora_target_preset_manual} tooltip="Target layers. A reference conditioning recipe sets this automatically; override it manually below, or an intrinsic-only / directional recipe leaves it to you." />
						</div>
						{#if recipeDerivesPreset}
							<div class="flex items-start gap-1.5 px-2 py-1.5 text-[11px]" style="background: var(--accent-subtle-bg); border: 1px solid var(--accent-muted); border-radius: var(--radius-sm); color: var(--text-secondary);">
								<svg class="w-3.5 h-3.5 flex-shrink-0 mt-px" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8h.01M11 12h1v4h1"/></svg>
								{#if t.lora_target_preset_manual}
									<span>Manual override on — <strong>{t.lora_target_preset}</strong> is used (the recipe still sets the IC-LoRA strategy).{#if recipeReferencePreset && t.lora_target_preset !== recipeReferencePreset} The recipe targets <strong>{recipeReferencePreset}</strong>; your choice adapts different modules.{/if} <button type="button" onclick={disableManualPreset} class="underline font-medium" style="color: var(--accent);">Use recipe default</button></span>
								{:else}
									<span>A reference conditioning recipe (set on the <strong>Conditioning</strong> tab) selects the LoRA target preset automatically. <button type="button" onclick={enableManualPreset} class="underline font-medium" style="color: var(--accent);">Override manually</button></span>
								{/if}
							</div>
						{/if}
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle label="DoRA / DokR" fieldPath="training.use_dora" checked={t.use_dora ?? false} onchange={(e) => update('use_dora', e.target.checked)} tooltip="Train LoRA or LoKr with a separate magnitude vector. Passed as use_dora=true in network args." />
							<FormToggle label="DoRA-OFT / DoKr-OFT" fieldPath="training.use_dora_oft" checked={t.use_dora_oft ?? false} onchange={(e) => update('use_dora_oft', e.target.checked)} tooltip="Train native LoRA or LoKr with OFT rotation plus DoRA-style magnitude scaling. Passed as use_dora_oft=true in network args." />
							<FormToggle label="OFT" fieldPath="training.use_oft" checked={t.use_oft ?? false} onchange={(e) => update('use_oft', e.target.checked)} tooltip="Train native LoRA with an orthogonal rotation (OFT) instead of an additive low-rank update. Block size is taken from Network Dim. Native LoRA backend only (use DoRA-OFT/DoKr-OFT for LoKr); not interchangeable with ComfyUI/kohya OFT — merge into the base model for external inference. Passed as use_oft=true in network args." />
							<FormToggle label="rsLoRA" fieldPath="training.use_rslora" checked={t.use_rslora ?? false} onchange={(e) => update('use_rslora', e.target.checked)} tooltip="Use rank-stabilized LoRA scaling alpha/sqrt(rank). Native LoRA backend only; exported alpha is saved in standard-loader-compatible form." />
						</div>
						{#if $advancedMode}
							<div class="p-2 space-y-2" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
								<FormToggle label="AV Cross Grad Surgery" fieldPath="training.av_cross_grad_surgery" checked={t.av_cross_grad_surgery ?? false} onchange={(e) => update('av_cross_grad_surgery', e.target.checked)} tooltip="Scale gradients through AV cross-modal K/V projections by block. Requires LTX2 mode av." />
								{#if t.av_cross_grad_surgery}
									<FormField fieldPath="training.av_cross_grad_surgery_args" value={t.av_cross_grad_surgery_args || ''} oninput={(e) => update('av_cross_grad_surgery_args', e.target.value)} placeholder="a2v=0:0,1-10:0.1,40-47:0.3 projections=k,v" tooltip="Optional key=value args. Empty uses the OmniNFT A2V K/V schedule." invalid={fieldInvalid('training.av_cross_grad_surgery_args')} error={fieldError('training.av_cross_grad_surgery_args')} />
								{/if}
								<FormToggle label="AV Attention Loss" fieldPath="training.av_attention_loss_weighting" checked={t.av_attention_loss_weighting ?? false} onchange={(e) => update('av_attention_loss_weighting', e.target.checked)} tooltip="Use A2V/V2A attention concentration to upweight selected video/audio loss tokens. Requires LTX2 mode av." />
								{#if t.av_attention_loss_weighting}
									<div class="grid grid-cols-2 gap-2">
										<FormField type="number" fieldPath="training.av_attention_loss_max" value={t.av_attention_loss_max ?? 1.5} oninput={(e) => update('av_attention_loss_max', Number(e.target.value))} step="0.05" min={1} tooltip="Maximum token loss multiplier. Default: 1.5" invalid={fieldInvalid('training.av_attention_loss_max')} error={fieldError('training.av_attention_loss_max')} />
										<FormField type="number" fieldPath="training.av_attention_loss_warmup_steps" value={t.av_attention_loss_warmup_steps ?? 400} oninput={(e) => update('av_attention_loss_warmup_steps', Number(e.target.value))} step="50" min={0} tooltip="Steps before the multiplier reaches max. Default: 400" invalid={fieldInvalid('training.av_attention_loss_warmup_steps')} error={fieldError('training.av_attention_loss_warmup_steps')} />
									</div>
								{/if}
							</div>
						{/if}
						{#if $advancedMode}
						<FormField fieldPath="training.network_args" value={t.network_args || ''} oninput={(e) => update('network_args', e.target.value)} placeholder="key=value ..." tooltip="Extra network args (space-separated key=value)" />
						<div class="grid grid-cols-4 gap-2">
							<FormField type="number" fieldPath="training.network_dropout" value={t.network_dropout ?? ''} oninput={(e) => update('network_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.05" min={0} max={1} tooltip="LoRA dropout rate" />
							<FormField type="number" fieldPath="training.rank_dropout" value={t.rank_dropout ?? ''} oninput={(e) => update('rank_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.05" min={0} max={1} tooltip="Adaptive rank dropout passed via --network_args." />
							<FormField type="number" fieldPath="training.module_dropout" value={t.module_dropout ?? ''} oninput={(e) => update('module_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.05" min={0} max={1} tooltip="Module dropout passed via --network_args." />
							<FormField type="number" fieldPath="training.scale_weight_norms" value={t.scale_weight_norms ?? ''} oninput={(e) => update('scale_weight_norms', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.1" tooltip="Max norm for weight scaling" />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="training.caption_dropout_rate" value={t.caption_dropout_rate ?? 0} oninput={(e) => update('caption_dropout_rate', Number(e.target.value))} step="0.05" min={0} max={1} tooltip="Global caption dropout rate for CFG training" />
							<FormField type="number" fieldPath="training.video_caption_dropout_rate" value={t.video_caption_dropout_rate ?? 0} oninput={(e) => update('video_caption_dropout_rate', Number(e.target.value))} step="0.05" min={0} max={1} tooltip="Video-caption dropout rate" />
							<FormField type="number" fieldPath="training.audio_caption_dropout_rate" value={t.audio_caption_dropout_rate ?? 0} oninput={(e) => update('audio_caption_dropout_rate', Number(e.target.value))} step="0.05" min={0} max={1} tooltip="Audio-caption dropout rate" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.audio_dim" value={t.audio_dim ?? ''} oninput={(e) => update('audio_dim', e.target.value ? Number(e.target.value) : null)} placeholder="Match main dim" tooltip="Optional separate audio LoRA rank." />
							<FormField type="number" fieldPath="training.audio_alpha" value={t.audio_alpha ?? ''} oninput={(e) => update('audio_alpha', e.target.value ? Number(e.target.value) : null)} placeholder="Match main alpha" step="0.1" tooltip="Optional separate audio LoRA alpha." />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="training.video_rank_dropout" value={t.video_rank_dropout ?? ''} oninput={(e) => update('video_rank_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} max={0.999} step="0.05" tooltip="Video LoRA rank dropout override." />
							<FormField type="number" fieldPath="training.audio_rank_dropout" value={t.audio_rank_dropout ?? ''} oninput={(e) => update('audio_rank_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} max={0.999} step="0.05" tooltip="Audio LoRA rank dropout override." />
							<FormField type="number" fieldPath="training.cross_modal_rank_dropout" value={t.cross_modal_rank_dropout ?? ''} oninput={(e) => update('cross_modal_rank_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} max={0.999} step="0.05" tooltip="Cross-modal LoRA rank dropout override." />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="training.video_module_dropout" value={t.video_module_dropout ?? ''} oninput={(e) => update('video_module_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} max={0.999} step="0.05" tooltip="Video whole-module dropout override." />
							<FormField type="number" fieldPath="training.audio_module_dropout" value={t.audio_module_dropout ?? ''} oninput={(e) => update('audio_module_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} max={0.999} step="0.05" tooltip="Audio whole-module dropout override." />
							<FormField type="number" fieldPath="training.cross_modal_module_dropout" value={t.cross_modal_module_dropout ?? ''} oninput={(e) => update('cross_modal_module_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} max={0.999} step="0.05" tooltip="Cross-modal whole-module dropout override." />
						</div>
						<PathInput fieldPath="training.network_weights" value={t.network_weights || ''} oninput={(e) => update('network_weights', e.target.value)} showFiles tooltip="Warm-start from existing LoRA weights" />
						<FormToggle fieldPath="training.network_freeze_surplus_modules" checked={t.network_freeze_surplus_modules ?? false} onchange={(e) => update('network_freeze_surplus_modules', e.target.checked)} tooltip="Keep compatible warm-start modules outside the selected target preset as frozen adapters." />
						<FormField fieldPath="training.frozen_network_weights" value={t.frozen_network_weights || ''} oninput={(e) => update('frozen_network_weights', e.target.value)} placeholder="path1 path2 ..." tooltip="Attach frozen LoRA weights during training without saving them into the new adapter." />
						<FormField fieldPath="training.frozen_network_multiplier" value={t.frozen_network_multiplier || ''} oninput={(e) => update('frozen_network_multiplier', e.target.value)} placeholder="1.0 0.5 ..." tooltip="Optional multipliers paired with Frozen Network Weights." />
						<FormField fieldPath="training.base_weights" value={t.base_weights || ''} oninput={(e) => update('base_weights', e.target.value)} placeholder="path1 path2 ..." tooltip="Space-separated base weights passed through to the trainer." />
						<FormField fieldPath="training.base_weights_multiplier" value={t.base_weights_multiplier || ''} oninput={(e) => update('base_weights_multiplier', e.target.value)} placeholder="1.0 0.5 ..." tooltip="Optional multipliers paired with Base Weights." />
						<div class="p-2 space-y-2" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
							<span class="text-[11px] font-medium" style="color: var(--text-muted);">LyCORIS</span>
							<div class="grid grid-cols-3 gap-2">
								<FormSelect fieldPath="training.lycoris_algo" value={t.lycoris_algo || ''} options={lycorisAlgoOptions} onchange={(e) => updateLycorisAlgo(e.target.value)} tooltip="Optional LyCORIS algorithm. Selecting one switches the generated command to lycoris.kohya and the LyCORIS target preset." />
								<FormField type="number" fieldPath="training.lycoris_factor" value={t.lycoris_factor ?? ''} oninput={(e) => update('lycoris_factor', e.target.value ? Number(e.target.value) : null)} placeholder="Auto" min={1} tooltip="LyCORIS factor for LoKr/LoHa-style decompositions." invalid={fieldInvalid('training.lycoris_factor')} error={fieldError('training.lycoris_factor')} />
								<FormField type="number" fieldPath="training.lycoris_dropout" value={t.lycoris_dropout ?? ''} oninput={(e) => update('lycoris_dropout', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.05" min={0} max={1} tooltip="LyCORIS adapter dropout passed as dropout=..." invalid={fieldInvalid('training.lycoris_dropout')} error={fieldError('training.lycoris_dropout')} />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="training.lycoris_conv_dim" value={t.lycoris_conv_dim ?? ''} oninput={(e) => update('lycoris_conv_dim', e.target.value ? Number(e.target.value) : null)} placeholder="LoCon conv dim" min={1} tooltip="LoCon convolution rank, passed as conv_dim=... when set." invalid={fieldInvalid('training.lycoris_conv_dim')} error={fieldError('training.lycoris_conv_dim')} />
								<FormField type="number" fieldPath="training.lycoris_conv_alpha" value={t.lycoris_conv_alpha ?? ''} oninput={(e) => update('lycoris_conv_alpha', e.target.value ? Number(e.target.value) : null)} placeholder="LoCon conv alpha" step="0.1" min={0} tooltip="LoCon convolution alpha, passed as conv_alpha=... when set." invalid={fieldInvalid('training.lycoris_conv_alpha')} error={fieldError('training.lycoris_conv_alpha')} />
								<FormField type="number" fieldPath="training.init_lokr_norm" value={t.init_lokr_norm ?? ''} oninput={(e) => update('init_lokr_norm', e.target.value ? Number(e.target.value) : null)} placeholder="LoKr norm" step="0.1" tooltip="Initial LoKr norm for LyCORIS/LoKr variants." />
							</div>
							<PathInput fieldPath="training.lycoris_config" value={t.lycoris_config || ''} oninput={(e) => updateLycorisConfig(e.target.value)} showFiles tooltip="Path to LyCORIS TOML config. Selecting a file switches the generated command to lycoris.kohya." />
							<FormSelect fieldPath="training.lycoris_quantized_base_check_mode" value={t.lycoris_quantized_base_check_mode || 'warn'} options={['off', 'warn', 'error']} onchange={(e) => update('lycoris_quantized_base_check_mode', e.target.value)} tooltip="Compatibility check for LyCORIS with quantized base weights." />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormToggle fieldPath="training.adaptive_rank" checked={t.adaptive_rank ?? false} onchange={(e) => update('adaptive_rank', e.target.checked)} tooltip="Enable adaptive-rank LoRA arguments." />
						</div>
						{#if t.adaptive_rank}
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="training.adaptive_rank_target" value={t.adaptive_rank_target ?? ''} oninput={(e) => update('adaptive_rank_target', e.target.value ? Number(e.target.value) : null)} placeholder="Required" min={1} tooltip="Target rank for adaptive-rank LoRA." />
								<FormField type="number" fieldPath="training.adaptive_rank_min_rank" value={t.adaptive_rank_min_rank ?? ''} oninput={(e) => update('adaptive_rank_min_rank', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" min={1} tooltip="Minimum rank floor." />
								<FormField type="number" fieldPath="training.adaptive_rank_init_rank" value={t.adaptive_rank_init_rank ?? ''} oninput={(e) => update('adaptive_rank_init_rank', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" min={1} tooltip="Optional initial rank." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="training.adaptive_rank_quantile" value={t.adaptive_rank_quantile ?? ''} oninput={(e) => update('adaptive_rank_quantile', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" step="0.01" min={0} max={1} tooltip="Adaptive-rank quantile." />
								<FormField type="number" fieldPath="training.adaptive_rank_weight" value={t.adaptive_rank_weight ?? ''} oninput={(e) => update('adaptive_rank_weight', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" step="0.1" min={0} tooltip="Adaptive-rank loss weight." />
							</div>
						{/if}
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="training.dim_from_weights" checked={t.dim_from_weights ?? false} onchange={(e) => update('dim_from_weights', e.target.checked)} tooltip="Auto-detect dim/alpha from weights" />
							<FormToggle fieldPath="training.save_original_lora" checked={t.save_original_lora ?? true} onchange={(e) => update('save_original_lora', e.target.checked)} tooltip="Save original LoRA format" />
							<FormToggle fieldPath="training.train_connectors" checked={t.train_connectors ?? false} onchange={(e) => update('train_connectors', e.target.checked)} tooltip="Also apply LoRA to text connector modules. Requires caching with 'Cache Pre-Connector Features' enabled. Not compatible with LyCORIS." />
						</div>
						{/if}
						{/if}
					</div>
				</FormGroup>


				{#if $advancedMode && t.model_type !== 'minimax_h3'}
					<FormGroup title="Quantization">
						<div class="space-y-2 pt-2">
							<div class="grid grid-cols-2 gap-x-4 gap-y-1">
								<FormToggle fieldPath="training.nf4_base" checked={t.nf4_base ?? false} onchange={(e) => update('nf4_base', e.target.checked)} tooltip="NF4 4-bit quantization (~75% VRAM savings)" />
								<FormToggle fieldPath="training.loftq_init" checked={t.loftq_init ?? false} onchange={(e) => update('loftq_init', e.target.checked)} tooltip="LoftQ initialization (compensates NF4 error)" />
								<FormToggle fieldPath="training.fp8_w8a8" checked={t.fp8_w8a8 ?? false} onchange={(e) => update('fp8_w8a8', e.target.checked)} tooltip="W8A8 activation quantization (requires FP8 Base and FP8 Scaled)" />
								<FormToggle fieldPath="training.awq_calibration" checked={t.awq_calibration ?? false} onchange={(e) => update('awq_calibration', e.target.checked)} tooltip="Activation-aware calibration for NF4" />
							</div>
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="training.int8_base" checked={t.int8_base ?? false} onchange={(e) => updateQuantizedBaseMode('int8_base', e.target.checked)} tooltip="Train a LoRA over a pre-quantized Optimum-Quanto int8 checkpoint (needs Triton). Mutually exclusive with FP8/NF4." />
								<FormToggle fieldPath="training.int8_base_dynamic" checked={t.int8_base_dynamic ?? false} onchange={(e) => updateQuantizedBaseMode('int8_base_dynamic', e.target.checked)} tooltip="Quantize a standard (bf16) checkpoint to int8 on the fly at load time (no pre-quantized file needed)." />
								<FormToggle label="Pruned INT8 ConvRot Base" fieldPath="training.int8_convrot_base" checked={t.int8_convrot_base ?? false} onchange={(e) => updateQuantizedBaseMode('int8_convrot_base', e.target.checked)} tooltip="Load a pre-quantized INT8 ConvRot checkpoint." />
								<FormToggle label="INT8 ConvRot Dynamic" fieldPath="training.int8_convrot_dynamic" checked={t.int8_convrot_dynamic ?? false} onchange={(e) => updateQuantizedBaseMode('int8_convrot_dynamic', e.target.checked)} tooltip="Quantize a standard checkpoint to INT8 ConvRot at load time." />
								<FormToggle fieldPath="training.int8_fused_quant" checked={t.int8_fused_quant ?? false} onchange={(e) => update('int8_fused_quant', e.target.checked)} tooltip="Request fused Triton activation/gradient quantization for eligible INT8 Linear calls; requires Triton and CUDA." />
								<FormToggle label="INT8 ConvRot No MSE Clip" fieldPath="training.int8_convrot_no_mse_clip" checked={t.int8_convrot_no_mse_clip ?? false} onchange={(e) => update('int8_convrot_no_mse_clip', e.target.checked)} disabled={!(t.int8_convrot_base || t.int8_convrot_dynamic)} tooltip="Use absmax instead of the MSE-selected clipping scale." />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField label="INT8 ConvRot Groupsize" fieldPath="training.int8_convrot_groupsize" value={t.int8_convrot_groupsize || 'auto'} oninput={(e) => update('int8_convrot_groupsize', e.target.value || 'auto')} disabled={!(t.int8_convrot_base || t.int8_convrot_dynamic)} placeholder="auto" tooltip="Group size or comma-separated fallback list." />
								<FormField label="INT8 ConvRot Quality Report" fieldPath="training.int8_convrot_quality_report" value={t.int8_convrot_quality_report || ''} oninput={(e) => update('int8_convrot_quality_report', e.target.value)} disabled={!t.int8_convrot_dynamic} placeholder="Optional JSON path" />
							</div>
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle label="W4A4G4" fieldPath="training.w4a4g4" checked={t.w4a4g4 ?? false} onchange={(e) => updateQuantizedBaseMode('w4a4g4', e.target.checked)} tooltip="Fully 4-bit (W4A4G4) LoRA training over a frozen 4-bit base; the container is selected below. Mutually exclusive with W4A8, W4A4G8 and FP8/NF4/INT8 base modes." />
								<FormToggle label="W4A8" fieldPath="training.w4a8" checked={t.w4a8 ?? false} onchange={(e) => updateQuantizedBaseMode('w4a8', e.target.checked)} tooltip="4-bit weights with 8-bit activations (int4 container only). Mutually exclusive with W4A4G4, W4A4G8 and FP8/NF4/INT8 base modes." />
								<FormToggle label="W4A4G8" fieldPath="training.w4a4g8" checked={t.w4a4g8 ?? false} onchange={(e) => updateQuantizedBaseMode('w4a4g8', e.target.checked)} tooltip="4-bit weights/activations with row-wise INT8 grad-output; int4 container only. Mutually exclusive with W4A4G4, W4A8 and FP8/NF4/INT8 base modes." />
								<FormToggle label="INT4 No MSE Clip" fieldPath="training.int4_convrot_no_mse_clip" checked={t.int4_convrot_no_mse_clip ?? false} onchange={(e) => update('int4_convrot_no_mse_clip', e.target.checked)} disabled={!(t.w4a4g4 || t.w4a8 || t.w4a4g8 || t.int4_convrot_base || t.int4_convrot_dynamic)} tooltip="Use plain absmax row scales instead of the MSE-selected clipping scale during on-the-fly INT4 ConvRot quantization." />
							</div>
							<div class="grid grid-cols-2 gap-x-4 gap-y-1">
								<FormToggle label="INT4 ConvRot Base" fieldPath="training.int4_convrot_base" checked={t.int4_convrot_base ?? false} onchange={(e) => updateQuantizedBaseMode('int4_convrot_base', e.target.checked)} tooltip="Train a LoRA over a pre-quantized packed INT4 ConvRot checkpoint. Mutually exclusive with FP8/NF4/INT8 base modes." />
								<FormToggle label="INT4 ConvRot Dynamic" fieldPath="training.int4_convrot_dynamic" checked={t.int4_convrot_dynamic ?? false} onchange={(e) => updateQuantizedBaseMode('int4_convrot_dynamic', e.target.checked)} tooltip="Quantize a standard checkpoint to packed INT4 ConvRot at load time." />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="training.nf4_block_size" value={t.nf4_block_size ?? 32} oninput={(e) => update('nf4_block_size', Number(e.target.value))} disabled={!t.nf4_base} tooltip="Block size for NF4 quantization" />
								<FormField type="number" fieldPath="training.loftq_iters" value={t.loftq_iters ?? 2} oninput={(e) => update('loftq_iters', Number(e.target.value))} min={1} disabled={!t.loftq_init} tooltip="LoftQ alternating iterations" />
								<FormSelect fieldPath="training.w8a8_mode" value={t.w8a8_mode || 'int8'} options={['int8', 'fp8']} onchange={(e) => update('w8a8_mode', e.target.value)} disabled={!t.fp8_w8a8} tooltip="int8 (Turing+) or fp8 (Ada+)" />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField label="INT4 Groupsize" fieldPath="training.int4_convrot_groupsize" value={t.int4_convrot_groupsize || 'auto'} oninput={(e) => update('int4_convrot_groupsize', e.target.value || 'auto')} disabled={!(t.w4a4g4 || t.w4a8 || t.w4a4g8 || t.int4_convrot_base || t.int4_convrot_dynamic)} placeholder="auto" tooltip="INT4 ConvRot group size or comma list. Auto tries 256,64,16." />
								<FormField label="INT4 Quality Report" fieldPath="training.int4_convrot_quality_report" value={t.int4_convrot_quality_report || ''} oninput={(e) => update('int4_convrot_quality_report', e.target.value)} disabled={!(t.w4a4g4 || t.w4a8 || t.w4a4g8 || t.int4_convrot_base || t.int4_convrot_dynamic)} placeholder="Optional JSON path" tooltip="Write per-layer reconstruction metrics during on-the-fly INT4 ConvRot quantization." />
								<FormSelect label="W4A4G4 Container" fieldPath="training.w4a4g4_container" value={t.w4a4g4_container || 'auto'} options={['auto', 'int4', 'nvfp4']} onchange={(e) => update('w4a4g4_container', e.target.value)} disabled={!t.w4a4g4} tooltip="Frozen-base numeric format for W4A4G4. auto detects from the checkpoint (int4cr→int4, NVFP4→nvfp4, bf16→int4). int4 = INT4 tensor cores + ConvRot rotation; nvfp4 = no-rotation format (Blackwell)." />
								<FormField type="number" label="W4A4G4 Stabilizer Rank" fieldPath="training.w4a4g4_stabilizer_rank" value={t.w4a4g4_stabilizer_rank ?? 0} oninput={(e) => update('w4a4g4_stabilizer_rank', Number(e.target.value))} min={0} disabled={!(t.w4a4g4 || t.w4a4g8)} tooltip="Frozen low-rank stabilizer rank for on-the-fly quantization of a bf16 checkpoint. 0 = container default (int4→0, nvfp4→32). Applies to W4A4G4 and W4A4G8; ignored for pre-quantized checkpoints and W4A8." />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" label="INT4 Scale Refine Steps" fieldPath="training.int4_convrot_scale_refine_steps" value={t.int4_convrot_scale_refine_steps ?? 0} oninput={(e) => update('int4_convrot_scale_refine_steps', Number(e.target.value))} min={0} disabled={!(t.w4a4g4 || t.w4a8 || t.w4a4g8)} tooltip="Optional least-squares refinement after INT4 clipping. 0 preserves the existing quantizer; 2 enables the calibrated path." />
								<FormField type="number" label="INT4 Group Scales" fieldPath="training.int4_convrot_group_scales" value={t.int4_convrot_group_scales ?? 0} oninput={(e) => update('int4_convrot_group_scales', Number(e.target.value))} min={0} step={16} disabled={!(t.w4a4g4 || t.w4a8 || t.w4a4g8)} tooltip="Maximum K-group size for per-group INT4 weight scales. 0 disables; enter an explicit power of two such as 128 or 64." />
								<FormToggle label="INT4 Q8.8 Group Ratios" fieldPath="training.int4_convrot_group_ratio_q8" checked={t.int4_convrot_group_ratio_q8 ?? false} onchange={(e) => update('int4_convrot_group_ratio_q8', e.target.checked)} disabled={!(t.w4a4g4 || t.w4a8 || t.w4a4g8) || !(t.int4_convrot_group_scales > 0)} tooltip="Halve group-ratio checkpoint/VRAM storage with an int16 Q8.8 representative that preserves every deployed signed-INT4 mapping." />
								<FormField label="Compare INT4 Group Scales" fieldPath="training.int4_convrot_compare_group_scales" value={t.int4_convrot_compare_group_scales || ''} oninput={(e) => update('int4_convrot_compare_group_scales', e.target.value)} disabled={!(t.w4a4g4 || t.w4a8 || t.w4a4g8) || !t.int4_convrot_quality_report} placeholder="e.g. 0,128,64" tooltip="Explicit report-only candidate list. Every value is measured; none is selected or applied automatically." />
								<FormField label="ConvRot Policy" fieldPath="training.convrot_policy" value={t.convrot_policy || ''} oninput={(e) => update('convrot_policy', e.target.value)} disabled={!(t.int8_convrot_base || t.int8_convrot_dynamic || t.w4a4g4 || t.w4a8 || t.w4a4g8)} placeholder="Optional policy JSON path" tooltip="Manual ordered per-layer rules for quantize, compute, group_scales, group_ratio_q8, and scale_refine_steps." />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormSelect fieldPath="training.w8a8_backend" value={t.w8a8_backend || ''} options={[{value:'',label:'Default'},{value:'torch',label:'torch'},{value:'triton',label:'triton'},{value:'cutlass',label:'cutlass'}]} onchange={(e) => update('w8a8_backend', e.target.value || null)} disabled={(!t.fp8_w8a8 || (t.w8a8_mode || 'int8') !== 'int8') && !t.int8_base && !t.int8_base_dynamic && !t.int8_convrot_base && !t.int8_convrot_dynamic} tooltip="Manual int8 matmul backend selector; leave blank to preserve existing behavior." />
								<FormField type="number" fieldPath="training.awq_alpha" value={t.awq_alpha ?? 0.25} oninput={(e) => update('awq_alpha', Number(e.target.value))} step="0.05" min={0} max={1} disabled={!t.awq_calibration} tooltip="AWQ scaling strength" />
								<FormField type="number" fieldPath="training.awq_num_batches" value={t.awq_num_batches ?? 8} oninput={(e) => update('awq_num_batches', Number(e.target.value))} min={1} disabled={!t.awq_calibration} tooltip="Calibration batches" />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormSelect fieldPath="training.quantize_device" value={t.quantize_device || ''} options={[{value:'',label:'Auto'},{value:'cuda',label:'CUDA'},{value:'cpu',label:'CPU'}]} onchange={(e) => update('quantize_device', e.target.value || null)} tooltip="Device for quantization math" />
							</div>
							<div class="p-2 space-y-2" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
								<div class="grid grid-cols-3 gap-x-4 gap-y-1">
									<FormToggle label="INT4 AWQ Calibration" fieldPath="training.int4_convrot_awq_calibration" checked={t.int4_convrot_awq_calibration ?? false} onchange={(e) => update('int4_convrot_awq_calibration', e.target.checked)} tooltip="Compute reusable AWQ-style input-channel scales before INT4 ConvRot quantization." />
									<FormToggle label="Activation Calibration Only" fieldPath="training.int4_convrot_activation_calibration_only" checked={t.int4_convrot_activation_calibration_only ?? false} onchange={(e) => update('int4_convrot_activation_calibration_only', e.target.checked)} disabled={!t.int4_convrot_activation_calibration_report} tooltip="Write the activation report and exit before optimizer updates." />
								</div>
								<div class="grid grid-cols-3 gap-2">
									<PathInput fieldPath="training.int4_convrot_awq_scales" value={t.int4_convrot_awq_scales || ''} oninput={(e) => update('int4_convrot_awq_scales', e.target.value)} showFiles tooltip="AWQ scales input, or output path while calibration is enabled." />
									<FormField type="number" label="INT4 AWQ Alpha" fieldPath="training.int4_convrot_awq_alpha" value={t.int4_convrot_awq_alpha ?? 0.25} oninput={(e) => update('int4_convrot_awq_alpha', Number(e.target.value))} min={0} max={1} step="0.05" />
									<PathInput fieldPath="training.int4_convrot_activation_calibration_report" value={t.int4_convrot_activation_calibration_report || ''} oninput={(e) => update('int4_convrot_activation_calibration_report', e.target.value)} tooltip="Activation-aware INT4 diagnostics JSON output path." />
								</div>
								<div class="grid grid-cols-4 gap-2">
									<FormField type="number" label="Calibration Batches" fieldPath="training.int4_convrot_activation_calibration_batches" value={t.int4_convrot_activation_calibration_batches ?? 1} oninput={(e) => update('int4_convrot_activation_calibration_batches', Number(e.target.value))} min={1} />
									<FormField label="Module Regex" fieldPath="training.int4_convrot_activation_calibration_regex" value={t.int4_convrot_activation_calibration_regex || ''} oninput={(e) => update('int4_convrot_activation_calibration_regex', e.target.value)} placeholder="Optional regex" />
									<FormField type="number" label="Max Rows" fieldPath="training.int4_convrot_activation_calibration_max_rows" value={t.int4_convrot_activation_calibration_max_rows ?? 128} oninput={(e) => update('int4_convrot_activation_calibration_max_rows', Number(e.target.value))} min={0} />
									<FormField type="number" label="Max Layers" fieldPath="training.int4_convrot_activation_calibration_max_layers" value={t.int4_convrot_activation_calibration_max_layers ?? 0} oninput={(e) => update('int4_convrot_activation_calibration_max_layers', Number(e.target.value))} min={0} tooltip="0 means all matched layers." />
								</div>
							</div>
						</div>
					</FormGroup>
				{/if}

				<FormGroup title="Optimizer">
					<div class="space-y-2 pt-2">
						<div class="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] items-end gap-2">
							<FormField type="number" fieldPath="training.learning_rate" value={t.learning_rate ?? 2e-6} oninput={(e) => update('learning_rate', Number(e.target.value))} step="any" tooltip="Learning rate" />
							<FormCombobox fieldPath="training.optimizer_type" value={t.optimizer_type || ''} oninput={(e) => update('optimizer_type', e.target.value)} options={optimizerOptions} placeholder="AdamW" tooltip="Optimizer type. Blank uses the default `AdamW`." />
							<button
								type="button"
								onclick={applyRecommendedOptimizerArgs}
								disabled={!isProdigyPlusOptimizer(t.optimizer_type) && !isAutomagic3Optimizer(t.optimizer_type)}
								data-tooltip="Set recommended settings for the selected optimizer"
								class="text-sm font-medium disabled:opacity-40 flex-shrink-0"
								style="height: 38px; min-width: 36px; padding: 0 10px; background: var(--bg-elevated); border: 1px solid var(--border); color: var(--text-secondary); border-radius: var(--radius-sm);"
								onmouseenter={(e) => e.currentTarget.style.background = 'var(--border)'}
								onmouseleave={(e) => e.currentTarget.style.background = 'var(--bg-elevated)'}
							>Set</button>
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormSelect fieldPath="training.lr_scheduler" value={t.lr_scheduler || 'constant'} options={['constant', 'constant_with_warmup', 'cosine', 'cosine_with_restarts', 'linear', 'polynomial', 'rex']} onchange={(e) => update('lr_scheduler', e.target.value)} tooltip="LR schedule" />
							<FormField type="number" fieldPath="training.lr_warmup_steps" value={t.lr_warmup_steps ?? 0} oninput={(e) => update('lr_warmup_steps', Number(e.target.value))} min={0} tooltip="Warmup steps" />
							<FormField type="number" fieldPath="training.gradient_accumulation_steps" value={t.gradient_accumulation_steps ?? 1} oninput={(e) => update('gradient_accumulation_steps', Number(e.target.value))} min={1} tooltip="Gradient accumulation" />
						</div>
						{#if $advancedMode}
							{#if t.model_type !== 'minimax_h3'}
							<div class="grid grid-cols-2 gap-2">
								<FormSelect fieldPath="training.accumulation_group_by" value={t.accumulation_group_by || 'none'} options={[{value:'none',label:'None'},{value:'frames',label:'Frames'},{value:'bucket',label:'Bucket'},{value:'dataset',label:'Dataset'}]} onchange={(e) => update('accumulation_group_by', e.target.value)} tooltip="Keep gradient accumulation windows grouped by frame count, full bucket, or dataset. Bucket is safest for mixed frame lengths." />
								<FormSelect fieldPath="training.accumulation_group_remainder" value={t.accumulation_group_remainder || 'drop'} options={[{value:'drop',label:'Drop'},{value:'pad',label:'Pad'},{value:'allow_mixed',label:'Allow Mixed'}]} onchange={(e) => update('accumulation_group_remainder', e.target.value)} disabled={(t.accumulation_group_by || 'none') === 'none'} tooltip="How to handle incomplete accumulation groups." />
							</div>
							{/if}
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="training.max_grad_norm" value={t.max_grad_norm ?? 1.0} oninput={(e) => update('max_grad_norm', Number(e.target.value))} step="0.1" tooltip="Gradient clipping" />
								{#if research}
								<FormField fieldPath="training.optimizer_args" value={t.optimizer_args || ''} oninput={(e) => update('optimizer_args', e.target.value)} placeholder="key=value ..." tooltip="Extra optimizer args" />
								{/if}
							</div>
							{#if t.model_type !== 'minimax_h3'}
							<div class="grid grid-cols-2 gap-2">
								<FormSelect fieldPath="training.weight_noise_mode" value={t.weight_noise_mode || 'none'} options={weightNoiseModeOptions} onchange={(e) => update('weight_noise_mode', e.target.value)} tooltip="Post-step weight perturbation mode." />
								<FormField type="number" fieldPath="training.weight_noise_scale" value={t.weight_noise_scale ?? 0.01} oninput={(e) => update('weight_noise_scale', Number(e.target.value))} min={0} step="0.001" disabled={(t.weight_noise_mode || 'none') === 'none'} tooltip="Perturbation scale. Relative mode multiplies each tensor RMS; absolute mode uses this value directly." />
							</div>
							{/if}
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="training.lr_decay_steps" value={t.lr_decay_steps ?? ''} oninput={(e) => update('lr_decay_steps', e.target.value ? Number(e.target.value) : null)} placeholder="None" tooltip="LR decay steps" />
								<FormField type="number" fieldPath="training.lr_scheduler_timescale" value={t.lr_scheduler_timescale ?? ''} oninput={(e) => update('lr_scheduler_timescale', e.target.value ? Number(e.target.value) : null)} placeholder="None" tooltip="LR scheduler timescale" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="training.lr_scheduler_num_cycles" value={t.lr_scheduler_num_cycles ?? ''} oninput={(e) => update('lr_scheduler_num_cycles', e.target.value ? Number(e.target.value) : null)} placeholder="None" tooltip="Cosine restarts cycles" />
								<FormField type="number" fieldPath="training.lr_scheduler_min_lr_ratio" value={t.lr_scheduler_min_lr_ratio ?? ''} oninput={(e) => update('lr_scheduler_min_lr_ratio', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.01" tooltip="Minimum LR ratio" />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="training.lr_scheduler_power" value={t.lr_scheduler_power ?? 1.0} oninput={(e) => update('lr_scheduler_power', e.target.value ? Number(e.target.value) : null)} step="0.1" tooltip="Polynomial scheduler power." />
								<FormField fieldPath="training.lr_scheduler_type" value={t.lr_scheduler_type || ''} oninput={(e) => update('lr_scheduler_type', e.target.value)} placeholder="None" tooltip="Optional custom scheduler module override. Blank means no custom scheduler type." />
								{#if research}
								<FormField fieldPath="training.lr_scheduler_args" value={t.lr_scheduler_args || ''} oninput={(e) => update('lr_scheduler_args', e.target.value)} placeholder="key=value ..." tooltip="Extra scheduler arguments passed through to the trainer." />
								{/if}
							</div>
							{#if t.model_type !== 'minimax_h3'}
							<FormField type="number" fieldPath="training.audio_lr" value={t.audio_lr ?? ''} oninput={(e) => update('audio_lr', e.target.value ? Number(e.target.value) : null)} placeholder="Same as LR" step="any" tooltip="Separate LR for audio LoRA modules" />
							<FormField fieldPath="training.lr_args" value={t.lr_args || ''} oninput={(e) => update('lr_args', e.target.value)} placeholder="pattern=lr ..." tooltip="Per-module LR overrides (e.g. audio_attn=1e-6)" />
							<FormField fieldPath="training.lr_group_warmup_args" value={t.lr_group_warmup_args || ''} oninput={(e) => update('lr_group_warmup_args', e.target.value)} placeholder="audio=500 video=1500" tooltip="Per-module learning-rate warmup args passed as --lr_group_warmup_args." />
							<FormField fieldPath="training.lr_group_scheduler_args" value={t.lr_group_scheduler_args || ''} oninput={(e) => update('lr_group_scheduler_args', e.target.value)} placeholder="cross_modal=scheduler=cosine,warmup_steps=100,min_lr_ratio=0.1" tooltip="Ordered regex rules for independent optimizer-group schedules. First matching rule wins." />
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="training.video_max_grad_norm" value={t.video_max_grad_norm ?? ''} oninput={(e) => update('video_max_grad_norm', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} step="0.1" tooltip="Independent video adapter gradient clipping norm." />
								<FormField type="number" fieldPath="training.audio_max_grad_norm" value={t.audio_max_grad_norm ?? ''} oninput={(e) => update('audio_max_grad_norm', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} step="0.1" tooltip="Independent audio adapter gradient clipping norm." />
								<FormField type="number" fieldPath="training.cross_modal_max_grad_norm" value={t.cross_modal_max_grad_norm ?? ''} oninput={(e) => update('cross_modal_max_grad_norm', e.target.value ? Number(e.target.value) : null)} placeholder="Global" min={0} step="0.1" tooltip="Independent cross-modal adapter gradient clipping norm." />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="training.video_weight_decay" value={t.video_weight_decay ?? ''} oninput={(e) => update('video_weight_decay', e.target.value ? Number(e.target.value) : null)} placeholder="Optimizer" min={0} step="0.001" tooltip="Video adapter weight-decay override." />
								<FormField type="number" fieldPath="training.audio_weight_decay" value={t.audio_weight_decay ?? ''} oninput={(e) => update('audio_weight_decay', e.target.value ? Number(e.target.value) : null)} placeholder="Optimizer" min={0} step="0.001" tooltip="Audio adapter weight-decay override." />
								<FormField type="number" fieldPath="training.cross_modal_weight_decay" value={t.cross_modal_weight_decay ?? ''} oninput={(e) => update('cross_modal_weight_decay', e.target.value ? Number(e.target.value) : null)} placeholder="Optimizer" min={0} step="0.001" tooltip="Cross-modal adapter weight-decay override." />
							</div>
							{/if}
						{/if}
					</div>
				</FormGroup>

				<FormGroup title="Schedule">
					<div class="space-y-2 pt-2">
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.max_train_steps" value={t.max_train_steps ?? 1600} oninput={(e) => update('max_train_steps', Number(e.target.value))} min={1} tooltip="Total training steps" />
							<FormField type="number" fieldPath="training.max_train_epochs" value={t.max_train_epochs ?? ''} oninput={(e) => update('max_train_epochs', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Epochs (overrides steps)" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							{#if t.model_type === 'minimax_h3'}
								<FormSelect fieldPath="training.h3_timestep_sampling" value={t.h3_timestep_sampling || 'uniform'} options={['uniform', 'sigmoid', 'shift', 'logsnr', 'sigma']} onchange={(e) => update('h3_timestep_sampling', e.target.value)} tooltip="Shape of H3's shared unshifted base schedule. Uniform matches the released video/audio training contract; H3 applies shifts 12 and 3 afterward." />
							{:else}
								<FormSelect fieldPath="training.timestep_sampling" value={t.timestep_sampling || 'sigma'} options={['sigma', 'uniform', 'sigmoid', 'shift', 'shifted_logit_normal', 'logsnr']} onchange={(e) => update('timestep_sampling', e.target.value)} tooltip="Timestep sampling" />
							{/if}
							<FormField type="number" fieldPath="training.validate_every_n_steps" value={t.validate_every_n_steps ?? ''} oninput={(e) => update('validate_every_n_steps', e.target.value ? Number(e.target.value) : null)} placeholder="Off" tooltip="Run validation every N steps" />
						</div>
						{#if $advancedMode}
							<div class="grid grid-cols-3 gap-2">
								{#if t.model_type !== 'minimax_h3'}
								<FormField type="number" fieldPath="training.discrete_flow_shift" value={t.discrete_flow_shift ?? 1.0} oninput={(e) => update('discrete_flow_shift', Number(e.target.value))} step="0.1" tooltip="Flow matching shift" />
								{/if}
								<FormSelect fieldPath="training.weighting_scheme" value={t.weighting_scheme || 'none'} options={['none', 'logit_normal', 'mode', 'cosmap', 'sigma_sqrt']} onchange={(e) => update('weighting_scheme', e.target.value)} tooltip="Loss weighting" />
								<FormField type="number" fieldPath="training.validate_every_n_epochs" value={t.validate_every_n_epochs ?? ''} oninput={(e) => update('validate_every_n_epochs', e.target.value ? Number(e.target.value) : null)} placeholder="Off" tooltip="Run validation every N epochs" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="training.seed" value={t.seed ?? ''} oninput={(e) => update('seed', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Random seed" />
								{#if t.model_type !== 'minimax_h3'}
								<FormField type="number" fieldPath="training.guidance_scale" value={t.guidance_scale ?? ''} oninput={(e) => update('guidance_scale', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.1" tooltip="Training guidance scale" />
								{/if}
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormField type="number" fieldPath="training.sigmoid_scale" value={t.sigmoid_scale ?? ''} oninput={(e) => update('sigmoid_scale', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.1" tooltip="Sigmoid scale for timestep sampling" />
								<FormField type="number" fieldPath="training.logit_mean" value={t.logit_mean ?? ''} oninput={(e) => update('logit_mean', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.1" tooltip="Logit normal mean" />
								<FormField type="number" fieldPath="training.logit_std" value={t.logit_std ?? ''} oninput={(e) => update('logit_std', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.1" tooltip="Logit normal std" />
							</div>
							<div class="grid grid-cols-3 gap-2">
								<FormSelect fieldPath="training.show_timesteps" value={t.show_timesteps || ''} options={[{value:'',label:'Off'},{value:'image',label:'Image'},{value:'console',label:'Console'}]} onchange={(e) => update('show_timesteps', e.target.value || null)} tooltip="Debug output for sampled timesteps." />
								{#if t.model_type !== 'minimax_h3'}
								<FormField type="number" fieldPath="training.log_timestep_distribution_interval" value={t.log_timestep_distribution_interval ?? 100} oninput={(e) => update('log_timestep_distribution_interval', Number(e.target.value))} min={1} tooltip="Optimizer-step interval for TensorBoard timestep distribution logging." />
								<div class="flex items-end pb-0.5">
									<FormToggle fieldPath="training.log_timestep_distribution_tensorboard" checked={t.log_timestep_distribution_tensorboard ?? true} onchange={(e) => update('log_timestep_distribution_tensorboard', e.target.checked)} tooltip="Enable TensorBoard histogram logging for timestep distribution." />
								</div>
								{/if}
							</div>
						{/if}
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.mode_scale" value={t.mode_scale ?? 1.29} oninput={(e) => update('mode_scale', e.target.value ? Number(e.target.value) : null)} step="0.01" tooltip="Mode weighting scale." />
							{#if t.model_type !== 'minimax_h3'}
							<FormField type="number" fieldPath="training.shifted_logit_shift" value={t.shifted_logit_shift ?? ''} oninput={(e) => update('shifted_logit_shift', e.target.value ? Number(e.target.value) : null)} placeholder="Auto" step="0.1" tooltip="Optional shifted-logit shift override." />
							{/if}
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.min_timestep" value={t.min_timestep ?? ''} oninput={(e) => update('min_timestep', e.target.value ? Number(e.target.value) : null)} placeholder="None" step={1} min={0} max={999} tooltip="Minimum CLI timestep value, 0-999" />
							<FormField type="number" fieldPath="training.max_timestep" value={t.max_timestep ?? ''} oninput={(e) => update('max_timestep', e.target.value ? Number(e.target.value) : null)} placeholder="None" step={1} min={1} max={1000} tooltip="Maximum CLI timestep value, 1-1000" />
						</div>
						{#if t.model_type !== 'minimax_h3'}
						{#if $advancedMode}
							<div class="grid grid-cols-3 gap-2">
								<div class="flex items-end pb-0.5">
									<FormToggle fieldPath="training.shifted_logit_clamp_auto_shift" checked={t.shifted_logit_clamp_auto_shift ?? false} onchange={(e) => update('shifted_logit_clamp_auto_shift', e.target.checked)} tooltip="Clamp auto-computed shifted-logit shifts to the min/max shift bounds." />
								</div>
								<FormField type="number" fieldPath="training.shifted_logit_min_shift" value={t.shifted_logit_min_shift ?? 0.95} oninput={(e) => update('shifted_logit_min_shift', Number(e.target.value))} step="0.01" tooltip="Lower clamp bound for auto-computed shifted-logit shifts." />
								<FormField type="number" fieldPath="training.shifted_logit_max_shift" value={t.shifted_logit_max_shift ?? 2.05} oninput={(e) => update('shifted_logit_max_shift', Number(e.target.value))} step="0.01" tooltip="Upper clamp bound for auto-computed shifted-logit shifts." />
							</div>
						{/if}
						{/if}
					</div>
				</FormGroup>

				<FormGroup title="Memory">
					<div class="space-y-2 pt-2">
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.blocks_to_swap" value={t.blocks_to_swap ?? ''} oninput={(e) => update('blocks_to_swap', e.target.value ? Number(e.target.value) : null)} placeholder="0-40" min={0} max={40} disabled={t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="CPU offload blocks" />
							<FormField type="number" fieldPath="training.max_data_loader_n_workers" value={t.max_data_loader_n_workers ?? ''} oninput={(e) => update('max_data_loader_n_workers', e.target.value === '' ? null : Number(e.target.value))} placeholder="CLI default" min={0} tooltip="Dataloader workers" />
							<FormField type="number" fieldPath="training.dataloader_prefetch_factor" value={t.dataloader_prefetch_factor ?? ''} oninput={(e) => update('dataloader_prefetch_factor', e.target.value === '' ? null : Number(e.target.value))} placeholder="PyTorch default" min={1} disabled={t.max_data_loader_n_workers === 0} tooltip="Batches prefetched per worker. Requires dataloader workers." />
						</div>
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="training.gradient_checkpointing" checked={t.gradient_checkpointing ?? false} onchange={(e) => update('gradient_checkpointing', e.target.checked)} tooltip="Gradient checkpointing" />
							{#if t.model_type !== 'minimax_h3'}
							<FormToggle fieldPath="training.separate_audio_buckets" checked={t.separate_audio_buckets ?? false} onchange={(e) => update('separate_audio_buckets', e.target.checked)} tooltip="Separate audio/video buckets" />
							{/if}
							<FormToggle fieldPath="training.persistent_data_loader_workers" checked={t.persistent_data_loader_workers ?? false} onchange={(e) => update('persistent_data_loader_workers', e.target.checked)} tooltip="Keep workers between epochs" />
							<FormToggle fieldPath="training.dataloader_pin_memory" checked={t.dataloader_pin_memory ?? false} onchange={(e) => update('dataloader_pin_memory', e.target.checked)} tooltip="Use pinned DataLoader buffers and non-blocking host-to-device copies." />
						</div>
						{#if t.model_type !== 'minimax_h3'}
						<div class="grid grid-cols-2 gap-2">
							{#if t.ltx2_mode === 'audio'}
								<FormField type="number" fieldPath="training.audio_only_sequence_resolution" value={t.audio_only_sequence_resolution ?? 64} oninput={(e) => update('audio_only_sequence_resolution', Number(e.target.value))} min={0} tooltip="Virtual pixel resolution for shifted_logit_normal in audio-only mode (0 = use cached geometry)" />
							{/if}
						</div>
						{/if}

						{#if $advancedMode}
							{#if t.model_type !== 'minimax_h3'}
							<div class="pt-3 space-y-2" style="border-top: 1px solid var(--border-subtle);">
								<div class="grid grid-cols-3 gap-x-4 gap-y-1">
									<FormToggle fieldPath="training.ltx2_model_parallel" checked={t.ltx2_model_parallel ?? false} onchange={(e) => update('ltx2_model_parallel', e.target.checked)} tooltip="Split one LTX-2 transformer across multiple visible CUDA devices. Requires Accelerate --num_processes 1." />
									<FormToggle fieldPath="training.ltx2_remote_stage" checked={t.ltx2_remote_stage ?? false} onchange={(e) => update('ltx2_remote_stage', e.target.checked)} tooltip="Split one LTX-2 transformer between this trainer and one or more remote TCP stage servers. Requires Accelerate --num_processes 1." />
								</div>
								{#if t.ltx2_model_parallel}
									<div class="grid grid-cols-2 gap-2">
										<FormField fieldPath="training.ltx2_model_parallel_devices" value={t.ltx2_model_parallel_devices || ''} oninput={(e) => update('ltx2_model_parallel_devices', e.target.value)} placeholder="0,1,2" tooltip="Visible CUDA device ids. The first device must match the Accelerate process device, usually 0." />
										<FormField fieldPath="training.ltx2_model_parallel_splits" value={t.ltx2_model_parallel_splits || ''} oninput={(e) => update('ltx2_model_parallel_splits', e.target.value)} placeholder="16,32" tooltip="Transformer block boundaries. Leave blank for an even split." />
									</div>
									<div class="grid grid-cols-3 gap-2">
										<FormSelect fieldPath="training.ltx2_mp_activation_codec" value={t.ltx2_mp_activation_codec || 'none'} options={boundaryCodecOptions} onchange={(e) => update('ltx2_mp_activation_codec', e.target.value)} tooltip="Optional activation codec at local CUDA device boundaries." />
										<FormSelect fieldPath="training.ltx2_mp_grad_codec" value={t.ltx2_mp_grad_codec || 'none'} options={boundaryCodecOptions} onchange={(e) => update('ltx2_mp_grad_codec', e.target.value)} tooltip="Optional backward activation-gradient codec at local CUDA device boundaries." />
										<FormField type="number" fieldPath="training.ltx2_mp_int8_block_size" value={t.ltx2_mp_int8_block_size ?? 256} oninput={(e) => update('ltx2_mp_int8_block_size', Number(e.target.value))} min={1} tooltip="Block size for local model-parallel int8/int4 codecs." />
									</div>
									<div class="grid grid-cols-3 gap-x-4 gap-y-1">
										<FormToggle fieldPath="training.ltx2_mp_profile_transfers" checked={t.ltx2_mp_profile_transfers ?? false} onchange={(e) => update('ltx2_mp_profile_transfers', e.target.checked)} tooltip="Log model-parallel transfer bytes and timing." />
									</div>
									<FormField type="number" fieldPath="training.ltx2_mp_profile_log_every" value={t.ltx2_mp_profile_log_every ?? 20} oninput={(e) => update('ltx2_mp_profile_log_every', Number(e.target.value))} min={1} disabled={!t.ltx2_mp_profile_transfers} tooltip="Log every N local model-parallel transfers when profiling is enabled." />
								{/if}
								{#if t.ltx2_remote_stage}
									<div class="pt-3 space-y-2" style="border-top: 1px solid var(--border-subtle);">
										<div class="flex items-center justify-between gap-3">
											<span class="text-[11px] font-medium uppercase tracking-wider" style="color: var(--text-muted);">Remote Master</span>
											<span class="text-[11px]" style="color: var(--text-muted);">Coordinator side only. Connects to stage servers listed below.</span>
										</div>
									<div class="grid grid-cols-2 gap-2">
										<FormField fieldPath="training.ltx2_remote_stage_specs" value={t.ltx2_remote_stage_specs || ''} oninput={(e) => update('ltx2_remote_stage_specs', e.target.value)} placeholder="pc-a:17810:24:47;pc-b:17811:47:48" tooltip="Ordered remote stages as host:port:start:end. Overrides host/port/split fields when set." />
										<FormField type="number" fieldPath="training.ltx2_remote_stage_timeout" value={t.ltx2_remote_stage_timeout ?? 600} oninput={(e) => update('ltx2_remote_stage_timeout', Number(e.target.value))} min={1} step="1" tooltip="Socket timeout in seconds for remote-stage requests." />
									</div>
									<div class="grid grid-cols-3 gap-2">
										<FormField fieldPath="training.ltx2_remote_stage_host" value={t.ltx2_remote_stage_host || '127.0.0.1'} oninput={(e) => update('ltx2_remote_stage_host', e.target.value)} disabled={Boolean(t.ltx2_remote_stage_specs)} tooltip="Single remote stage host. Ignored when Remote Stage Specs is set." />
										<FormField type="number" fieldPath="training.ltx2_remote_stage_port" value={t.ltx2_remote_stage_port ?? 7788} oninput={(e) => update('ltx2_remote_stage_port', Number(e.target.value))} min={1} max={65535} disabled={Boolean(t.ltx2_remote_stage_specs)} tooltip="Single remote stage TCP port. Ignored when Remote Stage Specs is set." />
										<FormField type="number" fieldPath="training.ltx2_remote_stage_split" value={t.ltx2_remote_stage_split ?? -1} oninput={(e) => update('ltx2_remote_stage_split', Number(e.target.value))} min={0} max={47} disabled={Boolean(t.ltx2_remote_stage_specs)} tooltip="First transformer block index to run on the single remote stage." />
									</div>
									<div class="grid grid-cols-3 gap-2">
										<FormSelect fieldPath="training.ltx2_remote_stage_codec" value={t.ltx2_remote_stage_codec || 'none'} options={remoteActivationCodecOptions} onchange={(e) => update('ltx2_remote_stage_codec', e.target.value)} tooltip="Forward boundary activation codec for remote transport. AQ codecs use keyed activation deltas." />
										<FormSelect fieldPath="training.ltx2_remote_stage_grad_codec" value={t.ltx2_remote_stage_grad_codec || 'none'} options={boundaryCodecOptions} onchange={(e) => update('ltx2_remote_stage_grad_codec', e.target.value)} tooltip="Backward activation-gradient codec for remote transport." />
										<FormField type="number" fieldPath="training.ltx2_remote_stage_int8_block_size" value={t.ltx2_remote_stage_int8_block_size ?? 256} oninput={(e) => update('ltx2_remote_stage_int8_block_size', Number(e.target.value))} min={1} tooltip="Block size for remote int8/int4/AQ codecs." />
									</div>
									<div class="grid grid-cols-3 gap-2">
										<FormSelect fieldPath="training.ltx2_remote_stage_aq_key_mode" value={t.ltx2_remote_stage_aq_key_mode || 'sample'} options={['sample', 'sample_timestep', 'sample_timestep_noise', 'off']} onchange={(e) => update('ltx2_remote_stage_aq_key_mode', e.target.value)} disabled={!String(t.ltx2_remote_stage_codec || '').startsWith('aq-')} tooltip="Cache key granularity for AQ delta activations." />
										<FormField type="number" fieldPath="training.ltx2_remote_stage_aq_cache_size" value={t.ltx2_remote_stage_aq_cache_size ?? 0} oninput={(e) => update('ltx2_remote_stage_aq_cache_size', Number(e.target.value))} min={0} disabled={!String(t.ltx2_remote_stage_codec || '').startsWith('aq-')} tooltip="Max AQ cache entries per side. 0 keeps all keyed entries." />
										<FormField type="number" fieldPath="training.ltx2_remote_stage_metadata_cache_size" value={t.ltx2_remote_stage_metadata_cache_size ?? 8} oninput={(e) => update('ltx2_remote_stage_metadata_cache_size', Number(e.target.value))} min={1} disabled={!t.ltx2_remote_stage_metadata_cache} tooltip="LRU size for cached static TransformerArgs metadata." />
									</div>
									<div class="grid grid-cols-3 gap-x-4 gap-y-1">
										<FormToggle fieldPath="training.ltx2_remote_stage_metadata_cache" checked={t.ltx2_remote_stage_metadata_cache ?? true} onchange={(e) => update('ltx2_remote_stage_metadata_cache', e.target.checked)} tooltip="Cache static metadata on remote stage servers and resend only dynamic tensors on cache hits." />
										<FormToggle fieldPath="training.ltx2_remote_stage_aq_stochastic" checked={t.ltx2_remote_stage_aq_stochastic ?? true} onchange={(e) => update('ltx2_remote_stage_aq_stochastic', e.target.checked)} disabled={!String(t.ltx2_remote_stage_codec || '').startsWith('aq-')} tooltip="Use stochastic unbiased rounding for AQ delta and AQ-controlled gradient codecs." />
										<FormToggle fieldPath="training.ltx2_remote_stage_prune_local_blocks" checked={t.ltx2_remote_stage_prune_local_blocks ?? false} onchange={(e) => update('ltx2_remote_stage_prune_local_blocks', e.target.checked)} tooltip="Replace remote-owned local transformer blocks with placeholders after remote setup to reduce local VRAM." />
										<FormToggle fieldPath="training.ltx2_remote_stage_trainable" checked={t.ltx2_remote_stage_trainable ?? false} onchange={(e) => update('ltx2_remote_stage_trainable', e.target.checked)} tooltip="Ask remote servers to own trainable parameters and step their optimizer after backward." />
									</div>
									{#if t.ltx2_remote_stage_trainable}
										<div class="grid grid-cols-3 gap-2">
											<FormSelect fieldPath="training.ltx2_remote_stage_trainable_scope" value={t.ltx2_remote_stage_trainable_scope || 'auto'} options={['auto', 'lora', 'blocks']} onchange={(e) => update('ltx2_remote_stage_trainable_scope', e.target.value)} tooltip="Expected remote trainable parameter scope reported by the server." />
											<FormField type="number" fieldPath="training.ltx2_remote_stage_learning_rate" value={t.ltx2_remote_stage_learning_rate ?? ''} oninput={(e) => update('ltx2_remote_stage_learning_rate', e.target.value ? Number(e.target.value) : null)} placeholder="Server value" step="0.000001" tooltip="Learning rate recorded in local checkpoint metadata. Server launch controls updates." />
											<FormField type="number" fieldPath="training.ltx2_remote_stage_weight_decay" value={t.ltx2_remote_stage_weight_decay ?? 0.01} oninput={(e) => update('ltx2_remote_stage_weight_decay', Number(e.target.value))} step="0.001" min={0} tooltip="Weight decay recorded in local checkpoint metadata. Server launch controls updates." />
										</div>
										<div class="grid grid-cols-2 gap-2">
											<FormField type="number" fieldPath="training.ltx2_remote_stage_max_grad_norm" value={t.ltx2_remote_stage_max_grad_norm ?? 0} oninput={(e) => update('ltx2_remote_stage_max_grad_norm', Number(e.target.value))} min={0} step="0.1" tooltip="Remote grad clip norm recorded in metadata. 0 disables clipping on compatible servers." />
											<PathInput fieldPath="training.ltx2_remote_stage_checkpoint_dir" value={t.ltx2_remote_stage_checkpoint_dir || ''} oninput={(e) => update('ltx2_remote_stage_checkpoint_dir', e.target.value)} tooltip="Directory path as seen by each remote server for remote trainable checkpoint shards. Blank sends output_dir." />
										</div>
									{/if}
									</div>
								{/if}
							</div>
							{/if}
							{#if t.model_type !== 'minimax_h3'}
							<div class="grid grid-cols-2 gap-2">
								<FormSelect fieldPath="training.split_attn_target" value={t.split_attn_target || ''} options={[{value:'',label:'None'},{value:'all',label:'All'},{value:'self',label:'Self'},{value:'cross',label:'Cross'}]} onchange={(e) => update('split_attn_target', e.target.value || null)} tooltip="Split attention target" />
								<FormSelect fieldPath="training.split_attn_mode" value={t.split_attn_mode || ''} options={[{value:'',label:'None'},{value:'batch',label:'Batch'},{value:'query',label:'Query'}]} onchange={(e) => update('split_attn_mode', e.target.value || null)} disabled={!t.split_attn_target} tooltip="Split mode" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormSelect fieldPath="training.ffn_chunk_target" value={t.ffn_chunk_target || ''} options={[{value:'',label:'None'},{value:'all',label:'All'},{value:'video',label:'Video'},{value:'audio',label:'Audio'}]} onchange={(e) => update('ffn_chunk_target', e.target.value || null)} tooltip="FFN chunking" />
								<FormField type="number" fieldPath="training.ffn_chunk_size" value={t.ffn_chunk_size ?? 0} oninput={(e) => update('ffn_chunk_size', Number(e.target.value))} disabled={!t.ffn_chunk_target} tooltip="Tokens per chunk" />
							</div>
							{/if}
							<div class="grid grid-cols-3 gap-x-4 gap-y-1">
								<FormToggle fieldPath="training.gradient_checkpointing_cpu_offload" checked={t.gradient_checkpointing_cpu_offload ?? false} onchange={(e) => update('gradient_checkpointing_cpu_offload', e.target.checked)} tooltip="Offload checkpointed activations to CPU" />
								{#if t.model_type !== 'minimax_h3'}
								<FormToggle fieldPath="training.split_attn" checked={t.split_attn ?? false} onchange={(e) => update('split_attn', e.target.checked)} tooltip="Legacy --split_attn flag. LTX-2-specific split controls are above." />
								{/if}
								<FormToggle fieldPath="training.blockwise_checkpointing" checked={t.blockwise_checkpointing ?? false} onchange={(e) => update('blockwise_checkpointing', e.target.checked)} disabled={t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Checkpoint transformer blocks individually and reload/offload block weights during backward. Reduces VRAM as blocks_to_checkpoint increases; slower and not available with model parallel or remote stage." />
								<FormToggle fieldPath="training.use_pinned_memory_for_block_swap" checked={t.use_pinned_memory_for_block_swap ?? false} onchange={(e) => update('use_pinned_memory_for_block_swap', e.target.checked)} tooltip="Pinned memory for block swap" />
								<FormToggle label="H2D-only block swap" fieldPath="training.block_swap_h2d_only" checked={t.block_swap_h2d_only ?? false} onchange={(e) => update('block_swap_h2d_only', e.target.checked)} disabled={!t.blocks_to_swap || t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Frozen-base LoRA block swap: keep CPU masters and stream host-to-device only. Requires gradient checkpointing." />
								{#if t.model_type !== 'minimax_h3'}
								<FormToggle fieldPath="training.img_in_txt_in_offloading" checked={t.img_in_txt_in_offloading ?? false} onchange={(e) => update('img_in_txt_in_offloading', e.target.checked)} tooltip="Offload img_in/txt_in to CPU" />
								{/if}
							</div>
							{#if t.model_type === 'minimax_h3'}
								<FormField label="Blocks per pinned allocation" type="number" fieldPath="training.block_swap_pin_pool_blocks" min={1} value={t.block_swap_pin_pool_blocks ?? 1} oninput={(e) => update('block_swap_pin_pool_blocks', Number(e.target.value || 1))} tooltip="1 uses automatic splitting when useful. Larger pools require pinned block-level H2D-only swap." />
							{/if}
							<FormField label="Block swap ring size" type="number" fieldPath="training.block_swap_ring_size" value={t.block_swap_ring_size ?? 2} oninput={(e) => update('block_swap_ring_size', Number(e.target.value || 2))} min={1} disabled={!t.block_swap_h2d_only} tooltip="GPU ring buffers for H2D-only block swap. 2 is double buffering; 1 uses less VRAM with less overlap." />
							{#if t.model_type !== 'minimax_h3'}
							<FormField type="number" fieldPath="training.split_attn_chunk_size" value={t.split_attn_chunk_size ?? ''} oninput={(e) => update('split_attn_chunk_size', e.target.value ? Number(e.target.value) : null)} placeholder="Auto" disabled={!t.split_attn_target} tooltip="Split attention chunk size" />
							{/if}
						{/if}
					</div>
				</FormGroup>

				<FormGroup title={t.model_type === 'minimax_h3' ? 'H3 Performance' : 'LTX-2 Performance'}>
					<div class="space-y-2 pt-2">
						{#if t.model_type === 'minimax_h3'}
							<div class="grid grid-cols-2 gap-x-4 gap-y-1">
								{#if research}
								<FormSelect label="Fused QK norm + RoPE" fieldPath="training.h3_fused_qk_norm_rope" value={t.h3_fused_qk_norm_rope == null ? 'auto' : String(t.h3_fused_qk_norm_rope)} options={['auto', { value: 'true', label: 'On' }, { value: 'false', label: 'Off' }]} onchange={(e) => update('h3_fused_qk_norm_rope', e.target.value === 'auto' ? null : e.target.value === 'true')} tooltip="Auto uses the Triton kernel when available; compiled or unsupported cases fall back. Off emits the explicit opt-out." />
								<FormSelect label="Fused indexed AdaLN" fieldPath="training.h3_fused_indexed_adaln" value={t.h3_fused_indexed_adaln == null ? 'auto' : String(t.h3_fused_indexed_adaln)} options={['auto', { value: 'true', label: 'On' }, { value: 'false', label: 'Off' }]} onchange={(e) => update('h3_fused_indexed_adaln', e.target.value === 'auto' ? null : e.target.value === 'true')} tooltip="Auto fuses eligible frozen-base eager CUDA calls; unsupported cases fall back. Off emits the explicit opt-out." />
								<FormToggle label="H3 fused backward" fieldPath="training.h3_fused_backward_pass" checked={t.h3_fused_backward_pass ?? false} onchange={(e) => update('h3_fused_backward_pass', e.target.checked)} tooltip="Step and release parameter gradients during backward; requires Adafactor and max grad norm 0." />
								<FormToggle label="Triton Adafactor" fieldPath="training.h3_adafactor_triton" checked={t.h3_adafactor_triton ?? false} onchange={(e) => update('h3_adafactor_triton', e.target.checked)} disabled={!t.h3_fused_backward_pass} tooltip="Use the Triton BF16 Adafactor fast path with H3 fused backward and manual learning rate." />
								<FormSelect label="Fused SwiGLU" fieldPath="training.h3_fused_swiglu" value={t.h3_fused_swiglu == null ? 'auto' : String(t.h3_fused_swiglu)} options={['auto', { value: 'true', label: 'On' }, { value: 'false', label: 'Off' }]} onchange={(e) => update('h3_fused_swiglu', e.target.value === 'auto' ? null : e.target.value === 'true')} tooltip="Auto uses the Triton kernel when available; compiled or unsupported cases fall back. Off emits the explicit opt-out." />
								<FormToggle label="Attention auto-dispatch" fieldPath="training.h3_attn_auto_dispatch" checked={t.h3_attn_auto_dispatch ?? false} onchange={(e) => update('h3_attn_auto_dispatch', e.target.checked)} tooltip="Prioritize cuDNN SDPA for eligible large CUDA BF16/FP16 attention shapes." />
								<FormToggle label="Attention autotune" fieldPath="training.h3_attn_autotune" checked={t.h3_attn_autotune ?? false} onchange={(e) => update('h3_attn_autotune', e.target.checked)} disabled={!t.sdpa || (t.h3_attn_auto_dispatch ?? false)} tooltip="Probe every runnable unmasked attention backend (SDPA, cuDNN-priority SDPA, installed FlashAttention builds) on the real packed shape once per sequence bucket and use the measured winner. Requires SDPA; replaces auto-dispatch." />
								{/if}
								<FormSelect label="INT8 attention" fieldPath="training.h3_int8_attention" value={t.h3_int8_attention || 'off'} options={[{value:'off',label:'Off'},{value:'aux',label:'Auxiliary forwards'},{value:'train',label:'Training + auxiliary'}]} onchange={(e) => update('h3_int8_attention', e.target.value)} disabled={t.compile} tooltip="Use the native INT8-QK forward. Auxiliary forwards accelerates guidance/preservation teachers only; Training + auxiliary also uses it for the trainable path. Masked batches fall back to the regular attention backend." />
								<FormSelect label="Attention kernel" fieldPath="training.h3_attention_kernel" value={t.h3_attention_kernel || 'default'} options={[{value:'default',label:'Default'},{value:'sm120_fp8_hadamard',label:'SM120 FP8 + Hadamard (recommended)'},{value:'sm120_fp8',label:'SM120 FP8'}]} onchange={(e) => update('h3_attention_kernel', e.target.value)} disabled={!t.sdpa || (t.h3_int8_attention && t.h3_int8_attention !== 'off')} error={fieldError('training.h3_attention_kernel')} tooltip="Default keeps the standard backend. Prefer sm120_fp8_hadamard on SM120 with SDPA and keep=none. Native SM120a PTX backward runs automatically on Linux SM120/121 with nvcc and falls back to Triton. Set H3_FP8_ATTN_NATIVE_BWD=0 to force Triton." />
								{#if t.h3_attention_kernel === 'sm120_fp8'}
									<div class="app-alert app-alert-warning" role="alert">
										<span class="app-alert-icon"></span>
										<span class="app-alert-body">Experimental sm120_fp8 without Hadamard rotation degrades convergence. Choose sm120_fp8_hadamard instead.</span>
									</div>
								{/if}
								{#if research}
								<FormToggle label="Train text token refiner" fieldPath="training.h3_lora_token_refiner" checked={t.h3_lora_token_refiner ?? false} onchange={(e) => update('h3_lora_token_refiner', e.target.checked)} tooltip="Also place LoRA adapters on H3's two text token-refiner blocks. Experimental option for stronger trigger and identity binding; existing behavior is unchanged when off." />
								<FormField label="Token refiner LR scale" type="number" fieldPath="training.h3_token_refiner_lr_scale" value={t.h3_token_refiner_lr_scale ?? 1} oninput={(e) => update('h3_token_refiner_lr_scale', Number(e.target.value))} error={fieldError('training.h3_token_refiner_lr_scale')} min={Number.MIN_VALUE} step="any" tooltip="A finite positive scale other than 1 requires token refiner training and excludes LoRA LR rules." />
								<FormField label="LoRA LR multipliers" fieldPath="training.h3_lora_lr_multipliers" value={t.h3_lora_lr_multipliers ?? ''} oninput={(e) => update('h3_lora_lr_multipliers', e.target.value)} error={fieldError('training.h3_lora_lr_multipliers')} placeholder="attn=0.5,ffn=1.2" tooltip="Comma-separated regex=multiplier rules. Set token refiner LR scale to 1." />
								<FormToggle label="Online ConvRot INT8" fieldPath="training.h3_convrot_int8" checked={t.h3_convrot_int8 ?? false} onchange={(e) => update('h3_convrot_int8', e.target.checked)} disabled={t.fp8_base || t.fp8_scaled || t.int8_convrot_base} tooltip="Quantize a BF16 H3 checkpoint to ConvRot INT8 while loading. Incompatible with FP8 and pre-quantized INT8 checkpoints." />
								<FormToggle label="Fused ConvRot LoRA" fieldPath="training.h3_convrot_int8_lora_fused" checked={t.h3_convrot_int8_lora_fused ?? false} onchange={(e) => update('h3_convrot_int8_lora_fused', e.target.checked)} disabled={!(t.h3_convrot_int8 || t.int8_convrot_base) || t.h3_convrot_int8_fwd !== 'int8' || t.h3_convrot_int8_bwd !== 'int8'} tooltip="Fuse the LoRA-up projection into the ConvRot INT8 dequantization epilogue. Works with online and pre-quantized ConvRot weights; requires INT8 forward and backward." />
								<FormToggle label="Fused BF16 LoRA" fieldPath="training.h3_lora_fused_bf16" checked={t.h3_lora_fused_bf16 ?? false} onchange={(e) => update('h3_lora_fused_bf16', e.target.checked)} disabled={t.h3_training_type === 'learned_context' || t.h3_convrot_int8 || t.int8_convrot_base || t.fp8_base || t.fp8_scaled} tooltip="Fold the LoRA delta add into eligible bias-free BF16 Linear GEMMs. Unsupported modules and compiled regions fall back to the regular path." />
								<FormToggle label="Owned 2-D LoRA" fieldPath="training.h3_lora_owned_2d" checked={t.h3_lora_owned_2d ?? false} onchange={(e) => update('h3_lora_owned_2d', e.target.checked)} disabled={t.h3_training_type === 'learned_context' && !t.h3_lora_owned_2d} tooltip="Use a 2-D up-projection output for eligible unit-scale standard LoRA calls. Unsupported calls fall back; incompatible with SDS-LoRA." />
								<FormToggle label="Triton LoRA up + add" fieldPath="training.h3_lora_triton_up_add" checked={t.h3_lora_triton_up_add ?? false} onchange={(e) => update('h3_lora_triton_up_add', e.target.checked)} error={fieldError('training.h3_lora_triton_up_add')} tooltip="Ordinary LoRA only. Incompatible with SDS, LoKr and LoHa." />
								<FormToggle label="Varlen padding" fieldPath="training.h3_varlen_padding" checked={t.h3_varlen_padding ?? false} onchange={(e) => update('h3_varlen_padding', e.target.checked)} tooltip="Use FlashAttention variable-length packing for key-validity padding masks. Falls back to masked SDPA when unavailable or for pairwise masks." />
								{/if}
								<FormField label="Sample VAE device (cpu or cuda:1)" fieldPath="training.h3_async_sample_vae_device" value={t.h3_async_sample_vae_device || ''} oninput={(e) => update('h3_async_sample_vae_device', e.target.value)} />
								<PathInput label="Sample VAE queue directory" fieldPath="training.h3_sample_vae_queue_dir" value={t.h3_sample_vae_queue_dir || ''} oninput={(e) => update('h3_sample_vae_queue_dir', e.target.value)} />
								<FormToggle label="Keep DiT resident for samples" fieldPath="training.h3_sample_keep_dit_resident" checked={t.h3_sample_keep_dit_resident ?? false} onchange={(e) => update('h3_sample_keep_dit_resident', e.target.checked)} tooltip="Keep H3 weights on the GPU while sample decoders run. Requires enough VRAM for decoding; an OOM automatically retries after evacuation." />
								<FormToggle label="Pinned checkpoint offload" fieldPath="training.h3_gradient_checkpointing_cpu_offload_pin_memory" checked={t.h3_gradient_checkpointing_cpu_offload_pin_memory ?? false} onchange={(e) => update('h3_gradient_checkpointing_cpu_offload_pin_memory', e.target.checked)} disabled={!t.gradient_checkpointing || !t.gradient_checkpointing_cpu_offload} tooltip="Pin CPU-offloaded H3 checkpoint activations for faster transfers. Uses substantial non-pageable host RAM." />
								<FormToggle label="Reusable activation offload" fieldPath="training.h3_reusable_activation_offload" checked={t.h3_reusable_activation_offload ?? false} onchange={(e) => update('h3_reusable_activation_offload', e.target.checked)} disabled={!t.gradient_checkpointing || !t.gradient_checkpointing_cpu_offload} tooltip="Reuse pinned CPU checkpoint buffers and prefetch activations in reverse block order. Saves allocation overhead but requires sufficient free system RAM." />
							</div>
							<div class="grid grid-cols-3 gap-2">
								{#if research}
								<FormField label="AdaLN rank" type="number" fieldPath="training.h3_adaln_rank" value={t.int8_convrot_base ? '' : (t.h3_adaln_rank ?? '')} oninput={(e) => update('h3_adaln_rank', e.target.value ? Number(e.target.value) : null)} placeholder={t.int8_convrot_base ? 'Baked into checkpoint' : 'Full rank'} min={1} disabled={t.int8_convrot_base} tooltip={t.int8_convrot_base ? 'The released pruned INT8 checkpoint already contains its compact AdaLN table, so no --h3_adaln_rank argument is needed.' : 'Factor the frozen AdaLN timestep projections to this rank while loading. Rank 16 is the usual compact setting for a BF16 base.'} invalid={fieldInvalid('training.h3_adaln_rank')} error={fieldError('training.h3_adaln_rank')} />
								{/if}
								<FormSelect label="FP8 scale granularity" fieldPath="training.h3_fp8_quantization_mode" value={t.h3_fp8_quantization_mode || 'block'} options={['block', 'channel', 'tensor']} onchange={(e) => update('h3_fp8_quantization_mode', e.target.value)} disabled={!(t.fp8_base || t.fp8_scaled)} tooltip="Scale granularity for H3 FP8 weights. Block is the finest-grained default." />
								<FormField label="Checkpointed H3 blocks" type="number" fieldPath="training.h3_gradient_checkpointing_blocks" value={t.h3_gradient_checkpointing_blocks ?? ''} oninput={(e) => update('h3_gradient_checkpointing_blocks', e.target.value === '' ? null : Number(e.target.value))} placeholder="All 50" min={0} max={50} disabled={!t.gradient_checkpointing} tooltip="Checkpoint only the last N of H3's 50 main blocks. Values below 50 require resident eager blocks and cannot use block swap or torch.compile." invalid={fieldInvalid('training.h3_gradient_checkpointing_blocks')} error={fieldError('training.h3_gradient_checkpointing_blocks')} />
								<FormToggle label="Checkpoint swapped blocks" fieldPath="training.h3_gradient_checkpointing_swapped" checked={t.h3_gradient_checkpointing_swapped ?? false} onchange={(e) => update('h3_gradient_checkpointing_swapped', e.target.checked)} disabled={!t.gradient_checkpointing || !(t.blocks_to_swap > 0) || t.h3_gradient_checkpointing_blocks != null} tooltip="Checkpoint exactly the streamed blocks and leave resident blocks eager. Requires gradient checkpointing and block swap; uses more VRAM to reduce recomputation." invalid={fieldInvalid('training.h3_gradient_checkpointing_swapped')} error={fieldError('training.h3_gradient_checkpointing_swapped')} />
								{#if research}
								<FormSelect label="ConvRot forward" fieldPath="training.h3_convrot_int8_fwd" value={t.h3_convrot_int8_fwd || 'int8'} options={['int8', 'bf16']} onchange={(e) => update('h3_convrot_int8_fwd', e.target.value)} disabled={!(t.h3_convrot_int8 || t.int8_convrot_base)} tooltip="INT8 uses the fused quantized kernel; BF16 uses the vendor GEMM with the same stored online or pre-quantized ConvRot weights." />
								<FormSelect label="ConvRot backward" fieldPath="training.h3_convrot_int8_bwd" value={t.h3_convrot_int8_bwd || 'bf16'} options={['bf16', 'int8']} onchange={(e) => update('h3_convrot_int8_bwd', e.target.value)} disabled={!(t.h3_convrot_int8 || t.int8_convrot_base) || t.h3_convrot_int8_fwd === 'bf16'} tooltip="BF16 is the more accurate default; INT8 is faster and enables the fused LoRA epilogue for online and pre-quantized ConvRot weights." />
								{/if}
								<FormSelect label="Checkpoint offload dtype" fieldPath="training.gradient_checkpointing_cpu_offload_dtype" value={t.gradient_checkpointing_cpu_offload_dtype || 'none'} options={[{value:'none',label:'Native precision'},{value:'fp8_e4m3',label:'FP8 E4M3'}]} onchange={(e) => update('gradient_checkpointing_cpu_offload_dtype', e.target.value)} disabled={!t.gradient_checkpointing || !t.gradient_checkpointing_cpu_offload || !t.h3_reusable_activation_offload} tooltip="Wire dtype for CPU-offloaded checkpoint activations. FP8 E4M3 halves PCIe traffic and pinned host memory for BF16/FP16 activations at the cost of a slightly lossy recomputation. Requires reusable activation offload." invalid={fieldInvalid('training.gradient_checkpointing_cpu_offload_dtype')} error={fieldError('training.gradient_checkpointing_cpu_offload_dtype')} />
								<FormSelect label="Block swap granularity" fieldPath="training.block_swap_granularity" value={t.block_swap_granularity || 'block'} options={['block', 'layer']} onchange={(e) => update('block_swap_granularity', e.target.value)} disabled={!t.block_swap_h2d_only} tooltip="Stream packed transformer blocks for speed or individual frozen layers for lower VRAM." />
							</div>
						{:else}
						<div class="grid grid-cols-2 gap-x-4 gap-y-1">
							<FormToggle label="Fused QK norm + RoPE" fieldPath="training.ltx2_fused_norm_rope" checked={t.ltx2_fused_norm_rope ?? false} onchange={(e) => update('ltx2_fused_norm_rope', e.target.checked)} tooltip="Fuse Q/K RMSNorm and RoPE; typically saves about 6% step time on eligible BF16 CUDA shapes." />
							<FormToggle label="Fused norm/RoPE backward" fieldPath="training.ltx2_fused_norm_rope_backward" checked={t.ltx2_fused_norm_rope_backward ?? false} onchange={(e) => update('ltx2_fused_norm_rope_backward', e.target.checked)} disabled={!t.ltx2_fused_norm_rope} tooltip="Fuse the matching backward; usually adds another 1.5-3%." />
							<FormToggle label="Compact AV cross-AdaLN" fieldPath="training.ltx2_compact_av_cross_adaln" checked={t.ltx2_compact_av_cross_adaln ?? false} onchange={(e) => update('ltx2_compact_av_cross_adaln', e.target.checked)} disabled={t.ltx2_mode !== 'av'} tooltip="Reuse repeated AV cross-AdaLN timestep projections; useful when many tokens share conditioning timesteps." />
							<FormToggle label="FP8 placement scope" fieldPath="training.ltx2_fp8_placement_scope" checked={t.ltx2_fp8_placement_scope ?? false} onchange={(e) => update('ltx2_fp8_placement_scope', e.target.checked)} disabled={!(t.fp8_base && t.fp8_scaled)} tooltip="Avoid repeated scaled-FP8 placement checks during a forward; can save about 8% on short checkpointed workloads." />
							<FormToggle label="Attention auto-dispatch" fieldPath="training.ltx2_attn_auto_dispatch" checked={t.ltx2_attn_auto_dispatch ?? false} onchange={(e) => update('ltx2_attn_auto_dispatch', e.target.checked)} disabled={!t.sdpa} tooltip="Use cuDNN-prioritized SDPA for large maskless shapes; most useful for long sequences." />
							<FormToggle label="FlashAttention 4" fieldPath="training.ltx2_flash_attn_4" checked={t.ltx2_flash_attn_4 ?? false} onchange={(e) => update('ltx2_flash_attn_4', e.target.checked)} disabled={!t.sdpa || !(t.ltx2_attn_auto_dispatch ?? false)} tooltip="Use optional FlashAttention-4 for eligible large head-dim-128 shapes. Requires attention auto-dispatch and a compatible flash-attn-4 installation." />
							<FormToggle label="Preserve prompt K/V" fieldPath="training.ltx2_prompt_kv_checkpoint" checked={t.ltx2_prompt_kv_checkpoint ?? false} onchange={(e) => update('ltx2_prompt_kv_checkpoint', e.target.checked)} disabled={!t.gradient_checkpointing} tooltip="Avoid rebuilding video prompt K/V during checkpoint recomputation; useful for long prompts." />
							<FormToggle label="Trim padded prompt" fieldPath="training.ltx2_padded_prompt_trim" checked={t.ltx2_padded_prompt_trim ?? false} onchange={(e) => update('ltx2_padded_prompt_trim', e.target.checked)} tooltip="Remove a shared right-padded prompt tail before transfer and attention." />
							<FormToggle label="Partial gradient checkpointing" fieldPath="training.ltx2_partial_gradient_checkpointing" checked={t.ltx2_partial_gradient_checkpointing ?? false} onchange={(e) => update('ltx2_partial_gradient_checkpointing', e.target.checked)} disabled={!t.gradient_checkpointing} tooltip="Retain early-block activations for speed at higher VRAM cost; keep the checkpoint count near 48 for long sequences." />
							<FormToggle label="Bounded activation offload" fieldPath="training.ltx2_bounded_activation_offload" checked={t.ltx2_bounded_activation_offload ?? false} onchange={(e) => update('ltx2_bounded_activation_offload', e.target.checked)} disabled={!t.gradient_checkpointing} tooltip="Asynchronously offload only LTX checkpoint-boundary activations with bounded GPU run-ahead and backward prefetch. Experimental and default-off." />
							<FormToggle label="Compile inner LTX blocks" fieldPath="training.ltx2_compile_inner_blocks" checked={t.ltx2_compile_inner_blocks ?? false} onchange={(e) => update('ltx2_compile_inner_blocks', e.target.checked)} disabled={!t.compile || (t.blocks_to_swap ?? 0) > 0 || t.blockwise_checkpointing || t.gradient_checkpointing_cpu_offload} tooltip="Compile block compute while keeping checkpoint wrappers eager; measured faster for resident-weight LoRA." />
							<FormToggle label="Async backward block prefetch" fieldPath="training.ltx2_block_swap_async_backward" checked={t.ltx2_block_swap_async_backward ?? false} onchange={(e) => update('ltx2_block_swap_async_backward', e.target.checked)} disabled={!t.gradient_checkpointing || !t.use_pinned_memory_for_block_swap || !(t.blocks_to_swap > 0)} tooltip="Overlap the next pinned block load with backward compute; measured about 8% faster for 512×512×33 full fine-tuning." />
							<FormToggle label="Validate training tensors" fieldPath="training.ltx2_validate_training_tensors" checked={t.ltx2_validate_training_tensors ?? false} onchange={(e) => update('ltx2_validate_training_tensors', e.target.checked)} tooltip="Scan cached inputs, predictions, and targets for NaN/Inf every step. Enable only when diagnosing instability." />
							<FormField label="XM noise candidates" type="number" fieldPath="training.ltx2_xm_k" value={t.ltx2_xm_k ?? 1} oninput={(e) => update('ltx2_xm_k', Number(e.target.value))} min={1} max={32} step={1} tooltip="Forward Explorative Modeling candidates per sample. 1 disables XM; larger values add no-gradient scoring forwards before the selected training forward." />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField label="Compact min tokens" type="number" fieldPath="training.ltx2_compact_av_cross_adaln_min_tokens" value={t.ltx2_compact_av_cross_adaln_min_tokens ?? ''} oninput={(e) => update('ltx2_compact_av_cross_adaln_min_tokens', e.target.value ? Number(e.target.value) : null)} placeholder="256" min={1} disabled={!t.ltx2_compact_av_cross_adaln} />
							<FormField label="Prompt K/V limit (MiB)" type="number" fieldPath="training.ltx2_prompt_kv_checkpoint_max_mb" value={t.ltx2_prompt_kv_checkpoint_max_mb ?? ''} oninput={(e) => update('ltx2_prompt_kv_checkpoint_max_mb', e.target.value ? Number(e.target.value) : null)} placeholder="1024" min={0} disabled={!t.ltx2_prompt_kv_checkpoint} />
							<FormField label="Blocks to checkpoint" type="number" fieldPath="training.blocks_to_checkpoint" value={t.blocks_to_checkpoint ?? ''} oninput={(e) => update('blocks_to_checkpoint', e.target.value ? Number(e.target.value) : null)} placeholder="All" disabled={!t.blockwise_checkpointing && !t.ltx2_partial_gradient_checkpointing} tooltip="For partial checkpointing, use a lower count for short sequences and a count near 48 for long sequences." />
							<FormField label="Offload in-flight limit" type="number" fieldPath="training.ltx2_activation_offload_max_inflight" value={t.ltx2_activation_offload_max_inflight ?? ''} oninput={(e) => update('ltx2_activation_offload_max_inflight', e.target.value ? Number(e.target.value) : null)} placeholder="2" min={1} disabled={!t.ltx2_bounded_activation_offload} />
							<FormField label="Resident trailing blocks" type="number" fieldPath="training.ltx2_activation_offload_keep_trailing" value={t.ltx2_activation_offload_keep_trailing ?? ''} oninput={(e) => update('ltx2_activation_offload_keep_trailing', e.target.value ? Number(e.target.value) : null)} placeholder="2" min={0} disabled={!t.ltx2_bounded_activation_offload} />
							<FormField label="Offload minimum (MiB)" type="number" fieldPath="training.ltx2_activation_offload_min_mb" value={t.ltx2_activation_offload_min_mb ?? ''} oninput={(e) => update('ltx2_activation_offload_min_mb', e.target.value ? Number(e.target.value) : null)} placeholder="1" min={0} step="0.25" disabled={!t.ltx2_bounded_activation_offload} />
						</div>
						{/if}
					</div>
				</FormGroup>

			</div>

			<!-- Right column -->
			<div class="space-y-3">
				<FormGroup title="Output">
					<div class="space-y-2 pt-2">
						<PathInput fieldPath="training.output_dir" value={t.output_dir || ''} oninput={(e) => update('output_dir', e.target.value)} tooltip="Checkpoint save directory" invalid={fieldInvalid('training.output_dir')} error={fieldError('training.output_dir')} />
						<FormField fieldPath="training.output_name" value={t.output_name ?? 'minimax_h3_lora'} oninput={(e) => update('output_name', e.target.value)} tooltip="Checkpoint filename" />
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.save_every_n_epochs" value={t.save_every_n_epochs ?? ''} oninput={(e) => update('save_every_n_epochs', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Save every N epochs" />
							<FormField type="number" fieldPath="training.save_every_n_steps" value={t.save_every_n_steps ?? ''} oninput={(e) => update('save_every_n_steps', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Save every N steps" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormToggle fieldPath="training.save_state" checked={t.save_state ?? false} onchange={(e) => update('save_state', e.target.checked)} tooltip="Save optimizer state" />
							{#if t.model_type !== 'minimax_h3'}
							<FormSelect fieldPath="training.save_state_mode" value={t.save_state_mode || 'full'} options={saveStateModeOptions} onchange={(e) => update('save_state_mode', e.target.value)} disabled={!(t.save_state || t.save_state_on_train_end)} tooltip="Full can resume optimizer state. Minimal skips optimizer, scheduler, and dataloader state." />
							{/if}
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="training.log_with" value={t.log_with || ''} options={[{value:'',label:'None'},{value:'tensorboard',label:'TensorBoard'},{value:'wandb',label:'W&B'}]} onchange={(e) => update('log_with', e.target.value || null)} tooltip="Logging integration" />
							<PathInput fieldPath="training.logging_dir" value={t.logging_dir || ''} oninput={(e) => update('logging_dir', e.target.value)} disabled={!t.log_with} tooltip="Log directory" invalid={fieldInvalid('training.logging_dir')} error={fieldError('training.logging_dir')} />
						</div>
						{#if $advancedMode}
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.save_last_n_checkpoints" value={t.save_last_n_checkpoints ?? ''} oninput={(e) => update('save_last_n_checkpoints', e.target.value ? Number(e.target.value) : null)} placeholder="All" tooltip="Keep only the last N checkpoints (and their matching states), whether saving by epoch or by step" />
						</div>
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle label="Async checkpoint save" fieldPath="training.async_checkpoint_save" checked={t.async_checkpoint_save ?? false} onchange={(e) => update('async_checkpoint_save', e.target.checked)} tooltip="Snapshot periodic checkpoints to CPU and write them on a background thread. Reduces save pauses at the cost of roughly one checkpoint of additional system RAM; the final checkpoint and saved state stay synchronous." />
							<FormToggle fieldPath="training.save_state_on_train_end" checked={t.save_state_on_train_end ?? false} onchange={(e) => update('save_state_on_train_end', e.target.checked)} tooltip="Save state at training end" />
							{#if t.model_type !== 'minimax_h3'}
							<FormToggle fieldPath="training.save_checkpoint_metadata" checked={t.save_checkpoint_metadata ?? false} onchange={(e) => update('save_checkpoint_metadata', e.target.checked)} tooltip="Save JSON metadata alongside each checkpoint" />
							{/if}
							<FormToggle fieldPath="training.no_metadata" checked={t.no_metadata ?? false} onchange={(e) => update('no_metadata', e.target.checked)} tooltip="Skip metadata in checkpoint" />
							{#if t.model_type !== 'minimax_h3'}
							<FormToggle fieldPath="training.no_convert_to_comfy" checked={t.no_convert_to_comfy ?? false} onchange={(e) => update('no_convert_to_comfy', e.target.checked)} tooltip="Skip ComfyUI format conversion" />
							<FormToggle fieldPath="training.full_fp16" checked={t.full_fp16 ?? false} onchange={(e) => update('full_fp16', e.target.checked)} tooltip="FP16 gradients (stochastic rounding)" />
							<FormToggle fieldPath="training.full_bf16" checked={t.full_bf16 ?? false} onchange={(e) => update('full_bf16', e.target.checked)} tooltip="BF16 gradients (stochastic rounding)" />
							{/if}
						</div>
						{#if t.model_type !== 'minimax_h3'}
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="training.loss_type" value={t.loss_type || 'mse'} options={['mse', 'mae', 'l1', 'huber', 'smooth_l1']} onchange={(e) => update('loss_type', e.target.value)} tooltip="Loss function type" />
							<FormField type="number" fieldPath="training.huber_delta" value={t.huber_delta ?? 1.0} oninput={(e) => update('huber_delta', Number(e.target.value))} step="0.1" disabled={!['huber','smooth_l1'].includes(t.loss_type)} tooltip="Delta for Huber/smooth_l1 loss" />
						</div>
						{/if}
						<PathInput fieldPath="training.resume" value={t.resume || ''} oninput={(e) => update('resume', e.target.value)} showFiles tooltip="Resume training from saved state" />
						<div class="grid grid-cols-2 gap-2">
							<FormToggle fieldPath="training.autoresume" checked={t.autoresume ?? false} onchange={(e) => update('autoresume', e.target.checked)} tooltip="Auto-resume from latest state in output_dir" />
							{#if t.model_type !== 'minimax_h3'}
							<FormToggle fieldPath="training.reset_dataloader" checked={t.reset_dataloader ?? false} onchange={(e) => update('reset_dataloader', e.target.checked)} tooltip="Skip mid-epoch resume, restart epoch from beginning" />
							{/if}
						</div>
						{#if t.model_type !== 'minimax_h3'}
						<div class="grid grid-cols-2 gap-2">
							<FormToggle fieldPath="training.reset_optimizer" checked={t.reset_optimizer ?? false} onchange={(e) => update('reset_optimizer', e.target.checked)} tooltip="Clear optimizer momentum/variance on resume" />
							<FormToggle fieldPath="training.reset_optimizer_params" checked={t.reset_optimizer_params ?? false} onchange={(e) => update('reset_optimizer_params', e.target.checked)} tooltip="Reset lr/weight_decay to CLI values on resume" />
						</div>
						{/if}
						<FormField fieldPath="training.wandb_run_name" value={t.wandb_run_name || ''} oninput={(e) => update('wandb_run_name', e.target.value)} disabled={t.log_with !== 'wandb'} placeholder="Auto" tooltip="Weights & Biases run name" />
						<p class="text-xs" style="color: var(--text-muted);">To authenticate with W&amp;B, set <code>WANDB_API_KEY</code> or run <code>wandb login</code>.</p>
						<div class="grid grid-cols-2 gap-2">
							<FormField fieldPath="training.log_prefix" value={t.log_prefix || ''} oninput={(e) => update('log_prefix', e.target.value)} placeholder="None" tooltip="Prefix for log metrics" />
							<FormField fieldPath="training.log_tracker_name" value={t.log_tracker_name || ''} oninput={(e) => update('log_tracker_name', e.target.value)} placeholder="Auto" tooltip="Custom tracker/project name" />
						</div>
						<PathInput fieldPath="training.log_tracker_config" value={t.log_tracker_config || ''} oninput={(e) => update('log_tracker_config', e.target.value)} showFiles disabled={!t.log_with} tooltip="Optional tracker config TOML path." />
						<FormToggle fieldPath="training.log_config" checked={t.log_config ?? false} onchange={(e) => update('log_config', e.target.checked)} tooltip="Log the full training configuration at startup." />
						<FormField type="number" fieldPath="training.log_cuda_memory_every_n_steps" value={t.log_cuda_memory_every_n_steps ?? ''} oninput={(e) => update('log_cuda_memory_every_n_steps', e.target.value ? Number(e.target.value) : null)} placeholder="Off" tooltip="Log CUDA memory, fragmentation pressure, allocation retries, and OOMs every N steps" />
						<FormField fieldPath="training.training_comment" value={t.training_comment || ''} oninput={(e) => update('training_comment', e.target.value)} placeholder="Optional training comment" tooltip="Saved in checkpoint metadata" />
						{/if}
					</div>
				</FormGroup>

				{#if $advancedMode}
				<FormGroup title="Compile & CUDA">
					<div class="space-y-2 pt-2">
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="training.compile" checked={t.compile ?? false} onchange={(e) => update('compile', e.target.checked)} disabled={t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Enable torch.compile" />
							<FormToggle fieldPath="training.compile_fullgraph" checked={t.compile_fullgraph ?? false} onchange={(e) => update('compile_fullgraph', e.target.checked)} disabled={t.ltx2_model_parallel || t.ltx2_remote_stage || !t.compile} tooltip="Pass --compile_fullgraph." />
							{#if research}
							<FormToggle fieldPath="training.compile_auto_cache_size_limit" checked={t.compile_auto_cache_size_limit ?? false} onchange={(e) => update('compile_auto_cache_size_limit', e.target.checked)} disabled={!t.compile || t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Raise Dynamo cache limit based on compiled block count." />
							{/if}
							<FormToggle fieldPath="training.compile_fallback_to_eager" checked={t.compile_fallback_to_eager ?? false} onchange={(e) => update('compile_fallback_to_eager', e.target.checked)} disabled={!t.compile || t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Continue in eager mode if compile setup fails." />
							{#if t.model_type !== 'minimax_h3'}
							<FormToggle fieldPath="training.compile_cudagraph_mark_step" checked={t.compile_cudagraph_mark_step ?? false} onchange={(e) => update('compile_cudagraph_mark_step', e.target.checked)} disabled={!t.compile || t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Call the PyTorch CUDAGraph step marker each training step." />
							{/if}
							{#if research}
							<FormToggle fieldPath="training.cuda_allow_tf32" checked={t.cuda_allow_tf32 ?? false} onchange={(e) => update('cuda_allow_tf32', e.target.checked)} tooltip="Allow TF32 on Ampere+" />
							<FormToggle fieldPath="training.cuda_cudnn_benchmark" checked={t.cuda_cudnn_benchmark ?? false} onchange={(e) => update('cuda_cudnn_benchmark', e.target.checked)} tooltip="cuDNN benchmark mode" />
							{/if}
							<FormToggle fieldPath="training.disable_numpy_memmap" checked={t.disable_numpy_memmap ?? false} onchange={(e) => update('disable_numpy_memmap', e.target.checked)} tooltip="Disable numpy memmap model loading." />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField fieldPath="training.compile_backend" value={t.compile_backend || 'inductor'} oninput={(e) => update('compile_backend', e.target.value)} disabled={!t.compile || t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Compile backend" />
							<FormField fieldPath="training.compile_mode" value={t.compile_mode || ''} oninput={(e) => update('compile_mode', e.target.value)} placeholder="default" disabled={!t.compile || t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Compile mode (default, reduce-overhead, max-autotune)" />
							<FormSelect fieldPath="training.compile_dynamic" value={t.compile_dynamic === true ? 'true' : t.compile_dynamic === false ? '' : t.compile_dynamic || ''} options={[{value:'',label:'Default'},{value:'true',label:'true'},{value:'false',label:'false'},{value:'auto',label:'auto'}]} onchange={(e) => update('compile_dynamic', e.target.value || false)} disabled={!t.compile || t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="Value for --compile_dynamic." />
						</div>
						{#if research}
						<FormField fieldPath="training.inductor_config" value={t.inductor_config || ''} oninput={(e) => update('inductor_config', e.target.value)} placeholder="triton.cudagraphs=true ..." disabled={!t.compile || t.compile_backend !== 'inductor'} tooltip="Space- or comma-separated TorchInductor key=value overrides." />
						{/if}
						<div class="grid grid-cols-2 gap-2">
							{#if t.model_type !== 'minimax_h3'}
							<FormField type="number" fieldPath="training.cuda_memory_fraction" value={t.cuda_memory_fraction ?? ''} oninput={(e) => update('cuda_memory_fraction', e.target.value ? Number(e.target.value) : null)} placeholder="None" step="0.05" min={0} max={1} tooltip="Limit CUDA memory fraction" />
							{/if}
							{#if research}
							<FormField type="number" fieldPath="training.compile_cache_size_limit" value={t.compile_cache_size_limit ?? ''} oninput={(e) => update('compile_cache_size_limit', e.target.value ? Number(e.target.value) : null)} placeholder="Default" disabled={!t.compile || t.ltx2_model_parallel || t.ltx2_remote_stage} tooltip="torch.compile cache size limit" />
							{/if}
						</div>
						{#if research}
						<div class="grid grid-cols-2 gap-2">
							<FormField fieldPath="training.dynamo_backend" value={t.dynamo_backend || 'NO'} oninput={(e) => update('dynamo_backend', e.target.value || 'NO')} tooltip="Accelerate TorchDynamo backend. Default NO disables it." />
							<FormSelect fieldPath="training.dynamo_mode" value={t.dynamo_mode || ''} options={[{value:'',label:'Default'}, 'default', 'reduce-overhead', 'max-autotune']} onchange={(e) => update('dynamo_mode', e.target.value || null)} disabled={(t.dynamo_backend || 'NO').toUpperCase() === 'NO'} tooltip="TorchDynamo mode." />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.ddp_timeout" value={t.ddp_timeout ?? ''} oninput={(e) => update('ddp_timeout', e.target.value ? Number(e.target.value) : null)} placeholder="Accelerate default" min={1} tooltip="DDP timeout in minutes." />
						</div>
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="training.dynamo_fullgraph" checked={t.dynamo_fullgraph ?? false} onchange={(e) => update('dynamo_fullgraph', e.target.checked)} disabled={(t.dynamo_backend || 'NO').toUpperCase() === 'NO'} tooltip="TorchDynamo fullgraph mode." />
							<FormToggle fieldPath="training.dynamo_dynamic" checked={t.dynamo_dynamic ?? false} onchange={(e) => update('dynamo_dynamic', e.target.checked)} disabled={(t.dynamo_backend || 'NO').toUpperCase() === 'NO'} tooltip="TorchDynamo dynamic mode." />
							<FormToggle fieldPath="training.dynamo_use_regional_compilation" checked={t.dynamo_use_regional_compilation ?? false} onchange={(e) => update('dynamo_use_regional_compilation', e.target.checked)} disabled={(t.dynamo_backend || 'NO').toUpperCase() === 'NO'} tooltip="Request Accelerate regional compilation when supported." />
							<FormToggle fieldPath="training.ddp_gradient_as_bucket_view" checked={t.ddp_gradient_as_bucket_view ?? false} onchange={(e) => update('ddp_gradient_as_bucket_view', e.target.checked)} tooltip="Enable DDP gradient_as_bucket_view." />
							<FormToggle fieldPath="training.ddp_static_graph" checked={t.ddp_static_graph ?? false} onchange={(e) => update('ddp_static_graph', e.target.checked)} tooltip="Enable DDP static_graph." />
							<FormToggle label="DDP Find Unused" fieldPath="training.ddp_find_unused_parameters" checked={t.ddp_find_unused_parameters ?? false} onchange={(e) => update('ddp_find_unused_parameters', e.target.checked)} tooltip="Enable DDP find_unused_parameters for branchy training graphs." />
						</div>
						{/if}
					</div>
				</FormGroup>
				{/if}

				<FormGroup title="Sampling">
					<div class="space-y-2 pt-2">
						{#if t.model_type === 'minimax_h3'}
							<div class="grid grid-cols-2 gap-2">
								<FormField type="number" fieldPath="training.sample_every_n_steps" value={t.sample_every_n_steps ?? ''} oninput={(e) => update('sample_every_n_steps', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Generate an H3 validation sample every N steps" />
								<FormField type="number" fieldPath="training.sample_every_n_epochs" value={t.sample_every_n_epochs ?? ''} oninput={(e) => update('sample_every_n_epochs', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Generate an H3 validation sample every N epochs" />
							</div>
							<PathInput fieldPath="training.sample_prompts" value={t.sample_prompts || ''} oninput={(e) => update('sample_prompts', e.target.value)} showFiles tooltip="H3 sample prompts file" invalid={fieldInvalid('training.sample_prompts')} error={fieldError('training.sample_prompts')} />
							<div class="grid grid-cols-2 gap-x-4 gap-y-1">
								<FormToggle fieldPath="training.sample_at_first" checked={t.sample_at_first ?? false} onchange={(e) => update('sample_at_first', e.target.checked)} tooltip="Generate an H3 sample before training" />
							</div>
						{:else}
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="training.sample_sampling_preset" value={t.sample_sampling_preset || 'defaults'} options={[
								{ value: 'legacy', label: 'Legacy' },
								{ value: 'defaults', label: 'Defaults' },
								{ value: 'ltx20', label: 'LTX 2.0' },
								{ value: 'ltx23', label: 'LTX 2.3' },
								{ value: 'ltx23_hq', label: 'LTX 2.3 HQ' },
								{ value: 'distilled_two_stage', label: 'Distilled Two-Stage' }
							]} onchange={(e) => update('sample_sampling_preset', e.target.value)} tooltip="Validation sample preset. Blank numeric fields below inherit from this preset." />
							<FormSelect fieldPath="training.sample_use_default_negative_prompt" value={t.sample_use_default_negative_prompt === true ? 'true' : t.sample_use_default_negative_prompt === false ? 'false' : ''} options={[
								{ value: '', label: 'Auto' },
								{ value: 'true', label: 'On' },
								{ value: 'false', label: 'Off' }
							]} onchange={(e) => update('sample_use_default_negative_prompt', e.target.value === '' ? null : e.target.value === 'true')} tooltip="Use the built-in negative prompt for validation samples when the preset enables CFG." />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormSelect fieldPath="training.sample_sampler" value={t.sample_sampler || 'auto'} options={[
								{ value: 'auto', label: 'Auto' },
								{ value: 'res_2s', label: 'RES 2S' },
								{ value: 'euler', label: 'Euler' }
							]} onchange={(e) => update('sample_sampler', e.target.value)} tooltip="Validation sampler. Auto uses RES 2S for full LTX presets and Euler for distilled two-stage." />
							<FormSelect fieldPath="training.sample_sigma_schedule" value={t.sample_sigma_schedule || 'auto'} options={[
								{ value: 'auto', label: 'Auto' },
								{ value: 'ltx', label: 'LTX Shifted' },
								{ value: 'ltx_latent', label: 'LTX Latent Shift' },
								{ value: 'ltx23_distilled', label: 'LTX 2.3 Distilled' }
							]} onchange={(e) => update('sample_sigma_schedule', e.target.value)} tooltip="Validation sigma schedule. Auto uses latent-aware LTX sigmas; LTX Latent Shift is the explicit compatibility spelling." />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.sample_every_n_steps" value={t.sample_every_n_steps ?? ''} oninput={(e) => update('sample_every_n_steps', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Sample every N steps" />
							<FormField type="number" fieldPath="training.sample_every_n_epochs" value={t.sample_every_n_epochs ?? ''} oninput={(e) => update('sample_every_n_epochs', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" tooltip="Sample every N epochs" />
						</div>
						<PathInput fieldPath="training.sample_prompts" value={t.sample_prompts || ''} oninput={(e) => update('sample_prompts', e.target.value)} showFiles tooltip="Optional external prompts file. Leave blank to use prompts defined on the Samples page." invalid={fieldInvalid('training.sample_prompts')} error={fieldError('training.sample_prompts')} />
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="training.precache_sample_prompts" checked={t.precache_sample_prompts ?? false} onchange={(e) => update('precache_sample_prompts', e.target.checked)} tooltip="Run sample-prompt precaching from the training command." />
							<FormToggle fieldPath="training.use_precached_sample_prompts" checked={t.use_precached_sample_prompts ?? false} onchange={(e) => update('use_precached_sample_prompts', e.target.checked)} tooltip="Use cached text embeddings" />
							<FormToggle fieldPath="training.use_precached_sample_latents" checked={t.use_precached_sample_latents ?? false} onchange={(e) => update('use_precached_sample_latents', e.target.checked)} tooltip="Use cached I2V latents" />
							<FormToggle fieldPath="training.sample_with_offloading" checked={t.sample_with_offloading ?? false} onchange={(e) => update('sample_with_offloading', e.target.checked)} tooltip="Offload during sampling" />
							<FormToggle fieldPath="training.sample_merge_audio" checked={t.sample_merge_audio ?? false} onchange={(e) => update('sample_merge_audio', e.target.checked)} tooltip="Merge audio in samples" />
							<FormToggle fieldPath="training.sample_at_first" checked={t.sample_at_first ?? false} onchange={(e) => update('sample_at_first', e.target.checked)} tooltip="Generate samples before training" />
							<FormToggle fieldPath="training.sample_tiled_vae" checked={t.sample_tiled_vae ?? false} onchange={(e) => update('sample_tiled_vae', e.target.checked)} tooltip="Tiled VAE for sampling (saves VRAM)" />
						</div>
						<PathInput fieldPath="training.sample_prompts_cache" value={t.sample_prompts_cache || ''} oninput={(e) => update('sample_prompts_cache', e.target.value)} showFiles disabled={!t.use_precached_sample_prompts} tooltip="Cached text embeddings dir" />
						<PathInput fieldPath="training.sample_latents_cache" value={t.sample_latents_cache || ''} oninput={(e) => update('sample_latents_cache', e.target.value)} showFiles disabled={!t.use_precached_sample_latents} tooltip="Cached I2V conditioning latents (.pt)" />
						<FormField fieldPath="training.caption_field" value={t.caption_field || ''} oninput={(e) => update('caption_field', e.target.value)} placeholder="caption" tooltip="JSONL metadata field used as sample caption/prompt source." />
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.sample_vae_tile_size" value={t.sample_vae_tile_size ?? ''} oninput={(e) => update('sample_vae_tile_size', e.target.value ? Number(e.target.value) : null)} placeholder="Auto" disabled={!t.sample_tiled_vae} tooltip="Tiled VAE spatial tile size" />
							<FormField type="number" fieldPath="training.sample_vae_tile_overlap" value={t.sample_vae_tile_overlap ?? ''} oninput={(e) => update('sample_vae_tile_overlap', e.target.value ? Number(e.target.value) : null)} placeholder="64" disabled={!t.sample_tiled_vae} tooltip="Spatial tile overlap" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.sample_vae_temporal_tile_size" value={t.sample_vae_temporal_tile_size ?? ''} oninput={(e) => update('sample_vae_temporal_tile_size', e.target.value ? Number(e.target.value) : null)} placeholder="Off" disabled={!t.sample_tiled_vae} tooltip="Temporal tile size (0=disabled)" />
							<FormField type="number" fieldPath="training.sample_vae_temporal_tile_overlap" value={t.sample_vae_temporal_tile_overlap ?? ''} oninput={(e) => update('sample_vae_temporal_tile_overlap', e.target.value ? Number(e.target.value) : null)} placeholder="8" disabled={!t.sample_tiled_vae} tooltip="Temporal tile overlap" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.video_cfg_scale" value={t.video_cfg_scale ?? ''} oninput={(e) => update('video_cfg_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Video CFG scale override for validation samples" />
							<FormField type="number" fieldPath="training.audio_cfg_scale" value={t.audio_cfg_scale ?? ''} oninput={(e) => update('audio_cfg_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Audio CFG scale override for validation samples" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.video_rescale_scale" value={t.video_rescale_scale ?? ''} oninput={(e) => update('video_rescale_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Video CFG rescale override for validation samples" />
							<FormField type="number" fieldPath="training.audio_rescale_scale" value={t.audio_rescale_scale ?? ''} oninput={(e) => update('audio_rescale_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Audio CFG rescale override for validation samples" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.video_modality_scale" value={t.video_modality_scale ?? ''} oninput={(e) => update('video_modality_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Video A2V modality guidance override" />
							<FormField type="number" fieldPath="training.audio_modality_scale" value={t.audio_modality_scale ?? ''} oninput={(e) => update('audio_modality_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Audio V2A modality guidance override" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.stg_scale" value={t.stg_scale ?? ''} oninput={(e) => update('stg_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Preset" step="0.1" tooltip="Spatio-temporal guidance scale." />
							<FormSelect fieldPath="training.stg_mode" value={t.stg_mode || ''} options={[{value:'',label:'Preset'}, 'video', 'audio', 'both']} onchange={(e) => update('stg_mode', e.target.value || null)} tooltip="Which modality STG perturbs." />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField fieldPath="training.stg_blocks" value={t.stg_blocks || ''} oninput={(e) => update('stg_blocks', e.target.value)} placeholder="0 1 2" tooltip="Transformer block indices for STG. Space separated." />
							<FormField type="number" fieldPath="training.rescale_scale" value={t.rescale_scale ?? ''} oninput={(e) => update('rescale_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Default" step="0.1" tooltip="Shared CFG rescale fallback for video/audio rescale scales." />
						</div>
						{#if $advancedMode}
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="training.sample_disable_audio" checked={t.sample_disable_audio ?? false} onchange={(e) => update('sample_disable_audio', e.target.checked)} tooltip="Disable audio sampling" />
							<FormToggle fieldPath="training.sample_two_stage" checked={t.sample_two_stage ?? false} onchange={(e) => update('sample_two_stage', e.target.checked)} tooltip="Two-stage spatial upsampling" />
							<FormToggle fieldPath="training.sample_audio_only" checked={t.sample_audio_only ?? false} onchange={(e) => update('sample_audio_only', e.target.checked)} tooltip="Audio-only samples" />
							<FormToggle fieldPath="training.sample_disable_flash_attn" checked={t.sample_disable_flash_attn ?? false} onchange={(e) => update('sample_disable_flash_attn', e.target.checked)} tooltip="Disable flash attention during sampling" />
							<FormToggle fieldPath="training.sample_i2v_token_timestep_mask" checked={t.sample_i2v_token_timestep_mask ?? true} onchange={(e) => update('sample_i2v_token_timestep_mask', e.target.checked)} tooltip="Token timestep mask for I2V sampling" />
							<FormToggle fieldPath="training.sample_audio_subprocess" checked={t.sample_audio_subprocess ?? true} onchange={(e) => update('sample_audio_subprocess', e.target.checked)} tooltip="Run audio sampling in subprocess" />
							<FormToggle fieldPath="training.sample_include_reference" checked={t.sample_include_reference ?? false} onchange={(e) => update('sample_include_reference', e.target.checked)} tooltip="Show V2V reference side-by-side" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.reference_downscale" value={t.reference_downscale ?? 1} oninput={(e) => update('reference_downscale', Number(e.target.value))} min={1} disabled={!t.sample_include_reference} tooltip="V2V reference downscale factor" />
							<FormField type="number" fieldPath="training.reference_frames" value={t.reference_frames ?? 1} oninput={(e) => update('reference_frames', Number(e.target.value))} min={1} disabled={!t.sample_include_reference} tooltip="Number of reference frames" />
						</div>
						{#if t.sample_two_stage}
						<div class="grid grid-cols-3 gap-2">
							<PathInput fieldPath="training.spatial_upsampler_path" value={t.spatial_upsampler_path || ''} oninput={(e) => update('spatial_upsampler_path', e.target.value)} showFiles tooltip="Spatial upsampler model path" invalid={fieldInvalid('training.spatial_upsampler_path')} error={fieldError('training.spatial_upsampler_path')} />
							<PathInput fieldPath="training.temporal_upsampler_path" value={t.temporal_upsampler_path || ''} oninput={(e) => update('temporal_upsampler_path', e.target.value)} showFiles tooltip="Temporal upsampler model path" invalid={fieldInvalid('training.temporal_upsampler_path')} error={fieldError('training.temporal_upsampler_path')} />
							<PathInput fieldPath="training.distilled_lora_path" value={t.distilled_lora_path || ''} oninput={(e) => update('distilled_lora_path', e.target.value)} showFiles tooltip="Distilled LoRA for stage 2" />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="training.sample_stage2_steps" value={t.sample_stage2_steps ?? 3} oninput={(e) => update('sample_stage2_steps', Number(e.target.value))} min={1} tooltip="Number of denoising steps for stage 2" />
							<FormField type="number" fieldPath="training.sample_stage1_distilled_lora_multiplier" value={t.sample_stage1_distilled_lora_multiplier ?? ''} oninput={(e) => update('sample_stage1_distilled_lora_multiplier', e.target.value ? Number(e.target.value) : null)} min={0} step="0.05" placeholder="Auto" tooltip="Distilled LoRA multiplier for stage 1. Auto uses 0.25 with RES 2S." />
							<FormField type="number" fieldPath="training.sample_stage2_distilled_lora_multiplier" value={t.sample_stage2_distilled_lora_multiplier ?? ''} oninput={(e) => update('sample_stage2_distilled_lora_multiplier', e.target.value ? Number(e.target.value) : null)} min={0} step="0.05" placeholder="Auto" tooltip="Distilled LoRA multiplier for stage 2. Auto uses 0.5 with RES 2S." />
						</div>
						{/if}
						{/if}
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="training.width" value={t.width ?? ''} oninput={(e) => update('width', e.target.value ? Number(e.target.value) : null)} min={64} step={64} placeholder="Preset" tooltip="Sample width override" />
							<FormField type="number" fieldPath="training.height" value={t.height ?? ''} oninput={(e) => update('height', e.target.value ? Number(e.target.value) : null)} min={64} step={64} placeholder="Preset" tooltip="Sample height override" />
							<FormField type="number" fieldPath="training.sample_num_frames" value={t.sample_num_frames ?? ''} oninput={(e) => update('sample_num_frames', e.target.value ? Number(e.target.value) : null)} min={1} placeholder="Preset" tooltip="Sample frame count override" />
						</div>
						{/if}
					</div>
				</FormGroup>

				{#if $advancedMode}
				{#if t.model_type !== 'minimax_h3'}
				<FormGroup title="Loss & Misc">
					<div class="space-y-2 pt-2">
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="training.video_loss_weight" value={t.video_loss_weight ?? 1.0} oninput={(e) => update('video_loss_weight', Number(e.target.value))} step="0.1" tooltip="Video loss multiplier" />
							<FormField type="number" fieldPath="training.audio_loss_weight" value={t.audio_loss_weight ?? 1.0} oninput={(e) => update('audio_loss_weight', Number(e.target.value))} step="0.1" tooltip="Audio loss multiplier" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" label="IC Reference Probability" fieldPath="training.ic_lora_ref_probability" value={t.ic_lora_ref_probability ?? 1.0} oninput={(e) => update('ic_lora_ref_probability', Number(e.target.value))} min={0} max={1} step="0.05" tooltip="Probability that an eligible sample uses its IC-LoRA reference when no conditioning recipe owns this setting." />
							<FormField type="number" label="Reference Temporal Scale" fieldPath="training.reference_temporal_scale" value={t.reference_temporal_scale ?? 1} oninput={(e) => update('reference_temporal_scale', Number(e.target.value))} min={1} tooltip="Temporal scale applied to cached reference latents." />
						</div>
						<FormToggle fieldPath="training.preserve_audio_timing" checked={t.preserve_audio_timing ?? false} onchange={(e) => update('preserve_audio_timing', e.target.checked)} tooltip="Preserve original audio duration by skipping audio time-stretching and duration alignment." />
					</div>
				</FormGroup>
				{/if}

				<FormGroup title={t.model_type === 'minimax_h3' ? 'Diagnostics and saving' : 'Diagnostics, Saving & EMA'}>
					<div class="space-y-2 pt-2">
						<div class="grid grid-cols-3 gap-2">
							<FormSelect label="Save Precision" fieldPath="training.save_precision" value={t.save_precision || ''} options={[{value:'',label:'Trainer default'}, 'float', 'fp32', 'fp16', 'bf16']} onchange={(e) => update('save_precision', e.target.value || null)} tooltip="Precision used when saving network weights." />
							{#if t.model_type !== 'minimax_h3'}
							<FormField type="number" label="EMA Decay" fieldPath="training.ema_decay" value={t.ema_decay ?? 0.9999} oninput={(e) => update('ema_decay', Number(e.target.value))} min={0} max={1} step="0.0001" disabled={!t.use_ema} />
							<FormField type="number" label="EMA Start Step" fieldPath="training.ema_update_after_step" value={t.ema_update_after_step ?? 100} oninput={(e) => update('ema_update_after_step', Number(e.target.value))} min={0} disabled={!t.use_ema} />
							<FormField type="number" label="EMA Update Every" fieldPath="training.ema_update_every" value={t.ema_update_every ?? 1} oninput={(e) => update('ema_update_every', Number(e.target.value))} min={1} disabled={!t.use_ema} />
							{/if}
						</div>
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							{#if t.model_type !== 'minimax_h3'}
							<FormToggle label="EMA" fieldPath="training.use_ema" checked={t.use_ema ?? false} onchange={(e) => update('use_ema', e.target.checked)} tooltip="Maintain EMA adapter weights for validation and saving." />
							<FormToggle label="Save EMA Only" fieldPath="training.save_ema_only" checked={t.save_ema_only ?? false} onchange={(e) => update('save_ema_only', e.target.checked)} disabled={!t.use_ema} />
							<FormToggle label="EMA CPU Offload" fieldPath="training.ema_cpu_offload" checked={t.ema_cpu_offload ?? false} onchange={(e) => update('ema_cpu_offload', e.target.checked)} disabled={!t.use_ema} />
							{/if}
							<FormToggle label="Log Gradient Metrics" fieldPath="training.log_grad_metrics" checked={t.log_grad_metrics ?? false} onchange={(e) => update('log_grad_metrics', e.target.checked)} tooltip="Log pre-clipping gradient norm metrics; adds a small synchronization cost." />
							{#if t.model_type !== 'minimax_h3'}
							<FormToggle label="Debug Dataset" fieldPath="training.debug_dataset" checked={t.debug_dataset ?? false} onchange={(e) => update('debug_dataset', e.target.checked)} tooltip="Run the trainer's dataset debug path." />
							{/if}
						</div>
					</div>
				</FormGroup>

				<FormGroup title="Metadata">
					<div class="space-y-2 pt-2">
						<FormField fieldPath="training.metadata_title" value={t.metadata_title || ''} oninput={(e) => update('metadata_title', e.target.value)} placeholder="LoRA name" tooltip="Model card title" />
						<FormField fieldPath="training.metadata_author" value={t.metadata_author || ''} oninput={(e) => update('metadata_author', e.target.value)} tooltip="Model card author" />
						<FormField fieldPath="training.metadata_description" value={t.metadata_description || ''} oninput={(e) => update('metadata_description', e.target.value)} tooltip="Model card description" />
						<div class="grid grid-cols-2 gap-2">
							<FormField fieldPath="training.metadata_license" value={t.metadata_license || ''} oninput={(e) => update('metadata_license', e.target.value)} placeholder="e.g. mit" tooltip="SPDX license identifier" />
							<FormField fieldPath="training.metadata_tags" value={t.metadata_tags || ''} oninput={(e) => update('metadata_tags', e.target.value)} placeholder="tag1,tag2" tooltip="Comma-separated tags" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField fieldPath="training.metadata_reso" value={t.metadata_reso || ''} oninput={(e) => update('metadata_reso', e.target.value)} placeholder="1024,1024" tooltip="Metadata resolution string." />
							<FormField fieldPath="training.metadata_arch" value={t.metadata_arch || ''} oninput={(e) => update('metadata_arch', e.target.value)} placeholder="Optional" tooltip="Custom architecture metadata." />
						</div>
					</div>
				</FormGroup>

				<FormGroup title="HuggingFace Upload">
					<div class="space-y-2 pt-2">
						<FormField fieldPath="training.huggingface_repo_id" value={t.huggingface_repo_id || ''} oninput={(e) => update('huggingface_repo_id', e.target.value)} placeholder="user/model" tooltip="HuggingFace repo id (user/model)" />
						<div class="grid grid-cols-2 gap-2">
							<FormField fieldPath="training.huggingface_repo_type" value={t.huggingface_repo_type || ''} oninput={(e) => update('huggingface_repo_type', e.target.value)} placeholder="model" tooltip="HuggingFace repo type" />
							<FormField fieldPath="training.huggingface_repo_visibility" value={t.huggingface_repo_visibility || ''} oninput={(e) => update('huggingface_repo_visibility', e.target.value)} placeholder="private" tooltip="Repo visibility (public/private)" />
						</div>
						<FormField fieldPath="training.huggingface_path_in_repo" value={t.huggingface_path_in_repo || ''} oninput={(e) => update('huggingface_path_in_repo', e.target.value)} placeholder="/" tooltip="Upload path within repo" />
						<p class="text-xs" style="color: var(--text-muted);">To authenticate with Hugging Face, set <code>HF_TOKEN</code> or run <code>hf auth login</code>.</p>
						<div class="grid grid-cols-3 gap-x-4 gap-y-1">
							<FormToggle fieldPath="training.save_state_to_huggingface" checked={t.save_state_to_huggingface ?? false} onchange={(e) => update('save_state_to_huggingface', e.target.checked)} tooltip="Also upload saved training state" />
							<FormToggle fieldPath="training.resume_from_huggingface" checked={t.resume_from_huggingface ?? false} onchange={(e) => update('resume_from_huggingface', e.target.checked)} tooltip="Resume training from HuggingFace" />
							<FormToggle fieldPath="training.async_upload" checked={t.async_upload ?? false} onchange={(e) => update('async_upload', e.target.checked)} tooltip="Upload checkpoints asynchronously" />
						</div>
					</div>
				</FormGroup>
				{/if}
			</div>
		</div>

		{#if $advancedMode}
			{#if t.model_type === 'minimax_h3' && (t.h3_training_type || 'lora') === 'lora'}
			<FormGroup title="MiniMax H3 · Advanced options">
				<div class="space-y-3 pt-2">
					{#if research}
					<div class="grid grid-cols-2 gap-2">
						<FormField label="CFG consistency weight" fieldPath="training.h3_cfg_consistency_weight" type="number" min={0} step="any" value={t.h3_cfg_consistency_weight ?? 0} oninput={(e) => update('h3_cfg_consistency_weight', Number(e.target.value))} tooltip="Zero disables this loss. Cache empty guidance before enabling." />
						<FormField label="CFG consistency probability" fieldPath="training.h3_cfg_consistency_probability" type="number" min={0} max={1} step="any" value={t.h3_cfg_consistency_probability ?? 1} oninput={(e) => update('h3_cfg_consistency_probability', Number(e.target.value))} />
						<FormField label="CFG video scales" fieldPath="training.h3_cfg_consistency_video_scale" value={t.h3_cfg_consistency_video_scale || ''} placeholder="1.07,2.09,3.31,3.59" oninput={(e) => update('h3_cfg_consistency_video_scale', e.target.value)} />
						<FormField label="CFG audio scales" fieldPath="training.h3_cfg_consistency_audio_scale" value={t.h3_cfg_consistency_audio_scale || ''} placeholder="1.16,1.69,2.04,2.07" oninput={(e) => update('h3_cfg_consistency_audio_scale', e.target.value)} />
						<FormToggle label="Stage CFG backward passes" fieldPath="training.h3_cfg_consistency_staged" checked={t.h3_cfg_consistency_staged ?? false} onchange={(e) => update('h3_cfg_consistency_staged', e.target.checked)} />
						<FormSelect label="CFG target" fieldPath="training.h3_cfg_consistency_target" value={t.h3_cfg_consistency_target ?? 'base_prompt'} options={['base_prompt', 'velocity']} onchange={(e) => update('h3_cfg_consistency_target', e.target.value)} />
						<FormSelect label="CFG normalization" fieldPath="training.h3_cfg_consistency_normalize" value={t.h3_cfg_consistency_normalize ?? 'inv_s'} options={['inv_s', 'none']} onchange={(e) => update('h3_cfg_consistency_normalize', e.target.value)} />
						<FormField label="Primary FM weight" fieldPath="training.h3_cfg_consistency_fm_weight" type="number" min={0} step="any" value={t.h3_cfg_consistency_fm_weight ?? 1} oninput={(e) => update('h3_cfg_consistency_fm_weight', Number(e.target.value))} />
						<FormField label="Empty FM weight" fieldPath="training.h3_cfg_consistency_empty_fm_weight" type="number" min={0} step="any" value={t.h3_cfg_consistency_empty_fm_weight ?? 0} oninput={(e) => update('h3_cfg_consistency_empty_fm_weight', Number(e.target.value))} />
						<FormToggle label="Detach empty CFG branch" fieldPath="training.h3_cfg_consistency_detach_empty" checked={t.h3_cfg_consistency_detach_empty ?? false} onchange={(e) => update('h3_cfg_consistency_detach_empty', e.target.checked)} />
						<FormField label="Video attention isolation weight" fieldPath="training.h3_attn_vid_iso_weight" type="number" min={0} step="any" value={t.h3_attn_vid_iso_weight ?? 0} oninput={(e) => update('h3_attn_vid_iso_weight', Number(e.target.value))} />
						<FormField label="Isolation Q, K, V, output weights" fieldPath="training.h3_attn_vid_iso_qkv_out_weights" value={t.h3_attn_vid_iso_qkv_out_weights ?? '0.1,1.0,1.0,0.5'} oninput={(e) => update('h3_attn_vid_iso_qkv_out_weights', e.target.value)} />
						<FormField label="Isolation blocks" fieldPath="training.h3_attn_vid_iso_blocks" value={t.h3_attn_vid_iso_blocks ?? '0:10'} oninput={(e) => update('h3_attn_vid_iso_blocks', e.target.value)} />
						<FormField label="Isolation token limit" fieldPath="training.h3_attn_vid_iso_max_tokens" type="number" min={0} step="1" value={t.h3_attn_vid_iso_max_tokens ?? 256} oninput={(e) => update('h3_attn_vid_iso_max_tokens', Number(e.target.value))} />
						<FormSelect label="Isolation output mode" fieldPath="training.h3_attn_vid_iso_out_mode" value={t.h3_attn_vid_iso_out_mode ?? 'empty'} options={['empty', 'all']} onchange={(e) => update('h3_attn_vid_iso_out_mode', e.target.value)} />
						<FormSelect label="Isolation loss" fieldPath="training.h3_attn_vid_iso_loss_mode" value={t.h3_attn_vid_iso_loss_mode ?? 'mse'} options={['mse', 'rms']} onchange={(e) => update('h3_attn_vid_iso_loss_mode', e.target.value)} />
						<FormField label="Empty text isolation weight" fieldPath="training.h3_attn_vid_iso_empty_text_weight" type="number" min={0} step="any" value={t.h3_attn_vid_iso_empty_text_weight ?? 0} oninput={(e) => update('h3_attn_vid_iso_empty_text_weight', Number(e.target.value))} />
					</div>
					<FormField label="Extra network args" fieldPath="training.network_args" value={t.network_args || ''} oninput={(e) => update('network_args', e.target.value)} placeholder="loraplus_lr_ratio=2" tooltip="Space-separated key=value settings. For stock H3 LoRA, loraplus_lr_ratio sets the up/down learning-rate ratio." />
					{/if}
					<div class="grid grid-cols-2 xl:grid-cols-4 gap-2">
						{#if research}
						<FormField fieldPath="training.h3_lora_targets" value={t.h3_lora_targets || ''} oninput={(e) => update('h3_lora_targets', e.target.value || null)} placeholder="Target patterns" />
						{/if}
						<FormSelect fieldPath="training.h3_loss_mask_normalization" value={t.h3_loss_mask_normalization || 'weighted'} options={['weighted', 'full']} onchange={(e) => update('h3_loss_mask_normalization', e.target.value)} />
						{#if research}
						<FormField type="number" fieldPath="training.h3_guidance_audio_scale" value={t.h3_guidance_audio_scale ?? ''} oninput={(e) => update('h3_guidance_audio_scale', e.target.value ? Number(e.target.value) : null)} placeholder="Auto" step="0.1" />
						{/if}
						<FormField type="number" fieldPath="training.reference_video_fps" value={t.reference_video_fps ?? 0} oninput={(e) => updateH3ReferenceVideoSizing('fps', Number(e.target.value))} min={0} step="0.1" />
						<FormToggle label="Reference source-time RoPE" fieldPath="training.h3_reference_video_stride_rope" checked={t.h3_reference_video_stride_rope ?? false} onchange={(e) => updateH3ReferenceVideoStride(e.target.checked)} tooltip="Use source-time positions for subsampled video references; match inference." />
						<FormField type="number" fieldPath="training.h3_max_caption_tokens" value={t.h3_max_caption_tokens ?? 0} oninput={(e) => update('h3_max_caption_tokens', Number(e.target.value))} min={0} />
						<FormField type="number" fieldPath="training.h3_qwen_control_dropout_rate" value={t.h3_qwen_control_dropout_rate ?? 0} oninput={(e) => update('h3_qwen_control_dropout_rate', Number(e.target.value))} min={0} max={1} step="0.05" />
						{#if research}
						<FormField type="number" fieldPath="training.h3_profile_steps" value={t.h3_profile_steps ?? 0} oninput={(e) => update('h3_profile_steps', Number(e.target.value))} min={0} />
						<FormField type="number" fieldPath="training.h3_term_grad_every" value={t.h3_term_grad_every ?? 0} oninput={(e) => update('h3_term_grad_every', Number(e.target.value))} min={0} />
						<FormField type="number" fieldPath="training.h3_adapter_stats_every" value={t.h3_adapter_stats_every ?? 0} oninput={(e) => update('h3_adapter_stats_every', Number(e.target.value))} min={0} />
						<FormField type="number" fieldPath="training.h3_adapter_ema_decay" value={t.h3_adapter_ema_decay ?? 0} oninput={(e) => update('h3_adapter_ema_decay', Number(e.target.value))} min={0} max={1} step="0.001" />
						{/if}
					</div>
					<div class="grid grid-cols-2 xl:grid-cols-5 gap-x-4 gap-y-1">
						<FormToggle fieldPath="training.h3_audio_only_spatial_tokens" checked={t.h3_audio_only_spatial_tokens ?? false} onchange={(e) => update('h3_audio_only_spatial_tokens', e.target.checked)} />
						{#if research}
						<FormToggle fieldPath="training.h3_adapter_prompt_only" checked={t.h3_adapter_prompt_only ?? false} onchange={(e) => update('h3_adapter_prompt_only', e.target.checked)} />
						<FormToggle fieldPath="training.h3_fused_trainable_adaln" checked={t.h3_fused_trainable_adaln ?? false} onchange={(e) => update('h3_fused_trainable_adaln', e.target.checked)} />
						<FormToggle fieldPath="training.h3_fused_elementwise" checked={t.h3_fused_elementwise ?? false} onchange={(e) => update('h3_fused_elementwise', e.target.checked)} />
						<FormToggle fieldPath="training.h3_train_sigma_bins" checked={t.h3_train_sigma_bins ?? false} onchange={(e) => update('h3_train_sigma_bins', e.target.checked)} />
						{/if}
						<FormToggle label="Log step telemetry" fieldPath="training.h3_log_step_telemetry" checked={t.h3_log_step_telemetry ?? false} onchange={(e) => update('h3_log_step_telemetry', e.target.checked)} error={fieldError('training.h3_log_step_telemetry')} />
						<FormSelect label="NaN guard" fieldPath="training.h3_nan_guard" value={t.h3_nan_guard === false ? 'disabled' : 'auto'} onchange={(e) => update('h3_nan_guard', e.target.value === 'disabled' ? false : null)} error={fieldError('training.h3_nan_guard')} options={[{value:'auto', label:'Automatic'}, {value:'disabled', label:'Disabled'}]} />
						<FormToggle fieldPath="training.h3_validation_std" checked={t.h3_validation_std ?? false} onchange={(e) => update('h3_validation_std', e.target.checked)} />
					</div>
					{#if research}
					<FormGroup title="Rollout supervision" collapsed={true}>
						<div class="grid grid-cols-2 xl:grid-cols-4 gap-2 pt-2">
							<FormToggle fieldPath="training.h3_rollout_supervision" checked={t.h3_rollout_supervision ?? false} onchange={(e) => update('h3_rollout_supervision', e.target.checked)} />
							<PathInput fieldPath="training.h3_rollout_teacher_config" value={t.h3_rollout_teacher_config || ''} oninput={(e) => update('h3_rollout_teacher_config', e.target.value || null)} showFiles />
							<FormSelect fieldPath="training.h3_rollout_teacher_privilege" value={t.h3_rollout_teacher_privilege || 'auto'} options={['auto', 'qwen', 'reference', 'keyframe', 'caption']} onchange={(e) => update('h3_rollout_teacher_privilege', e.target.value)} />
							<FormSelect fieldPath="training.h3_rollout_prefix" value={t.h3_rollout_prefix || 'student'} options={['student', 'teacher']} onchange={(e) => update('h3_rollout_prefix', e.target.value)} />
							<FormField type="number" fieldPath="training.h3_rollout_probability" value={t.h3_rollout_probability ?? 0.5} oninput={(e) => update('h3_rollout_probability', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormField type="number" fieldPath="training.h3_rollout_steps" value={t.h3_rollout_steps ?? 2} oninput={(e) => update('h3_rollout_steps', Number(e.target.value))} min={1} />
							<FormField type="number" fieldPath="training.h3_rollout_window" value={t.h3_rollout_window ?? 1} oninput={(e) => update('h3_rollout_window', Number(e.target.value))} min={1} />
							<FormField type="number" fieldPath="training.h3_rollout_stop_min" value={t.h3_rollout_stop_min ?? 0} oninput={(e) => update('h3_rollout_stop_min', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormField type="number" fieldPath="training.h3_rollout_teacher_magnitude_weight" value={t.h3_rollout_teacher_magnitude_weight ?? 1} oninput={(e) => update('h3_rollout_teacher_magnitude_weight', Number(e.target.value))} min={0} step="0.1" />
							<FormField type="number" fieldPath="training.h3_rollout_null_anchor_weight" value={t.h3_rollout_null_anchor_weight ?? 0} oninput={(e) => update('h3_rollout_null_anchor_weight', Number(e.target.value))} min={0} step="0.1" />
							<FormField type="number" fieldPath="training.h3_rollout_field_floor" value={t.h3_rollout_field_floor ?? 0} oninput={(e) => update('h3_rollout_field_floor', Number(e.target.value))} min={0} step="0.1" />
							<FormField type="number" fieldPath="training.h3_rollout_field_cap" value={t.h3_rollout_field_cap ?? 0} oninput={(e) => update('h3_rollout_field_cap', Number(e.target.value))} min={0} step="0.1" />
							<FormSelect fieldPath="training.h3_rollout_field_floor_direction" value={t.h3_rollout_field_floor_direction || 'self'} options={['self', 'teacher']} onchange={(e) => update('h3_rollout_field_floor_direction', e.target.value)} />
							<FormField type="number" fieldPath="training.h3_rollout_field_floor_sigma_max" value={t.h3_rollout_field_floor_sigma_max ?? 1} oninput={(e) => update('h3_rollout_field_floor_sigma_max', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormField type="number" fieldPath="training.h3_rollout_field_floor_sigma_min" value={t.h3_rollout_field_floor_sigma_min ?? 0} oninput={(e) => update('h3_rollout_field_floor_sigma_min', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormToggle fieldPath="training.h3_rollout_stop_shifted" checked={t.h3_rollout_stop_shifted ?? false} onchange={(e) => update('h3_rollout_stop_shifted', e.target.checked)} />
							<FormToggle fieldPath="training.h3_rollout_fused_teacher" checked={t.h3_rollout_fused_teacher ?? false} onchange={(e) => update('h3_rollout_fused_teacher', e.target.checked)} />
						</div>
					</FormGroup>
					<FormGroup title="Guidance and measured variance" collapsed={true}>
						<div class="grid grid-cols-2 xl:grid-cols-4 gap-2 pt-2">
							<FormField type="number" fieldPath="training.h3_guidance_scale_sigma_max" value={t.h3_guidance_scale_sigma_max ?? 1} oninput={(e) => update('h3_guidance_scale_sigma_max', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormField type="number" fieldPath="training.h3_guidance_null_anchor_weight" value={t.h3_guidance_null_anchor_weight ?? 0} oninput={(e) => update('h3_guidance_null_anchor_weight', Number(e.target.value))} min={0} step="0.1" />
							<FormField type="number" fieldPath="training.h3_guidance_null_anchor_weight_end" value={t.h3_guidance_null_anchor_weight_end ?? ''} oninput={(e) => update('h3_guidance_null_anchor_weight_end', e.target.value ? Number(e.target.value) : null)} placeholder="Constant" min={0} step="0.1" />
							<FormField type="number" fieldPath="training.h3_guidance_null_anchor_probability" value={t.h3_guidance_null_anchor_probability ?? 1} oninput={(e) => update('h3_guidance_null_anchor_probability', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormField type="number" fieldPath="training.h3_guidance_null_anchor_sigma_min" value={t.h3_guidance_null_anchor_sigma_min ?? 0} oninput={(e) => update('h3_guidance_null_anchor_sigma_min', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormToggle label="Reuse empty null anchor" fieldPath="training.h3_null_anchor_reuse_empty" checked={t.h3_null_anchor_reuse_empty ?? false} onchange={(e) => update('h3_null_anchor_reuse_empty', e.target.checked)} disabled={!t.h3_guidance_distillation_scale || t.h3_guidance_null_source !== 'frozen' || !(t.h3_guidance_null_anchor_weight > 0)} tooltip="Reuse the guidance step's frozen empty-prompt prediction as the null-anchor reference, saving one transformer pass." invalid={fieldInvalid('training.h3_null_anchor_reuse_empty')} error={fieldError('training.h3_null_anchor_reuse_empty')} />
							<FormToggle label="Shared null-anchor draws" fieldPath="training.h3_null_anchor_shared_draws" checked={t.h3_null_anchor_shared_draws ?? false} onchange={(e) => update('h3_null_anchor_shared_draws', e.target.checked)} disabled={!(t.h3_guidance_null_anchor_weight > 0) || t.h3_null_anchor_reuse_empty} tooltip="Replay the student's entry RNG for the frozen null-anchor reference so both sides use the same conditioning-noise draw." invalid={fieldInvalid('training.h3_null_anchor_shared_draws')} error={fieldError('training.h3_null_anchor_shared_draws')} />
							<FormField fieldPath="training.h3_measured_variance_weighting" value={t.h3_measured_variance_weighting || ''} oninput={(e) => update('h3_measured_variance_weighting', e.target.value || null)} placeholder="Disabled" />
							<FormField type="number" fieldPath="training.h3_measured_variance_weight_max" value={t.h3_measured_variance_weight_max ?? 4} oninput={(e) => update('h3_measured_variance_weight_max', Number(e.target.value))} min={0} step="0.1" />
						</div>
					</FormGroup>
					{/if}
					<FormGroup title="Validation probes" collapsed={true}>
						<div class="grid grid-cols-2 xl:grid-cols-4 gap-2 pt-2">
							<PathInput label="Validation dataset config" fieldPath="training.validation_dataset_config" value={t.validation_dataset_config ?? ''} oninput={(e) => update('validation_dataset_config', e.target.value)} error={fieldError('training.validation_dataset_config')} showFiles placeholder="Shared validation dataset" />
							<FormToggle label="Validate at start" fieldPath="training.validate_at_start" checked={t.validate_at_start ?? false} onchange={(e) => update('validate_at_start', e.target.checked)} error={fieldError('training.validate_at_start')} />
							<FormField type="number" fieldPath="training.validation_seed" value={t.validation_seed ?? ''} oninput={(e) => update('validation_seed', e.target.value === '' ? null : Number(e.target.value))} error={fieldError('training.validation_seed')} placeholder="Auto" />
							<FormField type="number" fieldPath="training.validation_timestep_bins" value={t.validation_timestep_bins ?? 4} oninput={(e) => update('validation_timestep_bins', Number(e.target.value))} error={fieldError('training.validation_timestep_bins')} min={1} />
							<FormField type="number" fieldPath="training.validation_min_timestep" value={t.validation_min_timestep ?? 0} oninput={(e) => update('validation_min_timestep', Number(e.target.value))} error={fieldError('training.validation_min_timestep')} min={0} max={999} />
							<FormField type="number" fieldPath="training.validation_max_timestep" value={t.validation_max_timestep ?? 1000} oninput={(e) => update('validation_max_timestep', Number(e.target.value))} error={fieldError('training.validation_max_timestep')} min={1} max={1000} />
							<FormField type="number" fieldPath="training.max_validation_items" value={t.max_validation_items ?? ''} oninput={(e) => update('max_validation_items', e.target.value === '' ? null : Number(e.target.value))} error={fieldError('training.max_validation_items')} min={1} placeholder="All" />
							<PathInput fieldPath="training.h3_validation_bare_dataset_config" value={t.h3_validation_bare_dataset_config || ''} oninput={(e) => update('h3_validation_bare_dataset_config', e.target.value || null)} showFiles />
							<FormField fieldPath="training.h3_validation_multipliers" value={t.h3_validation_multipliers || ''} oninput={(e) => update('h3_validation_multipliers', e.target.value)} placeholder="1,2,4" />
							<FormField type="number" fieldPath="training.h3_validation_rollout_probe" value={t.h3_validation_rollout_probe ?? 0} oninput={(e) => update('h3_validation_rollout_probe', Number(e.target.value))} min={0} />
							<FormField type="number" fieldPath="training.h3_validation_rollout_stop" value={t.h3_validation_rollout_stop ?? 0.5} oninput={(e) => update('h3_validation_rollout_stop', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormToggle fieldPath="training.h3_validation_field_probe" checked={t.h3_validation_field_probe ?? false} onchange={(e) => update('h3_validation_field_probe', e.target.checked)} />
							<FormToggle fieldPath="training.h3_validate_ema" checked={t.h3_validate_ema ?? false} onchange={(e) => update('h3_validate_ema', e.target.checked)} />
						</div>
					</FormGroup>
					<FormGroup title="Sparse attention and checkpointing" collapsed={true}>
						<div class="grid grid-cols-2 xl:grid-cols-4 gap-2 pt-2">
							<FormSelect fieldPath="training.h3_compile_attention" value={t.h3_compile_attention || 'inline'} options={['inline', 'auto', 'opaque']} onchange={(e) => update('h3_compile_attention', e.target.value)} />
							<FormSelect fieldPath="training.h3_checkpoint_keep" value={t.h3_checkpoint_keep || 'none'} options={['none', 'attention', 'qkv', 'adaln', 'mlp']} onchange={(e) => update('h3_checkpoint_keep', e.target.value)} />
							{#if research}
							<FormField type="number" fieldPath="training.h3_swiglu_chunk_rows" value={t.h3_swiglu_chunk_rows ?? 0} oninput={(e) => update('h3_swiglu_chunk_rows', Number(e.target.value))} min={0} />
							<FormField type="number" fieldPath="training.h3_block_sparse_kv_fraction" value={t.h3_block_sparse_kv_fraction ?? 0} oninput={(e) => update('h3_block_sparse_kv_fraction', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormField type="number" fieldPath="training.h3_block_sparse_threshold" value={t.h3_block_sparse_threshold ?? 0} oninput={(e) => update('h3_block_sparse_threshold', Number(e.target.value))} min={0} max={1} step="0.05" />
							<FormField type="number" fieldPath="training.h3_block_sparse_start_block" value={t.h3_block_sparse_start_block ?? 0} oninput={(e) => update('h3_block_sparse_start_block', Number(e.target.value))} min={0} />
							<FormField fieldPath="training.h3_block_sparse_block_shape" value={t.h3_block_sparse_block_shape || ''} oninput={(e) => update('h3_block_sparse_block_shape', e.target.value || null)} placeholder="1,8,16" />
							{/if}
						</div>
					</FormGroup>
				</div>
			</FormGroup>
			{/if}
			{#if t.model_type === 'minimax_h3'}
			<FormGroup title="MiniMax H3 · Training options" collapsed={true}>
				<div class="space-y-3 pt-2">
					<p class="text-xs" style="color: var(--text-muted);">Match reference routing and image sizing to the text and latent caches used for this run.</p>
					{#if sliderTrainingSelected && $projectConfig?.slider?.mode === 'text'}
						<p class="text-xs" style="color: var(--text-muted);">Text-slider training does not use teacher matching, SOAR, audio preservation, batched microbatch, custom reference routing, or the image timestep override.</p>
					{/if}
					<div class="grid grid-cols-2 xl:grid-cols-4 gap-2">
						<FormToggle label="Resume as new shard" fieldPath="training.resume_as_new_shard" checked={t.resume_as_new_shard ?? false} onchange={(e) => update('resume_as_new_shard', e.target.checked)} tooltip="Continue optimizer state on a new dataset shard; requires a resume state." />
						<FormToggle label="Batched microbatch" fieldPath="training.h3_batched_microbatch" checked={t.h3_batched_microbatch ?? false} onchange={(e) => update('h3_batched_microbatch', e.target.checked)} tooltip="Batch eligible compatible items; unsupported objectives fall back." />
						<FormSelect label="Reference route" fieldPath="training.h3_reference_route" value={t.h3_reference_route || ''} options={[{value:'',label:'CLI default'}, 'dual', 'qwen_image_only', 'dit_latent_only', 'text_only']} onchange={(e) => update('h3_reference_route', e.target.value || null)} tooltip="Match the route used to create the text cache. Custom routes require our H3 inference implementation for matching behavior." />
						{#if (t.h3_training_type || 'lora') === 'lora'}
							<FormSelect label="Ref2VA compression" fieldPath="training.h3_ref_visual_token_compress_mode" value={t.h3_ref_visual_token_compress_mode ?? 'merge'} options={['merge', 'drop']} onchange={(e) => update('h3_ref_visual_token_compress_mode', e.target.value)} tooltip="Merge or drop visual tokens when keeping less than 100%. Stock ComfyUI cannot reproduce this compression." />
							<FormField type="number" label="Visual keep ratio" fieldPath="training.h3_ref_visual_token_keep_ratio" value={t.h3_ref_visual_token_keep_ratio ?? 1} oninput={(e) => update('h3_ref_visual_token_keep_ratio', e.target.value === '' ? 1 : Number(e.target.value))} min={0} max={1} step="any" placeholder="1" tooltip="Enter a fraction greater than 0 and up to 1. Qwen and VAE inherit the visual ratio when blank." />
							<FormField type="number" label="Qwen keep ratio" fieldPath="training.h3_ref_qwen_visual_keep_ratio" value={t.h3_ref_qwen_visual_keep_ratio ?? ''} oninput={(e) => update('h3_ref_qwen_visual_keep_ratio', e.target.value === '' ? null : Number(e.target.value))} min={0} max={1} step="any" placeholder="Inherit" tooltip="Enter a fraction greater than 0 and up to 1. Qwen and VAE inherit the visual ratio when blank." />
							<FormField type="number" label="VAE keep ratio" fieldPath="training.h3_ref_vae_visual_keep_ratio" value={t.h3_ref_vae_visual_keep_ratio ?? ''} oninput={(e) => update('h3_ref_vae_visual_keep_ratio', e.target.value === '' ? null : Number(e.target.value))} min={0} max={1} step="any" placeholder="Inherit" tooltip="Enter a fraction greater than 0 and up to 1. Qwen and VAE inherit the visual ratio when blank." />
						{/if}
						<FormSelect label="Target noise coupling" fieldPath="training.h3_target_noise_coupling" value={t.h3_target_noise_coupling || ''} options={[{value:'',label:'CLI default'}, 'independent', 'shared']} onchange={(e) => update('h3_target_noise_coupling', e.target.value || null)} tooltip="Shared noise requires one-frame target slots declared in the dataset. This custom mode requires our H3 inference for matching behavior." />
						<FormSelect label="Image timestep sampling" fieldPath="training.h3_image_timestep_sampling" value={t.h3_image_timestep_sampling || ''} options={[{value:'',label:'CLI default'}, 'auto', 'inherit', 'sigma', 'uniform', 'sigmoid', 'shift', 'logsnr', 'krea2_shift']} onchange={(e) => update('h3_image_timestep_sampling', e.target.value || null)} tooltip="An explicit auto selection is passed to the trainer; the blank default leaves the option absent." />
						<FormSelect label="Reference image sizing" fieldPath="training.reference_image_size_mode" value={t.reference_image_size_mode || 'short_edge'} options={['short_edge', 'target_area']} onchange={(e) => update('reference_image_size_mode', e.target.value)} tooltip="Match the reference-image size mode used when caching." />
						<FormField label="Reference image max pixels" type="number" fieldPath="training.reference_image_max_pixels" value={t.reference_image_max_pixels ?? 0} oninput={(e) => update('reference_image_max_pixels', Number(e.target.value))} min={0} tooltip="Target-area cap; 0 uses the target canvas area." />
						<FormField label="Sigma sqrt max weight" type="number" fieldPath="training.h3_sigma_sqrt_max_weight" value={t.h3_sigma_sqrt_max_weight ?? 10} oninput={(e) => update('h3_sigma_sqrt_max_weight', Number(e.target.value))} min={0} step="0.1" />
					</div>
					{#if research}
					<div class="grid grid-cols-2 xl:grid-cols-4 gap-2">
						<FormToggle label="Teacher matching" fieldPath="training.h3_teacher_matching" checked={t.h3_teacher_matching ?? false} onchange={(e) => update('h3_teacher_matching', e.target.checked)} tooltip="Distill a privileged frozen teacher into an unconditioned FL2VA student." />
						<FormSelect label="Teacher conditions" fieldPath="training.h3_teacher_conditions" value={t.h3_teacher_conditions || 'first,last'} options={['first,last', 'ref', 'subject_ref']} onchange={(e) => update('h3_teacher_conditions', e.target.value)} />
						<FormField label="Teacher sigma min" type="number" fieldPath="training.h3_teacher_condition_sigma_min" value={t.h3_teacher_condition_sigma_min ?? 0} oninput={(e) => update('h3_teacher_condition_sigma_min', Number(e.target.value))} min={0} max={1} step="0.05" />
						<FormField label="Teacher sigma max" type="number" fieldPath="training.h3_teacher_condition_sigma_max" value={t.h3_teacher_condition_sigma_max ?? 0.75} oninput={(e) => update('h3_teacher_condition_sigma_max', Number(e.target.value))} min={0} max={1} step="0.05" />
						<FormField label="Teacher magnitude weight" type="number" fieldPath="training.h3_teacher_loss_mag_weight" value={t.h3_teacher_loss_mag_weight ?? 1} oninput={(e) => update('h3_teacher_loss_mag_weight', Number(e.target.value))} min={0} step="0.1" />
						<FormField label="Teacher DC weight" type="number" fieldPath="training.h3_teacher_loss_dc_weight" value={t.h3_teacher_loss_dc_weight ?? 1} oninput={(e) => update('h3_teacher_loss_dc_weight', Number(e.target.value))} min={0} step="0.1" />
						<FormField label="Teacher preservation weight" type="number" fieldPath="training.h3_teacher_preservation_weight" value={t.h3_teacher_preservation_weight ?? 1} oninput={(e) => update('h3_teacher_preservation_weight', Number(e.target.value))} min={0} step="0.1" />
						<FormField label="Two-teacher snapshot step" type="number" fieldPath="training.h3_two_teacher_snapshot_step" value={t.h3_two_teacher_snapshot_step ?? 0} oninput={(e) => update('h3_two_teacher_snapshot_step', Number(e.target.value))} min={0} tooltip="A positive step captures the teacher from this run instead of loading teacher weights." />
					</div>
					<div class="grid grid-cols-2 xl:grid-cols-4 gap-2">
						<FormField label="Audio preservation weight" type="number" fieldPath="training.h3_audio_preservation_loss_weight" value={t.h3_audio_preservation_loss_weight ?? 0} oninput={(e) => update('h3_audio_preservation_loss_weight', Number(e.target.value))} min={0} step="0.1" />
						<FormField label="Audio preservation probability" type="number" fieldPath="training.h3_audio_preservation_probability" value={t.h3_audio_preservation_probability ?? 1} oninput={(e) => update('h3_audio_preservation_probability', Number(e.target.value))} min={0} max={1} step="0.05" />
						<FormField label="Audio preservation frames" type="number" fieldPath="training.h3_audio_preservation_frames" value={t.h3_audio_preservation_frames ?? 56} oninput={(e) => update('h3_audio_preservation_frames', Number(e.target.value))} min={5} tooltip="Must be 5 plus a multiple of 17." />
						<FormSelect label="DOP caption mode" fieldPath="training.h3_dop_caption_mode" value={t.h3_dop_caption_mode || 'class'} options={['class', 'bare']} onchange={(e) => update('h3_dop_caption_mode', e.target.value)} />
						<FormField label="SOAR weight" type="number" fieldPath="training.h3_soar_weight" value={t.h3_soar_weight ?? 0} oninput={(e) => update('h3_soar_weight', Number(e.target.value))} min={0} step="0.1" />
						<FormField label="SOAR auxiliary points" type="number" fieldPath="training.h3_soar_aux_points" value={t.h3_soar_aux_points ?? 1} oninput={(e) => update('h3_soar_aux_points', Number(e.target.value))} min={1} />
						<FormField label="SOAR rollout steps" type="number" fieldPath="training.h3_soar_rollout_steps" value={t.h3_soar_rollout_steps ?? 20} oninput={(e) => update('h3_soar_rollout_steps', Number(e.target.value))} min={1} />
					</div>
					{/if}
					<div class="grid grid-cols-2 xl:grid-cols-4 gap-2">
						<FormToggle label="Frozen NVFP4 base" fieldPath="training.h3_frozen_nvfp4" checked={t.h3_frozen_nvfp4 ?? false} onchange={(e) => update('h3_frozen_nvfp4', e.target.checked)} tooltip="Supports resident mode (0 swapped blocks; pair with AdaLN rank 16) or H2D-only whole-block swap. Incompatible with FP8 or ConvRot base." />
						<FormField label="Calibrated NVFP4 weights" fieldPath="training.h3_frozen_nvfp4_file" value={t.h3_frozen_nvfp4_file || ''} oninput={(e) => update('h3_frozen_nvfp4_file', e.target.value.trim() || null)} placeholder="Optional .safetensors path" tooltip="Use weights calibrated from the same dense checkpoint. Leave empty for load-time packing." invalid={fieldInvalid('training.h3_frozen_nvfp4_file')} error={fieldError('training.h3_frozen_nvfp4_file')} />
						<FormSelect label="NVFP4 compute kernel" fieldPath="training.h3_frozen_nvfp4_compute" value={t.h3_frozen_nvfp4_compute ?? 'bf16'} options={['bf16', 'mxfp8', 'w4a4_mxfp8', 'w4a4']} onchange={(e) => update('h3_frozen_nvfp4_compute', e.target.value)} error={fieldError('training.h3_frozen_nvfp4_compute')} tooltip="Frozen NVFP4 projection kernel (0 extra VRAM): bf16 (decode), mxfp8 (fused NVFP4->MXFP8, Blackwell SM100+/SM120+), w4a4_mxfp8 (W4A4 fwd + MXFP8 dX), or w4a4 (fastest). Low-bit compute is lossy. Try with sm120_fp8_hadamard, FP8 linear cache, Triton up-add and varlen padding." />
						<FormToggle label="FP8 scaled GEMM" fieldPath="training.h3_fp8_scaled_mm" checked={t.h3_fp8_scaled_mm ?? false} onchange={(e) => update('h3_fp8_scaled_mm', e.target.checked)} tooltip="Requires FP8 base and tensor-scale quantization." />
						{#if research}
						<FormToggle label="Fused ConvRot BF16 dequant" fieldPath="training.h3_convrot_int8_fused_bf16_dequant" checked={t.h3_convrot_int8_fused_bf16_dequant ?? false} onchange={(e) => update('h3_convrot_int8_fused_bf16_dequant', e.target.checked)} tooltip="Requires online ConvRot INT8 with INT8 forward and BF16 backward." />
						<FormSelect label="Activation-offload growth MiB" fieldPath="training.h3_activation_offload_growth_mib" value={String(t.h3_activation_offload_growth_mib ?? 0)} options={['0', '4', '8']} onchange={(e) => update('h3_activation_offload_growth_mib', Number(e.target.value))} tooltip="Requires reusable activation offload." />
						<FormField label="Attention cache blocks" type="number" fieldPath="training.h3_attention_cache_blocks" value={t.h3_attention_cache_blocks ?? 0} oninput={(e) => update('h3_attention_cache_blocks', Number(e.target.value))} error={fieldError('training.h3_attention_cache_blocks')} min={0} max={50} tooltip="SDPA only (supports dense SDPA and CUDA clip packing). Disable --flash4 before enabling this cache." />
						<FormField label="Linear cache blocks" type="number" fieldPath="training.h3_linear_cache_blocks" value={t.h3_linear_cache_blocks ?? 0} oninput={(e) => update('h3_linear_cache_blocks', Number(e.target.value))} error={fieldError('training.h3_linear_cache_blocks')} min={0} max={50} tooltip="Skip replay GEMMs using pinned RAM (0 off). Requires gradient checkpointing with keep=none. No CPU offload, fullgraph, chunking, Quartet-II or fused BF16 LoRA." />
						<FormSelect label="Linear cache dtype" fieldPath="training.h3_linear_cache_dtype" value={t.h3_linear_cache_dtype ?? 'bf16'} options={['bf16', 'fp8']} onchange={(e) => update('h3_linear_cache_dtype', e.target.value)} disabled={!t.h3_linear_cache_blocks && t.h3_linear_cache_dtype !== 'fp8'} error={fieldError('training.h3_linear_cache_dtype')} tooltip="Enable linear cache blocks first. BF16 is lossless by default. FP8 trades precision for lower host RAM and PCIe traffic." />
						<FormSelect label="Linear cache mode" fieldPath="training.h3_linear_cache_mode" value={t.h3_linear_cache_mode ?? 'ffn_out'} options={['out_fc2', 'fc1', 'ffn_out', 'all']} onchange={(e) => update('h3_linear_cache_mode', e.target.value)} error={fieldError('training.h3_linear_cache_mode')} tooltip="Which main-block linear outputs to cache: out_fc2, fc1, ffn_out (default), or all (qkv+out+fc1+fc2)." />
						<FormField label="Linear cache RAM limit (GiB)" type="number" fieldPath="training.h3_linear_cache_max_ram_gib" value={t.h3_linear_cache_max_ram_gib ?? 0} oninput={(e) => update('h3_linear_cache_max_ram_gib', Number(e.target.value))} error={fieldError('training.h3_linear_cache_max_ram_gib')} min={0} step="0.5" tooltip="Optional host RAM cap in GiB (0 = unlimited). Positive value requires cached blocks > 0." />
						<PathInput label="Miowtion predictor" fieldPath="training.h3_miowtion_predictor" value={t.h3_miowtion_predictor || ''} oninput={(e) => update('h3_miowtion_predictor', e.target.value || null)} showFiles tooltip="Predictor bundle for sparse KV attention; requires positive sparse KV fraction." />
						<FormSelect label="Miowtion backend" fieldPath="training.h3_miowtion_backend" value={t.h3_miowtion_backend || 'flex'} options={['flex', 'auto', 'fa4']} onchange={(e) => update('h3_miowtion_backend', e.target.value)} tooltip="Auto uses optional FA4 when available and falls back to FlexAttention. FA4 requires a supported runtime." />
						{/if}
					</div>
				</div>
			</FormGroup>
			{/if}
			{#if research}
			<FormGroup title="CLI Passthrough">
				<div class="space-y-2 pt-2">
					<div class="grid grid-cols-2 gap-2">
						<PathInput fieldPath="training.save_request_file" value={t.save_request_file || ''} oninput={(e) => update('save_request_file', e.target.value || null)} showFiles tooltip="When this file exists, save at the next completed optimizer step and remove the request file." />
						<PathInput fieldPath="training.save_and_stop_request_file" value={t.save_and_stop_request_file || ''} oninput={(e) => update('save_and_stop_request_file', e.target.value || null)} showFiles tooltip="When this file exists, finish the current step, save normally, stop, and remove the request file." />
					</div>
					<FormField fieldPath="training.accelerate_extra_args" value={t.accelerate_extra_args || ''} oninput={(e) => update('accelerate_extra_args', e.target.value)} placeholder="--num_processes 2 --main_process_port 29501" tooltip="Extra arguments appended to `accelerate launch` before the training script path." />
					<FormField fieldPath="training.extra_args" value={t.extra_args || ''} oninput={(e) => update('extra_args', e.target.value)} placeholder="--flag value --other_flag" tooltip="Extra arguments appended to the MiniMax H3 training command." />
				</div>
			</FormGroup>
			{/if}
		{/if}

		{#if $advancedMode}
				{#if t.ltx2_remote_stage}
					<FormGroup title="Remote Master">
						<div class="space-y-3 pt-2">
							<p class="text-[11px]" style="color: var(--text-muted);">
								Launch SSH sessions for the remote stage servers described by the training spec. The launcher stays attached so stop cleanly tears down the remote processes.
							</p>
							{#if hasRemoteStageLauncherValidationIssues}
								<div class="space-y-1.5">
									{#if remoteStageLauncherValidation.errors?.length}
										{#each remoteStageLauncherValidation.errors as issue}
											<div class="app-alert app-alert-danger"><span class="app-alert-icon"></span><span class="app-alert-body">{issue.message}</span></div>
										{/each}
									{/if}
									{#if remoteStageLauncherValidation.warnings?.length}
										{#each remoteStageLauncherValidation.warnings as issue}
											<div class="app-alert app-alert-warning"><span class="app-alert-icon"></span><span class="app-alert-body">{issue.message}</span></div>
										{/each}
									{/if}
								</div>
							{/if}
							<div class="grid grid-cols-3 gap-2">
								<FormField fieldPath="remote_stage_launcher.ssh_user" value={rl.ssh_user || ''} oninput={(e) => updateRemoteStageLauncher('ssh_user', e.target.value)} placeholder="Optional" tooltip="SSH username used to launch remote stage servers" />
								<FormField type="number" fieldPath="remote_stage_launcher.ssh_port" value={rl.ssh_port ?? 22} oninput={(e) => updateRemoteStageLauncher('ssh_port', Number(e.target.value))} min={1} max={65535} tooltip="SSH port used for remote orchestration" />
								<FormField fieldPath="remote_stage_launcher.remote_python" value={rl.remote_python || 'python'} oninput={(e) => updateRemoteStageLauncher('remote_python', e.target.value)} tooltip="Python executable on each remote machine" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField fieldPath="remote_stage_launcher.remote_root" value={rl.remote_root || ''} oninput={(e) => updateRemoteStageLauncher('remote_root', e.target.value)} placeholder="/path/to/musubi-tuner" tooltip="Repository root path on each remote machine" />
								<FormField type="number" fieldPath="remote_stage_launcher.ready_timeout" value={rl.ready_timeout ?? 120} oninput={(e) => updateRemoteStageLauncher('ready_timeout', Number(e.target.value))} min={1} step="1" tooltip="Seconds to wait for each remote stage TCP port to come up" />
							</div>
							<div class="grid grid-cols-2 gap-2">
								<FormField fieldPath="remote_stage_launcher.ssh_extra_args" value={rl.ssh_extra_args || ''} oninput={(e) => updateRemoteStageLauncher('ssh_extra_args', e.target.value)} placeholder="-i key -o StrictHostKeyChecking=no" tooltip="Extra SSH flags appended before the remote host target" />
								<FormField type="number" fieldPath="remote_stage_launcher.ready_poll_interval" value={rl.ready_poll_interval ?? 2} oninput={(e) => updateRemoteStageLauncher('ready_poll_interval', Number(e.target.value))} min={0.1} step="0.1" tooltip="Polling interval for remote stage readiness checks" />
							</div>
							<div class="flex items-center gap-4 pt-1">
								<ProcessControls processType="remote_stage_launcher" status={remoteStageLauncherStatus} onStart={startRemoteStageLauncher} onStop={(options) => stopProcess('remote_stage_launcher', options)} />
							</div>
							<CommandPanel processType="remote_stage_launcher" defaultFilename="remote_stage_launcher.bat" />
						</div>
					</FormGroup>
				{/if}

				{#if t.ltx2_remote_stage}
				<FormGroup title="Remote Slave">
				<div class="space-y-3 pt-2">
					<p class="text-[11px]" style="color: var(--text-muted);">
						Launch this machine as a stage server. The coordinator connects to this process over TCP and owns the training loop.
					</p>
					{#if hasRemoteStageServerValidationIssues}
						<div class="space-y-1.5">
							{#if remoteStageServerValidation.errors?.length}
								{#each remoteStageServerValidation.errors as issue}
									<div class="app-alert app-alert-danger"><span class="app-alert-icon"></span><span class="app-alert-body">{issue.message}</span></div>
								{/each}
							{/if}
							{#if remoteStageServerValidation.warnings?.length}
								{#each remoteStageServerValidation.warnings as issue}
									<div class="app-alert app-alert-warning"><span class="app-alert-icon"></span><span class="app-alert-body">{issue.message}</span></div>
								{/each}
							{/if}
						</div>
					{/if}
					<div class="grid grid-cols-2 gap-2">
						<PathInput
							fieldPath="remote_stage_server.ltx2_checkpoint"
							value={rs.ltx2_checkpoint || ''}
							oninput={(e) => updateRemoteStageServer('ltx2_checkpoint', e.target.value)}
							showFiles
							tooltip="Local checkpoint path used by this remote server"
							invalid={remoteFieldInvalid('remote_stage_server.ltx2_checkpoint')}
							error={remoteFieldError('remote_stage_server.ltx2_checkpoint')}
						/>
						<FormField fieldPath="remote_stage_server.bind" value={rs.bind || '0.0.0.0'} oninput={(e) => updateRemoteStageServer('bind', e.target.value)} tooltip="Bind host for the stage server listener" />
					</div>
					<div class="grid grid-cols-3 gap-2">
						<FormField type="number" fieldPath="remote_stage_server.port" value={rs.port ?? 7788} oninput={(e) => updateRemoteStageServer('port', Number(e.target.value))} min={1} max={65535} tooltip="TCP port for the stage server" />
						<FormField fieldPath="remote_stage_server.device" value={rs.device || 'cuda:0'} oninput={(e) => updateRemoteStageServer('device', e.target.value)} tooltip="CUDA device used by this remote server" />
						<FormField fieldPath="remote_stage_server.load_device" value={rs.load_device || ''} oninput={(e) => updateRemoteStageServer('load_device', e.target.value || null)} placeholder="Auto" tooltip="Optional device used while loading the checkpoint" />
					</div>
					<div class="grid grid-cols-3 gap-2">
						<FormField type="number" fieldPath="remote_stage_server.split" value={rs.split ?? 0} oninput={(e) => updateRemoteStageServer('split', Number(e.target.value))} min={0} placeholder="0" tooltip="First transformer block owned by this server" />
						<FormField type="number" fieldPath="remote_stage_server.end" value={rs.end ?? -1} oninput={(e) => updateRemoteStageServer('end', Number(e.target.value))} placeholder="-1" tooltip="Exclusive final transformer block. Leave at -1 to use the tail range." />
						<FormSelect fieldPath="remote_stage_server.dtype" value={rs.dtype || 'bfloat16'} options={['bfloat16', 'float16', 'float32', 'bf16', 'fp16', 'fp32']} onchange={(e) => updateRemoteStageServer('dtype', e.target.value)} tooltip="Checkpoint dtype for the remote stage" />
					</div>
					<div class="grid grid-cols-3 gap-x-4 gap-y-1">
						<FormToggle fieldPath="remote_stage_server.block_only_load" checked={rs.block_only_load ?? true} onchange={(e) => updateRemoteStageServer('block_only_load', e.target.checked)} tooltip="Load only the owned block range and leave shared modules on meta" />
						<FormToggle fieldPath="remote_stage_server.prune_non_stage_blocks" checked={rs.prune_non_stage_blocks ?? false} onchange={(e) => updateRemoteStageServer('prune_non_stage_blocks', e.target.checked)} tooltip="Replace non-owned blocks with placeholders after load" />
						<FormToggle fieldPath="remote_stage_server.stage_only_device_placement" checked={rs.stage_only_device_placement ?? true} onchange={(e) => updateRemoteStageServer('stage_only_device_placement', e.target.checked)} tooltip="Keep non-owned modules on the load device and move only the owned stage to GPU" />
						<FormToggle fieldPath="remote_stage_server.full_model_device_placement" checked={rs.full_model_device_placement ?? false} onchange={(e) => updateRemoteStageServer('full_model_device_placement', e.target.checked)} tooltip="Move the full loaded model to the target device" />
						<FormToggle fieldPath="remote_stage_server.trainable" checked={rs.trainable ?? false} onchange={(e) => updateRemoteStageServer('trainable', e.target.checked)} tooltip="Let the remote server own and update trainable parameters" />
					</div>
					{#if rs.trainable}
						<div class="grid grid-cols-3 gap-2">
							<FormSelect fieldPath="remote_stage_server.trainable_scope" value={rs.trainable_scope || 'auto'} options={['auto', 'lora', 'blocks']} onchange={(e) => updateRemoteStageServer('trainable_scope', e.target.value)} tooltip="Which remote parameters the server should optimize" />
							<FormField type="number" fieldPath="remote_stage_server.learning_rate" value={rs.learning_rate ?? ''} oninput={(e) => updateRemoteStageServer('learning_rate', e.target.value ? Number(e.target.value) : null)} placeholder="Server value" step="0.000001" tooltip="Remote optimizer learning rate" />
							<FormField type="number" fieldPath="remote_stage_server.weight_decay" value={rs.weight_decay ?? 0.01} oninput={(e) => updateRemoteStageServer('weight_decay', Number(e.target.value))} min={0} step="0.001" tooltip="Remote optimizer weight decay" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField type="number" fieldPath="remote_stage_server.max_grad_norm" value={rs.max_grad_norm ?? 0} oninput={(e) => updateRemoteStageServer('max_grad_norm', Number(e.target.value))} min={0} step="0.1" tooltip="Remote gradient clipping norm" />
							<FormField fieldPath="remote_stage_server.network_module" value={rs.network_module || ''} oninput={(e) => updateRemoteStageServer('network_module', e.target.value)} placeholder="Optional" tooltip="LoRA network module name for remote-owned adapters" />
						</div>
						<div class="grid grid-cols-3 gap-2">
							<FormField type="number" fieldPath="remote_stage_server.network_dim" value={rs.network_dim ?? ''} oninput={(e) => updateRemoteStageServer('network_dim', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" min={1} tooltip="Remote LoRA rank" />
							<FormField type="number" fieldPath="remote_stage_server.network_alpha" value={rs.network_alpha ?? ''} oninput={(e) => updateRemoteStageServer('network_alpha', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" step="0.1" tooltip="Remote LoRA alpha" />
							<FormField type="number" fieldPath="remote_stage_server.network_lr" value={rs.network_lr ?? ''} oninput={(e) => updateRemoteStageServer('network_lr', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" step="0.000001" tooltip="Optional LoRA learning rate override" />
						</div>
						<div class="grid grid-cols-2 gap-2">
							<FormField fieldPath="remote_stage_server.network_weights" value={rs.network_weights || ''} oninput={(e) => updateRemoteStageServer('network_weights', e.target.value)} placeholder="Optional" tooltip="Remote LoRA weights file" />
							<FormField fieldPath="remote_stage_server.network_args" value={rs.network_args || ''} oninput={(e) => updateRemoteStageServer('network_args', e.target.value)} placeholder="key=value key=value" tooltip="Extra key=value args passed to the remote network module" />
						</div>
					{/if}
					<div class="grid grid-cols-2 gap-2">
						<FormField type="number" fieldPath="remote_stage_server.int8_block_size" value={rs.int8_block_size ?? 256} oninput={(e) => updateRemoteStageServer('int8_block_size', Number(e.target.value))} min={1} tooltip="Block size for remote low-bit codecs" />
						<FormField fieldPath="remote_stage_server.quantize_device" value={rs.quantize_device || ''} oninput={(e) => updateRemoteStageServer('quantize_device', e.target.value || null)} placeholder="Optional" tooltip="Optional device used for quantization work" />
					</div>
					<div class="grid grid-cols-2 gap-2">
						<FormField fieldPath="remote_stage_server.extra_args" value={rs.extra_args || ''} oninput={(e) => updateRemoteStageServer('extra_args', e.target.value)} placeholder="--flag value" tooltip="Extra CLI arguments appended to the remote stage server command" />
						<FormField fieldPath="remote_stage_server.log_level" value={rs.log_level || 'INFO'} oninput={(e) => updateRemoteStageServer('log_level', e.target.value)} placeholder="INFO" tooltip="Remote server log level" />
					</div>
					<div class="flex items-center gap-4 pt-1">
						<ProcessControls processType="remote_stage_server" status={remoteStageServerStatus} onStart={startRemoteStageServer} onStop={(options) => stopProcess('remote_stage_server', options)} />
					</div>
					<CommandPanel processType="remote_stage_server" defaultFilename="remote_stage_server.bat" />
				</div>
			</FormGroup>
				{/if}
		{/if}
		{/if}
		<div id="validation"></div>
		<!-- Controls -->
		{#if hasValidationIssues}
			<div class="space-y-1.5">
				<div class="flex items-center justify-between gap-3">
					<div class="text-[12px] font-medium" style="color: var(--text-secondary);">
						{trainingValidation.summary}
					</div>
					{#if hasDatasetValidationErrors}
						<a href="/dataset" class="text-[12px] font-medium" style="color: var(--accent);">Open Dataset</a>
					{/if}
				</div>
				{#if trainingValidation.errors?.length}
					{#each trainingValidation.errors as issue}
						<div class="app-alert app-alert-danger"><span class="app-alert-icon"></span><span class="app-alert-body">{issue.message}</span></div>
					{/each}
				{/if}
				{#if trainingValidation.warnings?.length}
					{#each trainingValidation.warnings as issue}
						<div class="app-alert app-alert-warning"><span class="app-alert-icon"></span><span class="app-alert-body">{issue.message}</span></div>
					{/each}
				{/if}
			</div>
		{/if}
		<div class="py-4 flex items-center gap-4">
			<ProcessControls processType={activeTrainingProcessType} status={trainingStatus} onStart={startTraining} onStop={(options) => stopProcess(activeTrainingProcessType, options)} />
			<div class="flex-1"></div>
			{#if trainingStatus.state === 'running' || trainingStatus.state === 'stopping' || trainingStatus.state === 'finished'}
				<a href="/training/dashboard" class="px-4 py-2 text-[13px] font-medium" style="background: var(--bg-elevated); border: 1px solid var(--border); color: var(--text-secondary); border-radius: var(--radius-sm);">Dashboard</a>
			{/if}
		</div>

		{#if $advancedMode}
			<details>
				<summary class="cursor-pointer">Preview command</summary>
				<CommandPanel processType={activeTrainingProcessType} defaultFilename={sliderTrainingSelected ? 'slider_train.bat' : 'train.bat'} />
			</details>
		{/if}
	</div>
{/if}
