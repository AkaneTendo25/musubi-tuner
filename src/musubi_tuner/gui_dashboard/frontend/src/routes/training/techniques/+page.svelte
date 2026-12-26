<script>
	import FormField from '$lib/components/FormField.svelte';
	import FormSelect from '$lib/components/FormSelect.svelte';
	import FormToggle from '$lib/components/FormToggle.svelte';
	import FormGroup from '$lib/components/FormGroup.svelte';
	import PathInput from '$lib/components/PathInput.svelte';
	import ProcessControls from '$lib/components/ProcessControls.svelte';
	import CommandPanel from '$lib/components/CommandPanel.svelte';
	import { projectConfig, projectLoaded, saveProjectDebounced } from '$lib/stores/project.js';
	import { processStatuses, processLogs, processValidation, startProcess, stopProcess, validateProcess, preloadLogsIfActive, startLogPolling } from '$lib/stores/processes.js';
	import { advancedMode } from '$lib/stores/uiMode.js';
	import { onMount } from 'svelte';

	onMount(() => {
		preloadLogsIfActive(['cache_dino']);
		const logInterval = startLogPolling(['cache_dino'], 1000);
		return () => clearInterval(logInterval);
	});

	function updateTraining(key, value) {
		projectConfig.update((c) => {
			if (!c) return c;
			return { ...c, training: { ...(c.training || {}), [key]: value } };
		});
		saveProjectDebounced();
	}

	function resetTraining(values) {
		projectConfig.update((c) => c ? { ...c, training: { ...(c.training || {}), ...values } } : c);
		saveProjectDebounced();
	}

	function updateCaching(key, value) {
		projectConfig.update((c) => {
			if (!c) return c;
			return { ...c, caching: { ...(c.caching || {}), [key]: value } };
		});
		saveProjectDebounced();
	}

	let dinoStatus = $derived($processStatuses.cache_dino || { state: 'idle', exit_code: null });
	let dinoLogs = $derived($processLogs.cache_dino || []);
	let trainingValidation = $derived($processValidation.training || { errors: [], warnings: [], field_errors: {} });
	let validationTimer = null;

	$effect(() => {
		if (!$projectLoaded || !$projectConfig) return;
		clearTimeout(validationTimer);
		const snapshot = $projectConfig;
		validationTimer = setTimeout(() => validateProcess('training', snapshot).catch(() => {}), 250);
		return () => clearTimeout(validationTimer);
	});
</script>

{#if !$projectLoaded}
	<div class="text-center py-16" style="color: var(--text-muted);">
		<p>No project loaded. Go to <a href="/" style="color: var(--accent);">Project</a> to create or load one.</p>
	</div>
{:else if !$advancedMode}
	<div class="space-y-4">
		<div class="p-5" style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md);">
			<div class="text-[13px] font-semibold mb-1" style="color: var(--text-primary);">Advanced mode required</div>
			<div class="text-[12px]" style="color: var(--text-secondary);">Switch the left sidebar to `Advanced` to access CREPA, Self-Flow, HFATO, slider targets, and the rest of the specialized training controls.</div>
		</div>
	</div>
{:else}
	<div class="space-y-5">
		{#if $projectConfig?.training?.model_type === 'minimax_h3' && ($projectConfig?.training?.h3_training_type || 'lora') === 'lora'}
			<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); overflow: hidden;">
				<div class="p-5">
					<div class="text-[13px] font-semibold" style="color: var(--text-primary);">H3 Adapter Objectives</div>
					<p class="text-[12px] mt-1" style="color: var(--text-secondary);">Configure H3 reconstruction, field, rollout, and sparse-router training. Replacement objectives are mutually exclusive; validation reports incompatible combinations.</p>
					{#if trainingValidation.errors?.length}
						<div class="mt-3 p-3 text-[11px] space-y-1" style="background: color-mix(in srgb, var(--danger) 10%, transparent); border: 1px solid var(--danger); border-radius: var(--radius-sm); color: var(--danger);">
							<div class="font-semibold">Training configuration needs attention</div>
							{#each trainingValidation.errors.filter((issue) => issue.field?.startsWith('training.')).slice(0, 6) as issue}
								<div>{issue.message}</div>
							{/each}
						</div>
					{/if}

					<div class="mt-4 p-3 space-y-2" style="background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: var(--radius-sm);">
						<div class="text-[11px] font-semibold" style="color: var(--text-primary);">Field and projection objectives</div>
						<div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
							<FormField label="Field weight" type="number" fieldPath="training.h3_field_preservation_weight" value={$projectConfig?.training?.h3_field_preservation_weight ?? 0} oninput={(e) => updateTraining('h3_field_preservation_weight', Number(e.target.value))} min={0} step="0.01" tooltip="Preserve the adapted prompt-minus-empty difference against the frozen base field. Zero disables it." />
							<FormField label="Field steps" type="number" fieldPath="training.h3_field_preservation_steps" value={$projectConfig?.training?.h3_field_preservation_steps ?? 0} oninput={(e) => updateTraining('h3_field_preservation_steps', Number(e.target.value))} min={0} step="1" disabled={($projectConfig?.training?.h3_field_preservation_weight ?? 0) <= 0} tooltip="Limit field preservation to the first N steps. Zero keeps it active." />
							<FormField label="Projection scale" type="number" fieldPath="training.h3_projection_scale" value={$projectConfig?.training?.h3_projection_scale ?? ''} oninput={(e) => updateTraining('h3_projection_scale', e.target.value === '' ? null : Number(e.target.value))} min={0} step="0.1" placeholder="Off" tooltip="Replace the data objective with orthogonal output projection. Blank disables it." />
						</div>
						<button type="button" class="text-[11px] underline" style="color: var(--text-muted);" onclick={() => resetTraining({ h3_field_preservation_weight: 0, h3_field_preservation_steps: 0 })}>Reset field preservation</button>
					</div>

					<div class="mt-3 p-3 space-y-2" style="background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: var(--radius-sm);">
						<div class="text-[11px] font-semibold" style="color: var(--text-primary);">Marginal repair</div>
						<FormSelect label="Reference" fieldPath="training.h3_repair_reference" value={$projectConfig?.training?.h3_repair_reference ?? ''} onchange={(e) => updateTraining('h3_repair_reference', e.target.value || null)} options={[{value:'',label:'Off'}, {value:'empty',label:'Empty caption'}, {value:'caption',label:'Caption marginal'}]} tooltip="Choose the reconstruction reference. Caption mode samples cached captions." />
						<button type="button" class="text-[11px] underline" style="color: var(--text-muted);" onclick={() => resetTraining({ h3_repair_reference: null, h3_repair_scale: null, h3_repair_reference_weight: 0, h3_repair_null_anchor_weight: 0, h3_repair_preservation_probability: 0, h3_repair_caption_anchors: 4, h3_repair_caption_probability: 1, h3_repair_sigma_weight: null, h3_repair_target_multiplier: null })}>Reset repair controls</button>
						{#if $projectConfig?.training?.h3_repair_reference}
						<div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
								<FormField label="Scale schedule" fieldPath="training.h3_repair_scale" value={$projectConfig?.training?.h3_repair_scale ?? ''} oninput={(e) => updateTraining('h3_repair_scale', e.target.value || null)} placeholder="1.5 or 1,2" disabled={!$projectConfig?.training?.h3_repair_reference} tooltip="Reconstruction scale or two-value sigma schedule." />
								<FormField label="Reference weight" type="number" fieldPath="training.h3_repair_reference_weight" value={$projectConfig?.training?.h3_repair_reference_weight ?? 0} oninput={(e) => updateTraining('h3_repair_reference_weight', Number(e.target.value))} min={0} step="0.01" disabled={$projectConfig?.training?.h3_repair_reference !== 'caption'} tooltip="Auxiliary caption-reference weight. Empty-reference repair requires zero." />
								<FormField label="Base-empty anchor" type="number" fieldPath="training.h3_repair_null_anchor_weight" value={$projectConfig?.training?.h3_repair_null_anchor_weight ?? 0} oninput={(e) => updateTraining('h3_repair_null_anchor_weight', Number(e.target.value))} min={0} step="0.01" disabled={!$projectConfig?.training?.h3_repair_reference} tooltip="Opportunistic frozen base-empty anchor weight." />
								<FormField label="Preservation probability" type="number" fieldPath="training.h3_repair_preservation_probability" value={$projectConfig?.training?.h3_repair_preservation_probability ?? 0} oninput={(e) => updateTraining('h3_repair_preservation_probability', Number(e.target.value))} min={0} max={0.999} step="0.01" disabled={!$projectConfig?.training?.h3_repair_reference} tooltip="Probability of replacing repair with frozen-base preservation." />
								<FormField label="Caption anchors" type="number" fieldPath="training.h3_repair_caption_anchors" value={$projectConfig?.training?.h3_repair_caption_anchors ?? 4} oninput={(e) => updateTraining('h3_repair_caption_anchors', Number(e.target.value))} min={1} step="1" disabled={$projectConfig?.training?.h3_repair_reference !== 'caption'} tooltip="Other cached captions averaged for the marginal reference." />
								<FormField label="Caption probability" type="number" fieldPath="training.h3_repair_caption_probability" value={$projectConfig?.training?.h3_repair_caption_probability ?? 1} oninput={(e) => updateTraining('h3_repair_caption_probability', Number(e.target.value))} min={0.0001} max={1} step="0.01" disabled={$projectConfig?.training?.h3_repair_reference !== 'caption'} tooltip="Sparse activation probability for caption repair." />
								<FormField label="Sigma weights" fieldPath="training.h3_repair_sigma_weight" value={$projectConfig?.training?.h3_repair_sigma_weight ?? ''} oninput={(e) => updateTraining('h3_repair_sigma_weight', e.target.value || null)} placeholder="1,1 or 1,1,1" disabled={!$projectConfig?.training?.h3_repair_reference} tooltip="Positive weights interpolated at sigma 0.40/0.95, or 0.40/0.80/0.95." />
								<FormField label="Target multipliers" fieldPath="training.h3_repair_target_multiplier" value={$projectConfig?.training?.h3_repair_target_multiplier ?? ''} oninput={(e) => updateTraining('h3_repair_target_multiplier', e.target.value || null)} placeholder="1,1,1" disabled={!$projectConfig?.training?.h3_repair_reference} tooltip="Three positive target multipliers for low, middle, and high sigma." />
						</div>
						{:else}
							<p class="text-sm" style="color: var(--text-secondary)">Choose a reference to configure reconstruction and preservation.</p>
						{/if}
					</div>

					<div class="mt-3 p-3 space-y-2" style="background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: var(--radius-sm);">
						<div class="text-[11px] font-semibold" style="color: var(--text-primary);">Re-amplification</div>
						<div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
							<FormField label="Scale bins" fieldPath="training.h3_reamplify_scale" value={$projectConfig?.training?.h3_reamplify_scale ?? ''} oninput={(e) => updateTraining('h3_reamplify_scale', e.target.value || null)} placeholder="Off, auto, or 2,3" tooltip="Explicit FP32 scale bins greater than one, or auto from validation field ratios." />
						{#if $projectConfig?.training?.h3_reamplify_scale}
							<FormField label="Snapshot after" type="number" fieldPath="training.h3_reamplify_after" value={$projectConfig?.training?.h3_reamplify_after ?? 0} oninput={(e) => updateTraining('h3_reamplify_after', Number(e.target.value))} min={0} step="1" disabled={!$projectConfig?.training?.h3_reamplify_scale} tooltip="Global training step where the warmup adapter is captured. Zero uses an attached collapsed adapter." />
							<FormField label="Probability" type="number" fieldPath="training.h3_reamplify_probability" value={$projectConfig?.training?.h3_reamplify_probability ?? 1} oninput={(e) => updateTraining('h3_reamplify_probability', Number(e.target.value))} min={0.0001} max={1} step="0.01" disabled={!$projectConfig?.training?.h3_reamplify_scale} tooltip="Probability of selecting the re-amplified target after the boundary." />
						{:else}
							<p class="text-sm" style="color: var(--text-secondary)">Set scale bins to schedule re-amplification.</p>
						{/if}
						</div>
						<button type="button" class="text-[11px] underline" style="color: var(--text-muted);" onclick={() => resetTraining({ h3_reamplify_scale: null, h3_reamplify_after: 0, h3_reamplify_probability: 1 })}>Reset re-amplification</button>
					</div>

					<div class="mt-3 p-3 space-y-2" style="background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: var(--radius-sm);">
						<div class="text-[11px] font-semibold" style="color: var(--text-primary);">Inactive rollout teacher</div>
						<FormSelect label="Inactive supervision" fieldPath="training.h3_rollout_inactive_supervision" value={$projectConfig?.training?.h3_rollout_inactive_supervision || 'off'} onchange={(e) => updateTraining('h3_rollout_inactive_supervision', e.target.value)} options={[{value:'off',label:'Off'}, {value:'teacher_velocity',label:'Teacher velocity'}, {value:'teacher_gap',label:'Teacher guidance gap'}, {value:'teacher_match',label:'Teacher match'}]} disabled={!$projectConfig?.training?.h3_rollout_supervision} tooltip="Supervise logical steps where rollout itself is inactive. Requires rollout supervision." />
						<button type="button" class="text-[11px] underline" style="color: var(--text-muted);" onclick={() => resetTraining({ h3_rollout_inactive_supervision: 'off', h3_rollout_inactive_weight: 1, h3_rollout_inactive_probability: 1, h3_teacher_ema_decay: 0, h3_rollout_teacher_match_sigma_max: 0.75, h3_rollout_teacher_match_dc_weight: 1, h3_rollout_teacher_match_mag_weight: 1, h3_rollout_teacher_match_preservation_weight: 1 })}>Reset inactive teacher controls</button>
						{#if $projectConfig?.training?.h3_rollout_supervision && ($projectConfig.training.h3_rollout_inactive_supervision || 'off') !== 'off'}
						<div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
								<FormField label="Inactive weight" type="number" fieldPath="training.h3_rollout_inactive_weight" value={$projectConfig?.training?.h3_rollout_inactive_weight ?? 1} oninput={(e) => updateTraining('h3_rollout_inactive_weight', Number(e.target.value))} min={0.0001} step="0.1" disabled={($projectConfig?.training?.h3_rollout_inactive_supervision || 'off') === 'off'} tooltip="Whole inactive-objective weight." />
								<FormField label="Inactive probability" type="number" fieldPath="training.h3_rollout_inactive_probability" value={$projectConfig?.training?.h3_rollout_inactive_probability ?? 1} oninput={(e) => updateTraining('h3_rollout_inactive_probability', Number(e.target.value))} min={0.0001} max={1} step="0.01" disabled={($projectConfig?.training?.h3_rollout_inactive_supervision || 'off') === 'off'} tooltip="Independent synchronized activation probability." />
								<FormField label="Teacher EMA decay" type="number" fieldPath="training.h3_teacher_ema_decay" value={$projectConfig?.training?.h3_teacher_ema_decay ?? 0} oninput={(e) => updateTraining('h3_teacher_ema_decay', Number(e.target.value))} min={0} max={0.9999} step="0.001" disabled={($projectConfig?.training?.h3_rollout_inactive_supervision || 'off') === 'off'} tooltip="Frozen privileged-teacher EMA. Zero uses the fixed teacher." />
						</div>
						<div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 mt-2">
								<FormField label="Sigma max" type="number" fieldPath="training.h3_rollout_teacher_match_sigma_max" value={$projectConfig?.training?.h3_rollout_teacher_match_sigma_max ?? 0.75} oninput={(e) => updateTraining('h3_rollout_teacher_match_sigma_max', Number(e.target.value))} min={0} max={1} step="0.01" tooltip="Upper base-sigma bound for privileged matching." />
								<FormField label="DC weight" type="number" fieldPath="training.h3_rollout_teacher_match_dc_weight" value={$projectConfig?.training?.h3_rollout_teacher_match_dc_weight ?? 1} oninput={(e) => updateTraining('h3_rollout_teacher_match_dc_weight', Number(e.target.value))} min={0} step="0.1" tooltip="Mean-residual component weight." />
								<FormField label="Magnitude weight" type="number" fieldPath="training.h3_rollout_teacher_match_mag_weight" value={$projectConfig?.training?.h3_rollout_teacher_match_mag_weight ?? 1} oninput={(e) => updateTraining('h3_rollout_teacher_match_mag_weight', Number(e.target.value))} min={0} step="0.1" tooltip="Teacher residual-magnitude weight." />
								<FormField label="Preservation weight" type="number" fieldPath="training.h3_rollout_teacher_match_preservation_weight" value={$projectConfig?.training?.h3_rollout_teacher_match_preservation_weight ?? 1} oninput={(e) => updateTraining('h3_rollout_teacher_match_preservation_weight', Number(e.target.value))} min={0.0001} step="0.1" tooltip="High-sigma unprivileged preservation weight." />
						</div>
						{:else}
							<p class="text-sm" style="color: var(--text-secondary)">Enable rollout supervision and choose an inactive teacher to configure matching.</p>
						{/if}
					</div>

					<div class="mt-3 p-3 space-y-2" style="background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: var(--radius-sm);">
						<div class="flex items-center justify-between gap-3">
							<div><div class="text-[11px] font-semibold" style="color: var(--text-primary);">Runtime base adapters</div><div class="text-[10px]" style="color: var(--text-muted);">Attach every Base Weights entry as a removable frozen adapter instead of merging it.</div></div>
							<FormToggle label="Runtime attach" fieldPath="training.h3_base_weights_runtime_attach" checked={$projectConfig?.training?.h3_base_weights_runtime_attach ?? false} onchange={(e) => updateTraining('h3_base_weights_runtime_attach', e.target.checked)} tooltip="Keeps ordered base adapters independently scaled and removable in stock-reference contexts." />
						</div>
					</div>

					<div class="mt-3 p-3 space-y-2" style="background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: var(--radius-sm);">
						<div class="text-[11px] font-semibold" style="color: var(--text-primary);">Learned reference router</div>
						<PathInput label="Router checkpoint" fieldPath="training.h3_sparse_router" value={$projectConfig?.training?.h3_sparse_router ?? ''} oninput={(e) => updateTraining('h3_sparse_router', e.target.value || null)} showFiles tooltip="Learned Ref2VA sparse-router checkpoint. This is separate from fixed block-sparse attention." />
						<button type="button" class="text-[11px] underline" style="color: var(--text-muted);" onclick={() => resetTraining({ h3_sparse_router: null, h3_sparse_exact_blocks: 64, h3_sparse_temporal_radius: 2, h3_sparse_data_path: 'packed', h3_sparse_teacher_loss_weight: 0, h3_sparse_teacher_only: false, h3_sparse_teacher_eval_only: false, h3_sparse_teacher_budgets: '', h3_sparse_teacher_budget_offset: 0 })}>Reset router controls</button>
						{#if $projectConfig?.training?.h3_sparse_router}
						<div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
								<FormField label="Exact blocks" type="number" fieldPath="training.h3_sparse_exact_blocks" value={$projectConfig?.training?.h3_sparse_exact_blocks ?? 64} oninput={(e) => updateTraining('h3_sparse_exact_blocks', Number(e.target.value))} min={1} step="1" tooltip="Highest-scoring exact attention blocks." />
								<FormField label="Temporal radius" type="number" fieldPath="training.h3_sparse_temporal_radius" value={$projectConfig?.training?.h3_sparse_temporal_radius ?? 2} oninput={(e) => updateTraining('h3_sparse_temporal_radius', Number(e.target.value))} min={0} step="1" tooltip="Adjacent temporal blocks retained around sparse selections." />
								<FormSelect label="Data path" fieldPath="training.h3_sparse_data_path" value={$projectConfig?.training?.h3_sparse_data_path || 'packed'} onchange={(e) => updateTraining('h3_sparse_data_path', e.target.value)} options={[{value:'packed',label:'Packed'}, {value:'mapped_int64',label:'Mapped int64'}]} tooltip="Sparse index representation consumed by the router." />
								<FormField label="Teacher loss" type="number" fieldPath="training.h3_sparse_teacher_loss_weight" value={$projectConfig?.training?.h3_sparse_teacher_loss_weight ?? 0} oninput={(e) => updateTraining('h3_sparse_teacher_loss_weight', Number(e.target.value))} min={0} step="0.01" tooltip="Dense-reference compensation loss weight." />
								<FormField label="Teacher budgets" fieldPath="training.h3_sparse_teacher_budgets" value={$projectConfig?.training?.h3_sparse_teacher_budgets ?? ''} oninput={(e) => updateTraining('h3_sparse_teacher_budgets', e.target.value)} placeholder="2,4,8" disabled={!$projectConfig?.training?.h3_sparse_router || ($projectConfig?.training?.h3_sparse_teacher_loss_weight ?? 0) <= 0} tooltip="Positive exact-block budgets applied to the sparse student during teacher compensation." />
								<FormField label="Budget offset" type="number" fieldPath="training.h3_sparse_teacher_budget_offset" value={$projectConfig?.training?.h3_sparse_teacher_budget_offset ?? 0} oninput={(e) => updateTraining('h3_sparse_teacher_budget_offset', Number(e.target.value))} min={0} step="1" disabled={($projectConfig?.training?.h3_sparse_teacher_loss_weight ?? 0) <= 0} tooltip="Offset applied to teacher budgets." />
						</div>
						<div class="flex flex-wrap gap-4 mt-2">
								<FormToggle label="Teacher only" fieldPath="training.h3_sparse_teacher_only" checked={$projectConfig?.training?.h3_sparse_teacher_only ?? false} onchange={(e) => updateTraining('h3_sparse_teacher_only', e.target.checked)} disabled={($projectConfig?.training?.h3_sparse_teacher_loss_weight ?? 0) <= 0} tooltip="Replace the data objective with sparse-teacher compensation." />
								<FormToggle label="Evaluation only" fieldPath="training.h3_sparse_teacher_eval_only" checked={$projectConfig?.training?.h3_sparse_teacher_eval_only ?? false} onchange={(e) => updateTraining('h3_sparse_teacher_eval_only', e.target.checked)} disabled={!$projectConfig?.training?.h3_sparse_teacher_only} tooltip="Measure compensation without updating the adapter." />
						</div>
						{:else}
							<p class="text-sm" style="color: var(--text-secondary)">Supply a router checkpoint to tune sparse reference attention.</p>
						{/if}
					</div>
				</div>
			</div>
		{/if}
		{#if $projectConfig?.training?.model_type === 'minimax_h3' && ($projectConfig?.training?.h3_training_type || 'lora') !== 'lora'}
			<div class="p-4 text-[12px]" style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); color: var(--text-secondary);">
				H3 adapter objectives are available for ordinary LoRA training. Learned-context and slider training use their dedicated controls.
			</div>
		{/if}

		{#if $projectConfig?.training?.model_type === 'minimax_h3' && ($projectConfig?.training?.h3_training_type || 'lora') === 'lora'}
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[12px] font-semibold mb-1" style="color: var(--text-primary);">H3 Two-Teacher Distillation</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">At each supervised state the adapter is matched to a frozen concept teacher LoRA under the trigger and to the untouched base under the trigger-free caption. Needs the same trigger-free text cache as DOP (trigger set, caption mode bare).</p>
					<div class="grid grid-cols-2 gap-2">
						<FormField fieldPath="training.h3_two_teacher_weights" value={$projectConfig?.training?.h3_two_teacher_weights || ''} oninput={(e) => updateTraining('h3_two_teacher_weights', e.target.value)} placeholder="/path/to/teacher.safetensors" tooltip="LoRA of the concept teacher; frozen, live only on the teacher's forward" />
						<FormField type="number" fieldPath="training.h3_two_teacher_loss_weight" value={$projectConfig?.training?.h3_two_teacher_loss_weight ?? 0.0} oninput={(e) => updateTraining('h3_two_teacher_loss_weight', Number(e.target.value))} min={0} step="0.1" tooltip="Weight of the distillation objective; 0 disables it" />
						<FormField type="number" fieldPath="training.h3_two_teacher_bare_weight" value={$projectConfig?.training?.h3_two_teacher_bare_weight ?? 1.0} oninput={(e) => updateTraining('h3_two_teacher_bare_weight', Number(e.target.value))} min={0} step="0.1" tooltip="Relative weight of the trigger-free arm" />
						<FormField type="number" fieldPath="training.h3_two_teacher_data_weight" value={$projectConfig?.training?.h3_two_teacher_data_weight ?? 0.0} oninput={(e) => updateTraining('h3_two_teacher_data_weight', Number(e.target.value))} min={0} step="0.1" tooltip="Multiplier on the ordinary data objective; 0 trains on the teachers alone" />
						<FormField type="number" fieldPath="training.h3_two_teacher_sigma_min" value={$projectConfig?.training?.h3_two_teacher_sigma_min ?? 0} oninput={(e) => updateTraining('h3_two_teacher_sigma_min', Number(e.target.value))} min={0} max={0.99} step="0.05" tooltip="Distil only at or above this shifted video sigma" />
						<FormField type="number" fieldPath="training.h3_two_teacher_multiplier" value={$projectConfig?.training?.h3_two_teacher_multiplier ?? 1.0} oninput={(e) => updateTraining('h3_two_teacher_multiplier', Number(e.target.value))} min={0} step="0.1" tooltip="Strength of the teacher LoRA on its forward" />
					</div>
				</div>
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[12px] font-semibold mb-1" style="color: var(--text-primary);">H3 Differential Output Preservation</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">Keeps the LoRA close to the frozen base under the trigger-free version of each training caption. Cache the same trigger and class phrase first.</p>
					<div class="grid grid-cols-2 gap-2">
						<FormField fieldPath="training.h3_dop_trigger" value={$projectConfig?.training?.h3_dop_trigger || ''} oninput={(e) => updateTraining('h3_dop_trigger', e.target.value)} placeholder="sks" tooltip="Standalone trigger in each caption." />
						<FormField fieldPath="training.h3_dop_class_prompt" value={$projectConfig?.training?.h3_dop_class_prompt || ''} oninput={(e) => updateTraining('h3_dop_class_prompt', e.target.value)} placeholder="woman" tooltip="Class phrase replacing the trigger." />
						<FormField type="number" fieldPath="training.h3_dop_loss_weight" value={$projectConfig?.training?.h3_dop_loss_weight ?? 0.0} oninput={(e) => updateTraining('h3_dop_loss_weight', Number(e.target.value))} step="0.01" min={0} tooltip="Zero disables H3 DOP." />
						<FormField type="number" fieldPath="training.h3_dop_sigma_min" value={$projectConfig?.training?.h3_dop_sigma_min ?? 0} oninput={(e) => updateTraining('h3_dop_sigma_min', Number(e.target.value))} min={0} max={0.99} step="0.05" tooltip="Evaluate DOP only on steps at or above this shifted video sigma; 0 = every step" />
						<FormField type="number" fieldPath="training.h3_dop_probability" value={$projectConfig?.training?.h3_dop_probability ?? 1.0} oninput={(e) => updateTraining('h3_dop_probability', Number(e.target.value))} step="0.05" min={0.01} max={1} tooltip="Fraction of steps using DOP; active losses are inverse-probability scaled." />
					</div>
				</div>
			<CommandPanel processType="training" defaultFilename="train.bat" />
		{/if}

		{#if $projectConfig?.training?.model_type !== 'minimax_h3'}
		<!-- CREPA -->
		<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); position: relative; overflow: hidden;">
			<div style="position: absolute; top: 0; left: 0; right: 0; height: 2px; background: var(--accent); opacity: 0.5;"></div>

			<div class="p-5 pb-0">
				<div class="flex items-center gap-3 mb-2">
					<div class="w-8 h-8 flex items-center justify-center flex-shrink-0" style="background: var(--accent-muted); border-radius: var(--radius-sm);">
						<svg class="w-4 h-4" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path d="M3.75 13.5l10.5-11.25L12 10.5h8.25L9.75 21.75 12 13.5H3.75z"/></svg>
					</div>
					<div>
						<div class="text-[13px] font-semibold" style="color: var(--text-primary);">CREPA</div>
						<div class="text-[11px]" style="color: var(--text-muted);">Cross-frame Representation Alignment (arxiv 2506.09229)</div>
					</div>
					<div class="ml-auto">
						<FormToggle fieldPath="training.crepa" checked={$projectConfig?.training?.crepa ?? false} onchange={(e) => updateTraining('crepa', e.target.checked)} />
					</div>
				</div>
				<p class="text-[12px] leading-relaxed mb-3" style="color: var(--text-secondary);">
					Aligns intermediate DiT representations across video frames during fine-tuning, improving temporal consistency. A small projector MLP is trained alongside LoRA.
				</p>
			</div>

			<div class="p-5 pt-0 space-y-3">
				<!-- Teacher signal mode -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Teacher Signal</div>
					<FormSelect fieldPath="training.crepa_mode" value={$projectConfig?.training?.crepa_mode || 'backbone'} onchange={(e) => updateTraining('crepa_mode', e.target.value)} options={[{value: 'backbone', label: 'Backbone (deeper block)'}, {value: 'dino', label: 'DINOv2 (pre-cached)'}]} tooltip="backbone: deeper transformer block as teacher. dino: pre-cached DINOv2 features (zero VRAM, must cache first on Caching tab)." />

					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField type="number" fieldPath="training.crepa_student_block_idx" value={$projectConfig?.training?.crepa_student_block_idx ?? 16} oninput={(e) => updateTraining('crepa_student_block_idx', Number(e.target.value))} min={0} max={47} tooltip={($projectConfig?.training?.crepa_mode || 'backbone') === 'backbone' ? 'Early block whose hidden states are aligned to the teacher (default 16)' : 'DiT block whose hidden states are projected into DINOv2 space (default 16)'} />
						<FormField fieldPath="training.crepa_teacher_block_idx" label="Teacher Block" type="number" value={$projectConfig?.training?.crepa_teacher_block_idx ?? 32} oninput={(e) => updateTraining('crepa_teacher_block_idx', Number(e.target.value))} min={0} max={47} disabled={($projectConfig?.training?.crepa_mode || 'backbone') !== 'backbone'} tooltip="Deeper block providing the teacher signal (default 32, must be > student)" />
					</div>
					<FormSelect fieldPath="training.crepa_dino_model" value={$projectConfig?.training?.crepa_dino_model || 'dinov2_vitb14'} onchange={(e) => updateTraining('crepa_dino_model', e.target.value)} options={[{value: 'dinov2_vits14', label: 'ViT-S/14 (384d)'}, {value: 'dinov2_vitb14', label: 'ViT-B/14 (768d)'}, {value: 'dinov2_vitl14', label: 'ViT-L/14 (1024d)'}, {value: 'dinov2_vitg14', label: 'ViT-G/14 (1536d)'}]} disabled={($projectConfig?.training?.crepa_mode || 'backbone') !== 'dino'} tooltip="DINOv2 model variant. Must match the model used during caching." />
				</div>

				<!-- Loss parameters -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Loss Parameters</div>
					<div class="grid grid-cols-3 gap-2 mb-2">
						<FormField type="number" fieldPath="training.crepa_lambda" value={$projectConfig?.training?.crepa_lambda ?? 0.1} oninput={(e) => updateTraining('crepa_lambda', Number(e.target.value))} step="0.01" min={0} tooltip="CREPA loss weight (default 0.1)" />
						<FormField type="number" fieldPath="training.crepa_tau" value={$projectConfig?.training?.crepa_tau ?? 1.0} oninput={(e) => updateTraining('crepa_tau', Number(e.target.value))} step="0.1" min={0.01} tooltip="Temporal neighbor decay factor (default 1.0)" />
						<FormField type="number" fieldPath="training.crepa_num_neighbors" value={$projectConfig?.training?.crepa_num_neighbors ?? 2} oninput={(e) => updateTraining('crepa_num_neighbors', Number(e.target.value))} min={1} max={8} tooltip="K frames on each side for alignment (default 2)" />
					</div>
					<div class="grid grid-cols-3 gap-2">
						<FormSelect fieldPath="training.crepa_schedule" value={$projectConfig?.training?.crepa_schedule || 'constant'} onchange={(e) => updateTraining('crepa_schedule', e.target.value)} options={[{value: 'constant', label: 'Constant'}, {value: 'linear', label: 'Linear decay'}, {value: 'cosine', label: 'Cosine decay'}]} tooltip="Lambda schedule over training" />
						<FormField type="number" fieldPath="training.crepa_warmup_steps" value={$projectConfig?.training?.crepa_warmup_steps ?? 0} oninput={(e) => updateTraining('crepa_warmup_steps', Number(e.target.value))} min={0} tooltip="Steps before CREPA loss reaches full strength" />
						<div class="flex items-end pb-0.5">
							<FormToggle fieldPath="training.crepa_normalize" checked={$projectConfig?.training?.crepa_normalize ?? true} onchange={(e) => updateTraining('crepa_normalize', e.target.checked)} tooltip="L2-normalize features before similarity computation" />
						</div>
					</div>
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">EMA Cutoff</div>
					<div class="grid grid-cols-4 gap-2">
						<FormField label="Threshold" type="number" fieldPath="training.crepa_similarity_threshold" value={$projectConfig?.training?.crepa_similarity_threshold ?? ''} oninput={(e) => updateTraining('crepa_similarity_threshold', e.target.value === '' ? null : Number(e.target.value))} step="0.01" min={0} max={1} placeholder="Off" disabled={!$projectConfig?.training?.crepa} tooltip="Stops CREPA when EMA alignment reaches this cosine score. Blank keeps cutoff disabled." />
						<FormField label="EMA Decay" type="number" fieldPath="training.crepa_similarity_ema_decay" value={$projectConfig?.training?.crepa_similarity_ema_decay ?? 0.99} oninput={(e) => updateTraining('crepa_similarity_ema_decay', Number(e.target.value))} step="0.001" min={0} max={0.999} disabled={!$projectConfig?.training?.crepa || $projectConfig?.training?.crepa_similarity_threshold == null} tooltip="Smoothing for the alignment score used by cutoff." />
						<FormSelect label="Mode" fieldPath="training.crepa_threshold_mode" value={$projectConfig?.training?.crepa_threshold_mode || 'permanent'} onchange={(e) => updateTraining('crepa_threshold_mode', e.target.value)} options={[{value: 'permanent', label: 'Permanent'}, {value: 'recoverable', label: 'Recoverable'}]} disabled={!$projectConfig?.training?.crepa || $projectConfig?.training?.crepa_similarity_threshold == null} tooltip="Permanent keeps CREPA off after cutoff. Recoverable rechecks the score each step." />
						<FormField label="Step Cutoff" type="number" fieldPath="training.crepa_cutoff_step" value={$projectConfig?.training?.crepa_cutoff_step ?? 0} oninput={(e) => updateTraining('crepa_cutoff_step', Number(e.target.value))} min={0} placeholder="0" disabled={!$projectConfig?.training?.crepa} tooltip="Optional global step where CREPA is disabled. 0 keeps this disabled." />
					</div>
				</div>

				<FormField fieldPath="training.crepa_args" value={$projectConfig?.training?.crepa_args || ''} oninput={(e) => updateTraining('crepa_args', e.target.value)} placeholder="key=value ..." tooltip="Additional values passed after --crepa_args." />

				<!-- DINOv2 Caching (for CREPA dino mode) -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">DINOv2 Feature Caching</div>
					<p class="text-[10px] leading-relaxed mb-2" style="color: var(--text-muted);">
						Cache DINOv2 features for CREPA dino mode. Run this after latent caching and before training. Uses the DINOv2 model selected above.
					</p>
					<div class="mb-2">
						<FormField type="number" fieldPath="caching.dino_batch_size" value={$projectConfig?.caching?.dino_batch_size ?? 16} oninput={(e) => updateCaching('dino_batch_size', Number(e.target.value))} min={1} disabled={($projectConfig?.training?.crepa_mode || 'backbone') !== 'dino'} tooltip="Frames per DINOv2 forward pass (reduce if OOM)" />
					</div>
					<FormField fieldPath="caching.cache_dino_extra_args" value={$projectConfig?.caching?.cache_dino_extra_args || ''} oninput={(e) => updateCaching('cache_dino_extra_args', e.target.value)} placeholder="--num_workers 4 --debug_mode item" tooltip="Extra arguments appended to the DINO cache command. Use this for any CLI option without a dedicated dashboard control." />
					<div class="mb-2">
						<ProcessControls processType="cache_dino" status={dinoStatus} onStart={() => startProcess('cache_dino')} onStop={() => stopProcess('cache_dino')} />
					</div>
					<ProcessConsole lines={dinoLogs} processType="cache_dino" />
					<CommandPanel processType="cache_dino" defaultFilename="cache_dino.bat" />
				</div>
			</div>
		</div>

		<!-- Differential Guidance -->
		<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); position: relative; overflow: hidden;">
			<div style="position: absolute; top: 0; left: 0; right: 0; height: 2px; background: var(--accent); opacity: 0.5;"></div>

			<div class="p-5 pb-0">
				<div class="flex items-center gap-3 mb-2">
					<div class="w-8 h-8 flex items-center justify-center flex-shrink-0" style="background: var(--accent-muted); border-radius: var(--radius-sm);">
						<svg class="w-4 h-4" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path d="M4.5 12h15m0 0-5.25-5.25M19.5 12l-5.25 5.25M4.5 6.75l4.5 4.5-4.5 4.5"/></svg>
					</div>
					<div>
						<div class="text-[13px] font-semibold" style="color: var(--text-primary);">Differential Guidance</div>
						<div class="text-[11px]" style="color: var(--text-muted);">Prediction-relative target scaling</div>
					</div>
					<div class="ml-auto">
						<FormToggle fieldPath="training.differential_guidance" checked={$projectConfig?.training?.differential_guidance ?? false} onchange={(e) => updateTraining('differential_guidance', e.target.checked)} />
					</div>
				</div>
				<p class="text-[12px] leading-relaxed mb-3" style="color: var(--text-secondary);">
					Changes the video/main target delta during training. Default scale is 3.0 when enabled; scale 1.0 leaves the target unchanged.
				</p>
			</div>

			<div class="p-5 pt-0">
				<div class="grid grid-cols-4 gap-2">
					<FormField fieldPath="training.differential_guidance_scale" label="Scale" type="number" value={$projectConfig?.training?.differential_guidance_scale ?? 3.0} oninput={(e) => updateTraining('differential_guidance_scale', Number(e.target.value))} step="0.1" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Default 3.0. 1.0 keeps the original target; >1 strengthens the target delta; 0-1 softens it." />
					<FormSelect fieldPath="training.differential_guidance_schedule" label="Schedule" value={$projectConfig?.training?.differential_guidance_schedule || 'constant'} onchange={(e) => updateTraining('differential_guidance_schedule', e.target.value)} options={[{value:'constant',label:'Constant'}, {value:'linear',label:'Linear'}, {value:'cosine',label:'Cosine'}]} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Constant preserves legacy behavior. Linear/cosine enable warmup and decay." />
					<FormField fieldPath="training.differential_guidance_start_scale" label="Start" type="number" value={$projectConfig?.training?.differential_guidance_start_scale ?? 1.0} oninput={(e) => updateTraining('differential_guidance_start_scale', Number(e.target.value))} step="0.1" min={0} disabled={!$projectConfig?.training?.differential_guidance || ($projectConfig?.training?.differential_guidance_schedule || 'constant') === 'constant'} tooltip="Scale at the beginning of warmup." />
					<FormField fieldPath="training.differential_guidance_end_scale" label="End" type="number" value={$projectConfig?.training?.differential_guidance_end_scale ?? 1.0} oninput={(e) => updateTraining('differential_guidance_end_scale', Number(e.target.value))} step="0.1" min={0} disabled={!$projectConfig?.training?.differential_guidance || ($projectConfig?.training?.differential_guidance_schedule || 'constant') === 'constant'} tooltip="Scale after decay." />
				</div>
				<div class="grid grid-cols-3 gap-2 mt-2">
					<FormField fieldPath="training.differential_guidance_warmup_steps" label="Warmup" type="number" value={$projectConfig?.training?.differential_guidance_warmup_steps ?? 0} oninput={(e) => updateTraining('differential_guidance_warmup_steps', Number(e.target.value))} step="1" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Steps from Start to Scale." />
					<FormField fieldPath="training.differential_guidance_hold_steps" label="Hold" type="number" value={$projectConfig?.training?.differential_guidance_hold_steps ?? 0} oninput={(e) => updateTraining('differential_guidance_hold_steps', Number(e.target.value))} step="1" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Steps held at peak Scale." />
					<FormField fieldPath="training.differential_guidance_decay_steps" label="Decay" type="number" value={$projectConfig?.training?.differential_guidance_decay_steps ?? 0} oninput={(e) => updateTraining('differential_guidance_decay_steps', Number(e.target.value))} step="1" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Steps from Scale to End." />
				</div>
				<div class="grid grid-cols-4 gap-2 mt-2">
					<FormSelect fieldPath="training.differential_guidance_timestep_mode" label="Timestep" value={$projectConfig?.training?.differential_guidance_timestep_mode || 'none'} onchange={(e) => updateTraining('differential_guidance_timestep_mode', e.target.value)} options={[{value:'none',label:'Uniform'}, {value:'mid',label:'Mid sigma'}, {value:'snr',label:'Low noise'}, {value:'inverse_snr',label:'High noise'}]} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Shape guidance strength across diffusion noise levels." />
					<FormField fieldPath="training.differential_guidance_timestep_floor" label="Floor" type="number" value={$projectConfig?.training?.differential_guidance_timestep_floor ?? 1.0} oninput={(e) => updateTraining('differential_guidance_timestep_floor', Number(e.target.value))} step="0.1" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Scale used where the selected timestep weight is zero." />
					<FormField fieldPath="training.differential_guidance_residual_clip" label="RMS Clip" type="number" value={$projectConfig?.training?.differential_guidance_residual_clip ?? 0.0} oninput={(e) => updateTraining('differential_guidance_residual_clip', Number(e.target.value))} step="0.1" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Clip residuals at this RMS multiple; zero disables." />
					<FormToggle fieldPath="training.differential_guidance_normalize_residual" label="RMS Normalize" checked={$projectConfig?.training?.differential_guidance_normalize_residual ?? false} onchange={(e) => updateTraining('differential_guidance_normalize_residual', e.target.checked)} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Normalize each sample residual by its RMS." />
				</div>
				<div class="grid grid-cols-4 gap-2 mt-2">
					<FormField fieldPath="training.differential_guidance_adaptive_target_norm" label="Target Grad" type="number" value={$projectConfig?.training?.differential_guidance_adaptive_target_norm ?? 0.0} oninput={(e) => updateTraining('differential_guidance_adaptive_target_norm', Number(e.target.value))} step="0.01" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Target video gradient norm; zero disables. Do not combine with Target V/A." />
					<FormField fieldPath="training.differential_guidance_adaptive_target_ratio" label="Target V/A" type="number" value={$projectConfig?.training?.differential_guidance_adaptive_target_ratio ?? 0.0} oninput={(e) => updateTraining('differential_guidance_adaptive_target_ratio', Number(e.target.value))} step="0.1" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Target video/audio gradient ratio for AV training; zero disables." />
					<FormField fieldPath="training.differential_guidance_adaptive_ema" label="EMA" type="number" value={$projectConfig?.training?.differential_guidance_adaptive_ema ?? 0.95} oninput={(e) => updateTraining('differential_guidance_adaptive_ema', Number(e.target.value))} step="0.01" min={0} max={0.9999} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Gradient feedback smoothing." />
					<FormField fieldPath="training.differential_guidance_adaptive_rate" label="Rate" type="number" value={$projectConfig?.training?.differential_guidance_adaptive_rate ?? 0.1} oninput={(e) => updateTraining('differential_guidance_adaptive_rate', Number(e.target.value))} step="0.01" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Adaptive response rate." />
				</div>
				<div class="grid grid-cols-2 gap-2 mt-2">
					<FormField fieldPath="training.differential_guidance_adaptive_min" label="Adaptive Min" type="number" value={$projectConfig?.training?.differential_guidance_adaptive_min ?? 0.25} oninput={(e) => updateTraining('differential_guidance_adaptive_min', Number(e.target.value))} step="0.05" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Minimum adaptive multiplier." />
					<FormField fieldPath="training.differential_guidance_adaptive_max" label="Adaptive Max" type="number" value={$projectConfig?.training?.differential_guidance_adaptive_max ?? 4.0} oninput={(e) => updateTraining('differential_guidance_adaptive_max', Number(e.target.value))} step="0.1" min={0} disabled={!$projectConfig?.training?.differential_guidance} tooltip="Maximum adaptive multiplier." />
				</div>
			</div>
		</div>

		<!-- Self-Flow -->
		<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); position: relative; overflow: hidden;">
			<div style="position: absolute; top: 0; left: 0; right: 0; height: 2px; background: var(--accent); opacity: 0.5;"></div>

			<div class="p-5 pb-0">
				<div class="flex items-center gap-3 mb-2">
					<div class="w-8 h-8 flex items-center justify-center flex-shrink-0" style="background: var(--accent-muted); border-radius: var(--radius-sm);">
						<svg class="w-4 h-4" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path d="M7.5 21L3 16.5m0 0L7.5 12M3 16.5h13.5m0-13.5L21 7.5m0 0L16.5 12M21 7.5H7.5"/></svg>
					</div>
					<div>
						<div class="text-[13px] font-semibold" style="color: var(--text-primary);">Self-Flow</div>
						<div class="text-[11px]" style="color: var(--text-muted);">Dual-timestep noising + EMA-teacher feature alignment regularization</div>
					</div>
					<div class="ml-auto">
						<FormToggle fieldPath="training.self_flow" checked={$projectConfig?.training?.self_flow ?? false} onchange={(e) => updateTraining('self_flow', e.target.checked)} />
					</div>
				</div>
				<p class="text-[12px] leading-relaxed mb-3" style="color: var(--text-secondary);">
					Self-Flow regularizes training by aligning student features with an EMA-updated teacher model across different noise levels.
				</p>
			</div>

			<div class="p-5 pt-0 space-y-3">
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Architecture</div>
					<div class="grid grid-cols-3 gap-2 mb-2">
						<FormSelect fieldPath="training.self_flow_teacher_mode" value={$projectConfig?.training?.self_flow_teacher_mode ?? 'ema'} onchange={(e) => updateTraining('self_flow_teacher_mode', e.target.value)} options={[{value: 'ema', label: 'EMA (canonical)'}, {value: 'partial_ema', label: 'Partial EMA'}, {value: 'base', label: 'Base consistency'}]} tooltip="ema: canonical Self-Flow EMA teacher over all trainable transformer parameters. partial_ema: lower-memory approximation over the teacher block. base: frozen pretrained consistency teacher; not canonical Self-Flow." />
						<FormField type="number" fieldPath="training.self_flow_student_block_idx" value={$projectConfig?.training?.self_flow_student_block_idx ?? 16} oninput={(e) => updateTraining('self_flow_student_block_idx', Number(e.target.value))} min={0} max={47} tooltip="Student feature block index (overridden by ratio when set)" />
						<FormField fieldPath="training.self_flow_teacher_block_idx" label="Teacher Block" type="number" value={$projectConfig?.training?.self_flow_teacher_block_idx ?? 32} oninput={(e) => updateTraining('self_flow_teacher_block_idx', Number(e.target.value))} min={0} max={47} tooltip="Teacher feature block index (must be > student; overridden by ratio when set)" />
					</div>
					<div class="grid grid-cols-3 gap-2">
						<FormField type="number" fieldPath="training.self_flow_student_block_ratio" value={$projectConfig?.training?.self_flow_student_block_ratio ?? ''} oninput={(e) => updateTraining('self_flow_student_block_ratio', e.target.value === '' ? null : Number(e.target.value))} step="0.05" min={0} max={1} placeholder="Use index" tooltip="Optional ratio-based student block: floor(ratio × depth). Leave blank to use the student block index." />
						<FormField type="number" fieldPath="training.self_flow_teacher_block_ratio" value={$projectConfig?.training?.self_flow_teacher_block_ratio ?? ''} oninput={(e) => updateTraining('self_flow_teacher_block_ratio', e.target.value === '' ? null : Number(e.target.value))} step="0.05" min={0} max={1} placeholder="Use index" tooltip="Optional ratio-based teacher block: ceil(ratio × depth). Leave blank to use the teacher block index." />
						<FormField type="number" fieldPath="training.self_flow_student_block_stochastic_range" value={$projectConfig?.training?.self_flow_student_block_stochastic_range ?? 0} oninput={(e) => updateTraining('self_flow_student_block_stochastic_range', Number(e.target.value))} min={0} max={8} tooltip="Randomly vary student capture block ±N each step. 0 = fixed block. Adds regularization variety but uses a shared projector across depths." />
					</div>
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Loss Parameters</div>
					<div class="grid grid-cols-3 gap-2 mb-2">
						<FormField type="number" fieldPath="training.self_flow_lambda" value={$projectConfig?.training?.self_flow_lambda ?? 0.1} oninput={(e) => updateTraining('self_flow_lambda', Number(e.target.value))} step="0.01" min={0} tooltip="Self-Flow base loss weight. Scaled by the same schedule as temporal lambdas." />
						<FormField type="number" fieldPath="training.self_flow_mask_ratio" value={$projectConfig?.training?.self_flow_mask_ratio ?? 0.1} oninput={(e) => updateTraining('self_flow_mask_ratio', Number(e.target.value))} step="0.05" min={0} max={0.5} tooltip="Fraction of tokens given the alternate timestep in dual-timestep noising. Valid range [0, 0.5]." />
						<FormField type="number" fieldPath="training.self_flow_max_loss" value={$projectConfig?.training?.self_flow_max_loss ?? 0.0} oninput={(e) => updateTraining('self_flow_max_loss', Number(e.target.value))} step="0.01" min={0} placeholder="Disabled" tooltip="Rescale total Self-Flow loss if its magnitude exceeds this value. 0 = disabled. Prevents Self-Flow from dominating the main task loss early in training." />
					</div>
					<div class="grid grid-cols-4 gap-2 mb-2">
						<FormField type="number" fieldPath="training.self_flow_teacher_momentum" value={$projectConfig?.training?.self_flow_teacher_momentum ?? 0.999} oninput={(e) => updateTraining('self_flow_teacher_momentum', Number(e.target.value))} step="0.001" min={0} max={1} tooltip="EMA momentum for teacher updates (only used when teacher_mode=ema or partial_ema)" />
						<FormField type="number" fieldPath="training.self_flow_projector_lr" value={$projectConfig?.training?.self_flow_projector_lr ?? ''} oninput={(e) => updateTraining('self_flow_projector_lr', e.target.value ? Number(e.target.value) : null)} placeholder="Same as LR" step="any" tooltip="Separate LR for projector MLP" />
						<FormSelect fieldPath="training.self_flow_projector_activation" value={$projectConfig?.training?.self_flow_projector_activation ?? 'silu'} onchange={(e) => updateTraining('self_flow_projector_activation', e.target.value)} options={['silu', 'gelu']} tooltip="Projector activation for Self-Flow." />
						<FormField type="number" fieldPath="training.self_flow_lambda_audio" value={$projectConfig?.training?.self_flow_lambda_audio ?? 0.0} oninput={(e) => updateTraining('self_flow_lambda_audio', Number(e.target.value))} step="0.01" min={0} tooltip="Optional Self-Flow audio loss weight." />
					</div>
					<div class="grid grid-cols-3 gap-2">
						<div class="flex items-end pb-0.5">
							<FormToggle fieldPath="training.self_flow_dual_timestep" checked={$projectConfig?.training?.self_flow_dual_timestep ?? true} onchange={(e) => updateTraining('self_flow_dual_timestep', e.target.checked)} tooltip="Sample independent timesteps for student/teacher" />
						</div>
						<div class="flex items-end pb-0.5">
							<FormToggle fieldPath="training.self_flow_frame_level_mask" checked={$projectConfig?.training?.self_flow_frame_level_mask ?? false} onchange={(e) => updateTraining('self_flow_frame_level_mask', e.target.checked)} tooltip="Mask whole frames instead of individual tokens. More semantically meaningful masking for video." />
						</div>
						<div class="flex items-end pb-0.5">
							<FormToggle fieldPath="training.self_flow_mask_focus_loss" checked={$projectConfig?.training?.self_flow_mask_focus_loss ?? false} onchange={(e) => updateTraining('self_flow_mask_focus_loss', e.target.checked)} tooltip="Focus the representation loss only on the masked (higher-noise) tokens. Standard: loss over all tokens." />
						</div>
					</div>
					<div class="grid grid-cols-1 gap-2 mt-2">
						<div class="flex items-end pb-0.5">
							<FormToggle fieldPath="training.self_flow_offload_teacher_features" checked={$projectConfig?.training?.self_flow_offload_teacher_features ?? false} onchange={(e) => updateTraining('self_flow_offload_teacher_features', e.target.checked)} tooltip="Offload cached teacher features to CPU to reduce VRAM" />
						</div>
					</div>
				</div>

				<!-- Temporal Consistency -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-1" style="color: var(--text-primary);">Temporal Consistency</div>
					<div class="text-[11px] mb-2" style="color: var(--text-muted);">Frame-neighbor and motion-delta losses to preserve temporal coherence during fine-tuning</div>
					<div class="grid grid-cols-3 gap-2 mb-2">
						<FormSelect fieldPath="training.self_flow_temporal_mode" value={$projectConfig?.training?.self_flow_temporal_mode ?? 'off'} onchange={(e) => updateTraining('self_flow_temporal_mode', e.target.value)} options={[{value: 'off', label: 'Off'}, {value: 'frame', label: 'Frame'}, {value: 'delta', label: 'Delta'}, {value: 'hybrid', label: 'Hybrid'}]} tooltip="off: disabled, frame: neighbor alignment, delta: motion consistency, hybrid: both" />
						<FormField type="number" fieldPath="training.self_flow_lambda_temporal" value={$projectConfig?.training?.self_flow_lambda_temporal ?? 0.0} oninput={(e) => updateTraining('self_flow_lambda_temporal', Number(e.target.value))} step="0.01" min={0} tooltip="Loss weight for frame-level temporal alignment (frame/hybrid modes)" />
						<FormField type="number" fieldPath="training.self_flow_lambda_delta" value={$projectConfig?.training?.self_flow_lambda_delta ?? 0.0} oninput={(e) => updateTraining('self_flow_lambda_delta', Number(e.target.value))} step="0.01" min={0} tooltip="Loss weight for motion delta alignment (delta/hybrid modes)" />
					</div>
					<div class="grid grid-cols-3 gap-2 mb-2">
						<FormField type="number" fieldPath="training.self_flow_num_neighbors" value={$projectConfig?.training?.self_flow_num_neighbors ?? 2} oninput={(e) => updateTraining('self_flow_num_neighbors', Number(e.target.value))} min={0} max={8} tooltip="Temporal neighbors on each side for frame alignment" />
						<FormField type="number" fieldPath="training.self_flow_temporal_tau" value={$projectConfig?.training?.self_flow_temporal_tau ?? 1.0} oninput={(e) => updateTraining('self_flow_temporal_tau', Number(e.target.value))} step="0.1" min={0.1} tooltip="Neighbor weight decay factor (higher = slower decay)" />
						<FormField type="number" fieldPath="training.self_flow_delta_num_steps" value={$projectConfig?.training?.self_flow_delta_num_steps ?? 1} oninput={(e) => updateTraining('self_flow_delta_num_steps', Number(e.target.value))} min={1} max={8} tooltip="Multi-step delta: 1 = adjacent frames only" />
					</div>
					<div class="grid grid-cols-3 gap-2 mb-2">
						<FormSelect fieldPath="training.self_flow_temporal_granularity" value={$projectConfig?.training?.self_flow_temporal_granularity ?? 'frame'} onchange={(e) => updateTraining('self_flow_temporal_granularity', e.target.value)} options={[{value: 'frame', label: 'Frame'}, {value: 'patch', label: 'Patch'}]} tooltip="frame: mean-pooled per frame (fast), patch: per-token spatial (stronger)" />
						<FormField type="number" fieldPath="training.self_flow_patch_spatial_radius" value={$projectConfig?.training?.self_flow_patch_spatial_radius ?? 0} oninput={(e) => updateTraining('self_flow_patch_spatial_radius', Number(e.target.value))} min={0} max={4} tooltip="Local spatial radius for patch matching (0 = strict position)" />
						<FormSelect fieldPath="training.self_flow_patch_match_mode" value={$projectConfig?.training?.self_flow_patch_match_mode ?? 'hard'} onchange={(e) => updateTraining('self_flow_patch_match_mode', e.target.value)} options={[{value: 'hard', label: 'Hard'}, {value: 'soft', label: 'Soft'}]} tooltip="hard: best match in window, soft: softmax-weighted" />
					</div>
					<div class="grid grid-cols-2 gap-2 mb-2">
						<FormSelect fieldPath="training.self_flow_motion_weighting" value={$projectConfig?.training?.self_flow_motion_weighting ?? 'none'} onchange={(e) => updateTraining('self_flow_motion_weighting', e.target.value)} options={[{value: 'none', label: 'None'}, {value: 'teacher_delta', label: 'Teacher Delta'}]} tooltip="Upweight regions with more motion in teacher features" />
						<FormField type="number" fieldPath="training.self_flow_motion_weight_strength" value={$projectConfig?.training?.self_flow_motion_weight_strength ?? 0.0} oninput={(e) => updateTraining('self_flow_motion_weight_strength', Number(e.target.value))} step="0.1" min={0} tooltip="How strongly motion affects per-token weighting" />
					</div>
					<div class="grid grid-cols-3 gap-2">
						<FormSelect fieldPath="training.self_flow_temporal_schedule" value={$projectConfig?.training?.self_flow_temporal_schedule ?? 'constant'} onchange={(e) => updateTraining('self_flow_temporal_schedule', e.target.value)} options={[{value: 'constant', label: 'Constant'}, {value: 'linear', label: 'Linear decay'}, {value: 'cosine', label: 'Cosine decay'}, {value: 'polynomial', label: 'Polynomial decay'}]} tooltip="Schedule for all Self-Flow lambdas." />
						<FormField type="number" fieldPath="training.self_flow_temporal_warmup_steps" value={$projectConfig?.training?.self_flow_temporal_warmup_steps ?? 0} oninput={(e) => updateTraining('self_flow_temporal_warmup_steps', Number(e.target.value))} min={0} tooltip="Linear ramp-up before temporal loss reaches full weight" />
						<FormField type="number" fieldPath="training.self_flow_temporal_max_steps" value={$projectConfig?.training?.self_flow_temporal_max_steps ?? 0} oninput={(e) => updateTraining('self_flow_temporal_max_steps', Number(e.target.value))} min={0} tooltip="Step at which decay reaches its end weight (0 = no decay)" />
					</div>
					<div class="grid grid-cols-3 gap-2 mt-2">
						<FormField type="number" fieldPath="training.self_flow_schedule_end_weight" value={$projectConfig?.training?.self_flow_schedule_end_weight ?? 0.0} oninput={(e) => updateTraining('self_flow_schedule_end_weight', Number(e.target.value))} min={0} max={1} step="0.01" tooltip="Final schedule multiplier after temporal_max_steps." />
						<FormField type="number" fieldPath="training.self_flow_schedule_power" value={$projectConfig?.training?.self_flow_schedule_power ?? 1.0} oninput={(e) => updateTraining('self_flow_schedule_power', Number(e.target.value))} min={0.000001} step="0.1" tooltip="Exponent used by polynomial decay." />
						<FormField type="number" fieldPath="training.self_flow_schedule_cutoff_step" value={$projectConfig?.training?.self_flow_schedule_cutoff_step ?? 0} oninput={(e) => updateTraining('self_flow_schedule_cutoff_step', Number(e.target.value))} min={0} tooltip="Hard-disable Self-Flow at this step (0 = disabled)." />
					</div>
					<div class="grid grid-cols-3 gap-2 mt-2">
						<FormField type="number" fieldPath="training.self_flow_similarity_cutoff" value={$projectConfig?.training?.self_flow_similarity_cutoff ?? ''} oninput={(e) => updateTraining('self_flow_similarity_cutoff', e.target.value ? Number(e.target.value) : null)} min={-1} max={1} step="0.01" placeholder="Disabled" tooltip="Disable the loss when EMA cosine reaches this threshold." />
						<FormField type="number" fieldPath="training.self_flow_similarity_ema_decay" value={$projectConfig?.training?.self_flow_similarity_ema_decay ?? 0.99} oninput={(e) => updateTraining('self_flow_similarity_ema_decay', Number(e.target.value))} min={0} max={0.999999} step="0.001" tooltip="EMA decay for the similarity cutoff signal." />
						<FormSelect fieldPath="training.self_flow_similarity_cutoff_mode" value={$projectConfig?.training?.self_flow_similarity_cutoff_mode ?? 'permanent'} onchange={(e) => updateTraining('self_flow_similarity_cutoff_mode', e.target.value)} options={[{value: 'permanent', label: 'Permanent cutoff'}, {value: 'recoverable', label: 'Recoverable cutoff'}]} tooltip="Permanent latches once reached; recoverable keeps measuring and resumes if similarity falls." />
					</div>
				</div>
				<FormField fieldPath="training.self_flow_args" value={$projectConfig?.training?.self_flow_args || ''} oninput={(e) => updateTraining('self_flow_args', e.target.value)} placeholder="key=value ..." tooltip="Additional values passed after --self_flow_args." />
			</div>
		</div>

		<!-- HFATO (ViBe) -->
		<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); position: relative; overflow: hidden;">
			<div style="position: absolute; top: 0; left: 0; right: 0; height: 2px; background: var(--accent); opacity: 0.5;"></div>

			<div class="p-5 pb-0">
				<div class="flex items-center gap-3 mb-2">
					<div class="w-8 h-8 flex items-center justify-center flex-shrink-0" style="background: var(--accent-muted); border-radius: var(--radius-sm);">
						<svg class="w-4 h-4" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path d="M2.25 15.75l5.159-5.159a2.25 2.25 0 013.182 0l5.159 5.159m-1.5-1.5l1.409-1.409a2.25 2.25 0 013.182 0l2.909 2.909M3.75 21h16.5A2.25 2.25 0 0022.5 18.75V5.25A2.25 2.25 0 0020.25 3H3.75A2.25 2.25 0 001.5 5.25v13.5A2.25 2.25 0 003.75 21z"/></svg>
					</div>
					<div>
						<div class="text-[13px] font-semibold" style="color: var(--text-primary);">HFATO</div>
						<div class="text-[11px]" style="color: var(--text-muted);">High-Frequency Awareness Training Objective (ViBe, arxiv 2603.23326)</div>
					</div>
					<div class="ml-auto">
						<FormToggle fieldPath="training.hfato" checked={$projectConfig?.training?.hfato ?? false} onchange={(e) => updateTraining('hfato', e.target.checked)} />
					</div>
				</div>
				<p class="text-[12px] leading-relaxed mb-3" style="color: var(--text-secondary);">
					Degrades clean latents via downsample-upsample before noise addition, then trains the model to reconstruct the original clean latents. Enables image-only training without losing video temporal coherence. Use with Relay LoRA workflow for best results.
				</p>
			</div>

			<div class="p-5 pt-0 space-y-3">
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Parameters</div>
					<div class="grid grid-cols-3 gap-2">
						<FormField type="number" fieldPath="training.hfato_scale_factor" value={$projectConfig?.training?.hfato_scale_factor ?? 0.5} oninput={(e) => updateTraining('hfato_scale_factor', Number(e.target.value))} step="0.05" min={0.05} max={1.0} tooltip="Downsample ratio for spatial degradation. 0.5 = halve each spatial dimension. Lower = more aggressive degradation (default 0.5)" />
						<FormSelect fieldPath="training.hfato_interpolation" value={$projectConfig?.training?.hfato_interpolation || 'trilinear'} onchange={(e) => updateTraining('hfato_interpolation', e.target.value)} options={[{value: 'trilinear', label: 'Trilinear'}, {value: 'nearest', label: 'Nearest'}, {value: 'bilinear', label: 'Bilinear'}, {value: 'bicubic', label: 'Bicubic'}]} tooltip="Interpolation mode for downsample-upsample. ViBe uses trilinear with align_corners=False (default)" />
						<FormField type="number" fieldPath="training.hfato_probability" value={$projectConfig?.training?.hfato_probability ?? 1.0} oninput={(e) => updateTraining('hfato_probability', Number(e.target.value))} step="0.05" min={0.05} max={1.0} tooltip="Probability of applying HFATO per training step. 1.0 = always apply (default 1.0)" />
					</div>
					<div class="mt-2">
						<FormField fieldPath="training.hfato_args" value={$projectConfig?.training?.hfato_args || ''} oninput={(e) => updateTraining('hfato_args', e.target.value)} placeholder="key=value ..." tooltip="Additional values passed after --hfato_args." />
					</div>
				</div>
			</div>
		</div>

		<!-- Latent Temporal Objectives -->
		<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); position: relative; overflow: hidden;">
			<div style="position: absolute; top: 0; left: 0; right: 0; height: 2px; background: var(--accent); opacity: 0.5;"></div>

			<div class="p-5 pb-0">
				<div class="flex items-center gap-3 mb-2">
					<div class="w-8 h-8 flex items-center justify-center flex-shrink-0" style="background: var(--accent-muted); border-radius: var(--radius-sm);">
						<svg class="w-4 h-4" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path d="M4.5 12.75l6-6 4.5 4.5 4.5-4.5M4.5 17.25l6-6 4.5 4.5 4.5-4.5"/></svg>
					</div>
					<div>
						<div class="text-[13px] font-semibold" style="color: var(--text-primary);">Latent Temporal Objectives</div>
						<div class="text-[11px]" style="color: var(--text-muted);">Clean-latent motion weighting and predicted-latent derivative loss</div>
					</div>
				</div>
				<p class="text-[12px] leading-relaxed mb-3" style="color: var(--text-secondary);">
					Training-only terms: per-frame denoising weights from clean latent deltas, plus optional derivative matching on predicted x0 or velocity.
				</p>
			</div>

			<div class="p-5 pt-0 space-y-3">
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-2">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">Latent Motion Weighting</span>
						<FormToggle fieldPath="training.latent_temporal_weighting" checked={$projectConfig?.training?.latent_temporal_weighting ?? false} onchange={(e) => updateTraining('latent_temporal_weighting', e.target.checked)} />
					</div>
					<div class="grid grid-cols-3 gap-2 mb-2">
						<FormField type="number" fieldPath="training.latent_temporal_weighting_alpha" value={$projectConfig?.training?.latent_temporal_weighting_alpha ?? 0.5} oninput={(e) => updateTraining('latent_temporal_weighting_alpha', Number(e.target.value))} step="0.05" min={0} disabled={!$projectConfig?.training?.latent_temporal_weighting} tooltip="Strength of clean-latent motion weighting. Start lower for full fine-tuning." />
						<FormSelect fieldPath="training.latent_temporal_weighting_mode" value={$projectConfig?.training?.latent_temporal_weighting_mode || 'log'} onchange={(e) => updateTraining('latent_temporal_weighting_mode', e.target.value)} options={[{value: 'log', label: 'Log'}, {value: 'linear', label: 'Linear'}]} disabled={!$projectConfig?.training?.latent_temporal_weighting} tooltip="How frame-to-frame latent discrepancy is converted to motion scores." />
						<FormSelect fieldPath="training.latent_temporal_weighting_normalize" value={$projectConfig?.training?.latent_temporal_weighting_normalize || 'mean'} onchange={(e) => updateTraining('latent_temporal_weighting_normalize', e.target.value)} options={[{value: 'mean', label: 'Mean'}, {value: 'max', label: 'Max'}, {value: 'none', label: 'None'}]} disabled={!$projectConfig?.training?.latent_temporal_weighting} tooltip="Normalization applied before turning motion scores into loss weights." />
					</div>
					<div class="grid grid-cols-2 gap-2">
						<FormField type="number" fieldPath="training.latent_temporal_weighting_clip_min" value={$projectConfig?.training?.latent_temporal_weighting_clip_min ?? 0.5} oninput={(e) => updateTraining('latent_temporal_weighting_clip_min', Number(e.target.value))} step="0.05" min={0.01} disabled={!$projectConfig?.training?.latent_temporal_weighting} tooltip="Lower clamp before final mean rescale." />
						<FormField type="number" fieldPath="training.latent_temporal_weighting_clip_max" value={$projectConfig?.training?.latent_temporal_weighting_clip_max ?? 2.0} oninput={(e) => updateTraining('latent_temporal_weighting_clip_max', Number(e.target.value))} step="0.05" min={0.01} disabled={!$projectConfig?.training?.latent_temporal_weighting} tooltip="Upper clamp before final mean rescale." />
					</div>
					<div class="mt-2">
						<FormField fieldPath="training.latent_temporal_weighting_args" value={$projectConfig?.training?.latent_temporal_weighting_args || ''} oninput={(e) => updateTraining('latent_temporal_weighting_args', e.target.value)} placeholder="alpha=0.5 clip_max=2.0" disabled={!$projectConfig?.training?.latent_temporal_weighting} tooltip="Additional values passed after --latent_temporal_weighting_args." />
					</div>
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-2">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">Predicted Latent Delta Loss</span>
						<FormToggle fieldPath="training.latent_delta_loss" checked={$projectConfig?.training?.latent_delta_loss ?? false} onchange={(e) => updateTraining('latent_delta_loss', e.target.checked)} />
					</div>
					<div class="grid grid-cols-4 gap-2 mb-2">
						<FormField type="number" fieldPath="training.latent_delta_loss_weight" value={$projectConfig?.training?.latent_delta_loss_weight ?? 0.03} oninput={(e) => updateTraining('latent_delta_loss_weight', Number(e.target.value))} step="0.005" min={0} disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="Extra latent temporal loss weight. Use 0.01-0.05 as a first range." />
						<FormSelect fieldPath="training.latent_delta_loss_order" value={$projectConfig?.training?.latent_delta_loss_order || '1'} onchange={(e) => updateTraining('latent_delta_loss_order', e.target.value)} options={[{value: '1', label: 'Delta'}, {value: '2', label: 'Accel'}, {value: '1+2', label: 'Delta + Accel'}]} disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="First-order delta, second-order acceleration, or both." />
						<FormSelect fieldPath="training.latent_delta_loss_target" value={$projectConfig?.training?.latent_delta_loss_target || 'x0'} onchange={(e) => updateTraining('latent_delta_loss_target', e.target.value)} options={[{value: 'x0', label: 'x0'}, {value: 'velocity', label: 'Velocity'}]} disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="Latent quantity whose temporal derivatives are matched." />
						<FormSelect fieldPath="training.latent_delta_loss_type" value={$projectConfig?.training?.latent_delta_loss_type || 'mse'} onchange={(e) => updateTraining('latent_delta_loss_type', e.target.value)} options={[{value: 'mse', label: 'MSE'}, {value: 'l1', label: 'L1'}, {value: 'huber', label: 'Huber'}, {value: 'smooth_l1', label: 'Smooth L1'}]} disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="Loss function for temporal derivative matching." />
					</div>
					<div class="grid grid-cols-4 gap-2">
						<FormField type="number" fieldPath="training.latent_delta_loss_sigma_min" value={$projectConfig?.training?.latent_delta_loss_sigma_min ?? 0.05} oninput={(e) => updateTraining('latent_delta_loss_sigma_min', Number(e.target.value))} step="0.01" min={0} max={1} disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="Minimum sigma where the extra loss is active." />
						<FormField type="number" fieldPath="training.latent_delta_loss_sigma_max" value={$projectConfig?.training?.latent_delta_loss_sigma_max ?? 0.85} oninput={(e) => updateTraining('latent_delta_loss_sigma_max', Number(e.target.value))} step="0.01" min={0} max={1} disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="Maximum sigma where the extra loss is active." />
						<FormField type="number" fieldPath="training.latent_delta_loss_second_order_weight" value={$projectConfig?.training?.latent_delta_loss_second_order_weight ?? 0.5} oninput={(e) => updateTraining('latent_delta_loss_second_order_weight', Number(e.target.value))} step="0.05" min={0} disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="Relative weight for second-order acceleration when enabled." />
						<FormField type="number" fieldPath="training.latent_delta_loss_huber_delta" value={$projectConfig?.training?.latent_delta_loss_huber_delta ?? 1.0} oninput={(e) => updateTraining('latent_delta_loss_huber_delta', Number(e.target.value))} step="0.1" min={0.01} disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="Huber beta when using huber or smooth_l1." />
					</div>
					<div class="mt-2">
						<FormField fieldPath="training.latent_delta_loss_args" value={$projectConfig?.training?.latent_delta_loss_args || ''} oninput={(e) => updateTraining('latent_delta_loss_args', e.target.value)} placeholder="weight=0.03 order=1 target=x0" disabled={!$projectConfig?.training?.latent_delta_loss} tooltip="Additional values passed after --latent_delta_loss_args." />
					</div>
				</div>
			</div>
		</div>

		<!-- Audio Features (shown when mode is av/audio) -->
		{#if ($projectConfig?.training?.ltx2_mode || 'video') !== 'video'}
		<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); position: relative; overflow: hidden;">
			<div style="position: absolute; top: 0; left: 0; right: 0; height: 2px; background: var(--accent); opacity: 0.5;"></div>

			<div class="p-5 pb-0">
				<div class="flex items-center gap-3 mb-2">
					<div class="w-8 h-8 flex items-center justify-center flex-shrink-0" style="background: var(--accent-muted); border-radius: var(--radius-sm);">
						<svg class="w-4 h-4" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path d="M19.114 5.636a9 9 0 010 12.728M16.463 8.288a5.25 5.25 0 010 7.424M6.75 8.25l4.72-4.72a.75.75 0 011.28.53v15.88a.75.75 0 01-1.28.53l-4.72-4.72H4.51c-.88 0-1.704-.507-1.938-1.354A9.01 9.01 0 012.25 12c0-.83.112-1.633.322-2.396C2.806 8.756 3.63 8.25 4.51 8.25H6.75z"/></svg>
					</div>
					<div>
						<div class="text-[13px] font-semibold" style="color: var(--text-primary);">Audio Features</div>
						<div class="text-[11px]" style="color: var(--text-muted);">Audio loss balancing, supervision, and regularization</div>
					</div>
				</div>
			</div>

			<div class="p-5 space-y-3">
				{#if ($projectConfig?.training?.ltx2_mode || 'video') === 'av'}
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">AV Curriculum</div>
					<FormSelect fieldPath="training.av_curriculum_mode" value={$projectConfig?.training?.av_curriculum_mode || 'none'} onchange={(e) => updateTraining('av_curriculum_mode', e.target.value)} options={[{value: 'none', label: 'Off (flat joint)'}, {value: 'alternating', label: 'Alternating'}, {value: 'two_stage', label: 'Two Stage'}]} tooltip="Optimizer-step-based video/audio loss curriculum. Validation remains joint." />
					{#if ($projectConfig?.training?.av_curriculum_mode || 'none') === 'alternating'}
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField type="number" fieldPath="training.av_curriculum_interval_steps" value={$projectConfig?.training?.av_curriculum_interval_steps ?? 1} oninput={(e) => updateTraining('av_curriculum_interval_steps', Number(e.target.value))} min={1} tooltip="Successful optimizer steps per modality before switching." />
						<FormSelect fieldPath="training.av_curriculum_start_modality" value={$projectConfig?.training?.av_curriculum_start_modality || 'video'} onchange={(e) => updateTraining('av_curriculum_start_modality', e.target.value)} options={[{value: 'video', label: 'Video First'}, {value: 'audio', label: 'Audio First'}]} tooltip="Active modality in the first alternating phase." />
					</div>
					{:else if ($projectConfig?.training?.av_curriculum_mode || 'none') === 'two_stage'}
					<div class="grid grid-cols-3 gap-2 mt-2">
						<FormField type="number" fieldPath="training.av_curriculum_stage1_steps" value={$projectConfig?.training?.av_curriculum_stage1_steps ?? 0} oninput={(e) => updateTraining('av_curriculum_stage1_steps', Number(e.target.value))} min={1} tooltip="Successful optimizer steps before switching to stage 2." />
						<FormSelect fieldPath="training.av_curriculum_stage1_policy" value={$projectConfig?.training?.av_curriculum_stage1_policy || 'video'} onchange={(e) => updateTraining('av_curriculum_stage1_policy', e.target.value)} options={[{value: 'video', label: 'Video'}, {value: 'audio', label: 'Audio'}, {value: 'joint', label: 'Joint'}]} tooltip="Losses active during stage 1." />
						<FormSelect fieldPath="training.av_curriculum_stage2_policy" value={$projectConfig?.training?.av_curriculum_stage2_policy || 'joint'} onchange={(e) => updateTraining('av_curriculum_stage2_policy', e.target.value)} options={[{value: 'video', label: 'Video'}, {value: 'audio', label: 'Audio'}, {value: 'joint', label: 'Joint'}]} tooltip="Losses active after stage 1." />
					</div>
					{/if}
					{#if ($projectConfig?.training?.av_curriculum_mode || 'none') !== 'none'}
					<p class="text-[10px] leading-relaxed mt-2" style="color: var(--text-muted);">Requires paired AV batches, static positive loss weights, joint training, and no independent auxiliary AV objective.</p>
					{/if}
				</div>
				{/if}

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Loss Balance</div>
					<FormSelect fieldPath="training.audio_loss_balance_mode" value={$projectConfig?.training?.audio_loss_balance_mode || 'none'} onchange={(e) => updateTraining('audio_loss_balance_mode', e.target.value)} options={[{value: 'none', label: 'None (static weights)'}, {value: 'inv_freq', label: 'Inverse Frequency'}, {value: 'ema_mag', label: 'EMA Magnitude'}, {value: 'uncertainty', label: 'Uncertainty'}, {value: 'ogm_ge', label: 'OGM-GE'}]} tooltip="Dynamic audio loss balancing mode" />
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField type="number" fieldPath="training.audio_loss_balance_ema_init" value={$projectConfig?.training?.audio_loss_balance_ema_init ?? 1.0} oninput={(e) => updateTraining('audio_loss_balance_ema_init', Number(e.target.value))} step="0.1" min={0} tooltip="Initial EMA value for audio-loss balancing." />
						{#if ($projectConfig?.training?.audio_loss_balance_mode || 'none') === 'uncertainty'}
							<FormField type="number" fieldPath="training.uncertainty_lr" value={$projectConfig?.training?.uncertainty_lr ?? ''} oninput={(e) => updateTraining('uncertainty_lr', e.target.value ? Number(e.target.value) : null)} placeholder="Optional" step="any" tooltip="Learning rate for uncertainty-based balancing." />
						{:else if ($projectConfig?.training?.audio_loss_balance_mode || 'none') === 'ogm_ge'}
							<FormField type="number" fieldPath="training.ogm_ge_alpha" value={$projectConfig?.training?.ogm_ge_alpha ?? 0.3} oninput={(e) => updateTraining('ogm_ge_alpha', Number(e.target.value))} step="0.05" min={0} tooltip="Alpha parameter for OGM-GE balancing." />
						{/if}
					</div>
					{#if ($projectConfig?.training?.audio_loss_balance_mode || 'none') === 'inv_freq'}
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField type="number" fieldPath="training.audio_loss_balance_beta" value={$projectConfig?.training?.audio_loss_balance_beta ?? 0.01} oninput={(e) => updateTraining('audio_loss_balance_beta', Number(e.target.value))} step="0.005" tooltip="EMA update factor" />
						<FormField type="number" fieldPath="training.audio_loss_balance_eps" value={$projectConfig?.training?.audio_loss_balance_eps ?? 0.05} oninput={(e) => updateTraining('audio_loss_balance_eps', Number(e.target.value))} step="0.01" tooltip="Minimum denominator" />
					</div>
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField type="number" fieldPath="training.audio_loss_balance_min" value={$projectConfig?.training?.audio_loss_balance_min ?? 0.05} oninput={(e) => updateTraining('audio_loss_balance_min', Number(e.target.value))} step="0.01" tooltip="Minimum audio weight" />
						<FormField type="number" fieldPath="training.audio_loss_balance_max" value={$projectConfig?.training?.audio_loss_balance_max ?? 4.0} oninput={(e) => updateTraining('audio_loss_balance_max', Number(e.target.value))} step="0.5" tooltip="Maximum audio weight" />
					</div>
					{/if}
					{#if ($projectConfig?.training?.audio_loss_balance_mode || 'none') === 'ema_mag'}
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField type="number" fieldPath="training.audio_loss_balance_target_ratio" value={$projectConfig?.training?.audio_loss_balance_target_ratio ?? 0.33} oninput={(e) => updateTraining('audio_loss_balance_target_ratio', Number(e.target.value))} step="0.05" tooltip="Target audio/video loss ratio" />
						<FormField type="number" fieldPath="training.audio_loss_balance_ema_decay" value={$projectConfig?.training?.audio_loss_balance_ema_decay ?? 0.99} oninput={(e) => updateTraining('audio_loss_balance_ema_decay', Number(e.target.value))} step="0.005" tooltip="EMA decay for loss magnitude tracking" />
					</div>
					{/if}
					{#if ($projectConfig?.training?.audio_loss_balance_mode || 'none') === 'ogm_ge'}
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField type="number" fieldPath="training.ogm_ge_noise_std" value={$projectConfig?.training?.ogm_ge_noise_std ?? 0.0} oninput={(e) => updateTraining('ogm_ge_noise_std', Number(e.target.value))} step="0.01" min={0} tooltip="Gaussian noise standard deviation for OGM-GE." />
						<div></div>
					</div>
					{/if}
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Audio Options</div>
					<div class="grid grid-cols-3 gap-x-4 gap-y-1 mb-2">
						<FormToggle fieldPath="training.independent_audio_timestep" checked={$projectConfig?.training?.independent_audio_timestep ?? false} onchange={(e) => updateTraining('independent_audio_timestep', e.target.checked)} tooltip="Independent timesteps for audio noising" />
						<FormToggle fieldPath="training.audio_silence_regularizer" checked={$projectConfig?.training?.audio_silence_regularizer ?? false} onchange={(e) => updateTraining('audio_silence_regularizer', e.target.checked)} tooltip="Synthetic silence for missing audio" />
						<FormToggle fieldPath="training.audio_dop" checked={$projectConfig?.training?.audio_dop ?? false} onchange={(e) => updateTraining('audio_dop', e.target.checked)} tooltip="Preserve base model audio predictions" />
					</div>
					<div class="grid grid-cols-2 gap-2">
						<FormField type="number" fieldPath="training.audio_silence_regularizer_weight" value={$projectConfig?.training?.audio_silence_regularizer_weight ?? 1.0} oninput={(e) => updateTraining('audio_silence_regularizer_weight', Number(e.target.value))} step="0.1" disabled={!$projectConfig?.training?.audio_silence_regularizer} tooltip="Weight for silence regularizer loss" />
						<FormField type="number" fieldPath="training.audio_dop_multiplier" value={$projectConfig?.training?.audio_dop_multiplier ?? 0.5} oninput={(e) => updateTraining('audio_dop_multiplier', Number(e.target.value))} step="0.1" disabled={!$projectConfig?.training?.audio_dop} tooltip="Audio DOP loss multiplier" />
					</div>
					<div class="mt-2">
						<FormField fieldPath="training.audio_dop_args" value={$projectConfig?.training?.audio_dop_args || ''} oninput={(e) => updateTraining('audio_dop_args', e.target.value)} placeholder="multiplier=0.5" disabled={!$projectConfig?.training?.audio_dop} tooltip="Additional values passed after --audio_dop_args." />
					</div>
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Audio Supervision</div>
					<FormSelect fieldPath="training.audio_supervision_mode" value={$projectConfig?.training?.audio_supervision_mode || 'off'} onchange={(e) => updateTraining('audio_supervision_mode', e.target.value)} options={[{value: 'off', label: 'Off'}, {value: 'warn', label: 'Warn'}, {value: 'error', label: 'Error'}]} tooltip="Monitor AV audio supervision quality" />
					{#if ($projectConfig?.training?.audio_supervision_mode || 'off') !== 'off'}
					<div class="grid grid-cols-3 gap-2 mt-2">
						<FormField type="number" fieldPath="training.audio_supervision_warmup_steps" value={$projectConfig?.training?.audio_supervision_warmup_steps ?? 50} oninput={(e) => updateTraining('audio_supervision_warmup_steps', Number(e.target.value))} min={0} tooltip="Warmup steps" />
						<FormField type="number" fieldPath="training.audio_supervision_check_interval" value={$projectConfig?.training?.audio_supervision_check_interval ?? 50} oninput={(e) => updateTraining('audio_supervision_check_interval', Number(e.target.value))} min={1} tooltip="Check interval" />
						<FormField type="number" fieldPath="training.audio_supervision_min_ratio" value={$projectConfig?.training?.audio_supervision_min_ratio ?? 0.9} oninput={(e) => updateTraining('audio_supervision_min_ratio', Number(e.target.value))} step="0.05" min={0} max={1} tooltip="Minimum supervised ratio" />
					</div>
					{/if}
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Audio Buckets & Batch Sampling</div>
					<div class="grid grid-cols-3 gap-2 mb-2">
						<FormSelect fieldPath="training.audio_bucket_strategy" value={$projectConfig?.training?.audio_bucket_strategy || ''} options={[{value:'',label:'Default'},{value:'pad',label:'Pad'},{value:'truncate',label:'Truncate'}]} onchange={(e) => updateTraining('audio_bucket_strategy', e.target.value || null)} tooltip="Audio bucket strategy (pad or truncate)" />
						<FormField type="number" fieldPath="training.audio_bucket_interval" value={$projectConfig?.training?.audio_bucket_interval ?? ''} oninput={(e) => updateTraining('audio_bucket_interval', e.target.value ? Number(e.target.value) : null)} placeholder="Auto" step="0.1" tooltip="Audio bucket duration interval" />
						<FormField type="number" fieldPath="training.audio_only_sequence_resolution" value={$projectConfig?.training?.audio_only_sequence_resolution ?? 64} oninput={(e) => updateTraining('audio_only_sequence_resolution', Number(e.target.value))} min={1} tooltip="Sequence resolution for audio-only mode" />
					</div>
					<div class="grid grid-cols-2 gap-2">
						<FormField type="number" fieldPath="training.min_audio_batches_per_accum" value={$projectConfig?.training?.min_audio_batches_per_accum ?? 0} oninput={(e) => updateTraining('min_audio_batches_per_accum', Number(e.target.value))} min={0} tooltip="Min audio batches per accumulation (0=disabled)" />
						<FormField type="number" fieldPath="training.audio_batch_probability" value={$projectConfig?.training?.audio_batch_probability ?? ''} oninput={(e) => updateTraining('audio_batch_probability', e.target.value ? Number(e.target.value) : null)} placeholder="Random" step="0.1" min={0} max={1} tooltip="Audio batch selection probability" />
					</div>
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="text-[11px] font-semibold mb-2" style="color: var(--text-primary);">Cross-Token Sync & Modality Freeze</div>
					<div class="grid grid-cols-2 gap-2 mb-2">
						<FormField type="number" fieldPath="training.cts_lambda_video_driven" value={$projectConfig?.training?.cts_lambda_video_driven ?? 0.0} oninput={(e) => updateTraining('cts_lambda_video_driven', Number(e.target.value))} step="0.01" min={0} tooltip="Cross-token sync weight driven by video tokens." />
						<FormField type="number" fieldPath="training.cts_lambda_audio_driven" value={$projectConfig?.training?.cts_lambda_audio_driven ?? 0.0} oninput={(e) => updateTraining('cts_lambda_audio_driven', Number(e.target.value))} step="0.01" min={0} tooltip="Cross-token sync weight driven by audio tokens." />
					</div>
					<div class="grid grid-cols-4 gap-2">
						<FormField type="number" fieldPath="training.modality_freeze_check_interval" value={$projectConfig?.training?.modality_freeze_check_interval ?? 0} oninput={(e) => updateTraining('modality_freeze_check_interval', Number(e.target.value))} min={0} tooltip="0 disables automatic modality freezing." />
						<FormField type="number" fieldPath="training.modality_freeze_ratio_threshold" value={$projectConfig?.training?.modality_freeze_ratio_threshold ?? 0.5} oninput={(e) => updateTraining('modality_freeze_ratio_threshold', Number(e.target.value))} step="0.05" min={0} tooltip="Video/audio loss ratio threshold for freezing." />
						<FormField type="number" fieldPath="training.modality_freeze_warmup_steps" value={$projectConfig?.training?.modality_freeze_warmup_steps ?? 100} oninput={(e) => updateTraining('modality_freeze_warmup_steps', Number(e.target.value))} min={0} tooltip="Warmup steps before freeze decisions are allowed." />
						<FormField type="number" fieldPath="training.modality_freeze_ema_decay" value={$projectConfig?.training?.modality_freeze_ema_decay ?? 0.99} oninput={(e) => updateTraining('modality_freeze_ema_decay', Number(e.target.value))} step="0.005" min={0} max={1} tooltip="EMA decay for modality-freeze loss tracking." />
					</div>
				</div>
			</div>
		</div>
		{/if}

		<!-- Advanced Timestep -->
		<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); position: relative; overflow: hidden;">
			<div style="position: absolute; top: 0; left: 0; right: 0; height: 2px; background: var(--accent); opacity: 0.5;"></div>

			<div class="p-5 pb-0">
				<div class="flex items-center gap-3 mb-2">
					<div class="w-8 h-8 flex items-center justify-center flex-shrink-0" style="background: var(--accent-muted); border-radius: var(--radius-sm);">
						<svg class="w-4 h-4" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
					</div>
					<div>
						<div class="text-[13px] font-semibold" style="color: var(--text-primary);">Advanced Timestep</div>
						<div class="text-[11px]" style="color: var(--text-muted);">Shifted logit-normal sigma sampler and timestep bucketing</div>
					</div>
				</div>
			</div>

			<div class="p-5 pt-2 space-y-2">
				<div class="grid grid-cols-3 gap-2">
					<FormSelect fieldPath="training.shifted_logit_mode" value={$projectConfig?.training?.shifted_logit_mode || ''} options={[{value:'',label:'Auto'},{value:'legacy',label:'Legacy'},{value:'stretched',label:'Stretched'}]} onchange={(e) => updateTraining('shifted_logit_mode', e.target.value || null)} tooltip="legacy: historical behavior, stretched: percentile stretch behavior" />
					<FormField type="number" fieldPath="training.shifted_logit_eps" value={$projectConfig?.training?.shifted_logit_eps ?? 0.001} oninput={(e) => updateTraining('shifted_logit_eps', Number(e.target.value))} step="0.001" tooltip="Numerical epsilon for stretched mode" />
					<FormField type="number" fieldPath="training.shifted_logit_uniform_prob" value={$projectConfig?.training?.shifted_logit_uniform_prob ?? 0.1} oninput={(e) => updateTraining('shifted_logit_uniform_prob', Number(e.target.value))} step="0.05" min={0} max={1} tooltip="Uniform fallback probability" />
				</div>
				<div class="grid grid-cols-2 gap-2">
					<div class="flex items-end pb-0.5">
						<FormToggle fieldPath="training.preserve_distribution_shape" checked={$projectConfig?.training?.preserve_distribution_shape ?? false} onchange={(e) => updateTraining('preserve_distribution_shape', e.target.checked)} tooltip="Use rejection sampling for min/max timestep" />
					</div>
					<FormField type="number" fieldPath="training.num_timestep_buckets" value={$projectConfig?.training?.num_timestep_buckets ?? ''} oninput={(e) => updateTraining('num_timestep_buckets', e.target.value ? Number(e.target.value) : null)} placeholder="Off" min={2} tooltip="Stratified timestep sampling buckets" />
				</div>
				<div class="grid grid-cols-3 gap-2">
					<div class="flex items-end pb-0.5">
						<FormToggle fieldPath="training.shifted_logit_clamp_auto_shift" checked={$projectConfig?.training?.shifted_logit_clamp_auto_shift ?? false} onchange={(e) => updateTraining('shifted_logit_clamp_auto_shift', e.target.checked)} tooltip="Clamp auto-computed shifted-logit shifts to the min/max shift bounds." />
					</div>
					<FormField type="number" fieldPath="training.shifted_logit_min_shift" value={$projectConfig?.training?.shifted_logit_min_shift ?? 0.95} oninput={(e) => updateTraining('shifted_logit_min_shift', Number(e.target.value))} step="0.01" tooltip="Lower clamp bound for auto-computed shifted-logit shifts." />
					<FormField type="number" fieldPath="training.shifted_logit_max_shift" value={$projectConfig?.training?.shifted_logit_max_shift ?? 2.05} oninput={(e) => updateTraining('shifted_logit_max_shift', Number(e.target.value))} step="0.01" tooltip="Upper clamp bound for auto-computed shifted-logit shifts." />
				</div>
			</div>
		</div>

		<!-- Preservation & Regularization -->
		<div style="background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); position: relative; overflow: hidden;">
			<div style="position: absolute; top: 0; left: 0; right: 0; height: 2px; background: var(--accent); opacity: 0.5;"></div>

			<div class="p-5 pb-0">
				<div class="flex items-center gap-3 mb-2">
					<div class="w-8 h-8 flex items-center justify-center flex-shrink-0" style="background: var(--accent-muted); border-radius: var(--radius-sm);">
						<svg class="w-4 h-4" style="color: var(--accent);" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/></svg>
					</div>
					<div>
						<div class="text-[13px] font-semibold" style="color: var(--text-primary);">Preservation & Regularization</div>
						<div class="text-[11px]" style="color: var(--text-muted);">Techniques to prevent catastrophic forgetting and maintain model quality</div>
					</div>
				</div>
			</div>

			<div class="p-5 space-y-4">
				<!-- Blank Preservation -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-1">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">Blank Preservation</span>
						<FormToggle fieldPath="training.blank_preservation" checked={$projectConfig?.training?.blank_preservation ?? false} onchange={(e) => updateTraining('blank_preservation', e.target.checked)} />
					</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">
						Regularizes by training on blank (empty) prompts alongside real data, preserving the model's base generation capabilities.
					</p>
					<FormField type="number" fieldPath="training.blank_preservation_multiplier" value={$projectConfig?.training?.blank_preservation_multiplier ?? 1.0} oninput={(e) => updateTraining('blank_preservation_multiplier', Number(e.target.value))} step="0.1" min={0} tooltip="Loss weight for blank preservation (default 1.0)" />
					<div class="mt-2">
						<FormField fieldPath="training.blank_preservation_args" value={$projectConfig?.training?.blank_preservation_args || ''} oninput={(e) => updateTraining('blank_preservation_args', e.target.value)} placeholder="multiplier=1.0" tooltip="Additional values passed after --blank_preservation_args." />
					</div>
				</div>



				<!-- DOP -->
				{#if $projectConfig?.training?.model_type !== 'minimax_h3'}
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-1">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">DOP (Differential Output Preservation)</span>
						<FormToggle fieldPath="training.dop" checked={$projectConfig?.training?.dop ?? false} onchange={(e) => updateTraining('dop', e.target.checked)} />
					</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">
						Preserves the model's output distribution for a specified class by penalizing deviations from the original model during training.
					</p>
					<div class="grid grid-cols-2 gap-2">
						<FormField fieldPath="training.dop_class" value={$projectConfig?.training?.dop_class || ''} oninput={(e) => updateTraining('dop_class', e.target.value)} placeholder="woman" tooltip="Target class prompt for output preservation" />
						<FormField type="number" fieldPath="training.dop_multiplier" value={$projectConfig?.training?.dop_multiplier ?? 1.0} oninput={(e) => updateTraining('dop_multiplier', Number(e.target.value))} step="0.1" min={0} tooltip="Loss weight for DOP (default 1.0)" />
					</div>
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormSelect fieldPath="training.dop_mode" value={$projectConfig?.training?.dop_mode || 'fixed'} onchange={(e) => updateTraining('dop_mode', e.target.value)} options={[{value:'fixed',label:'Fixed prompt'}, {value:'caption_replace',label:'Caption replacement'}]} tooltip="Use fixed class prompts or replace trigger tokens in each training caption." />
						<FormSelect fieldPath="training.dop_loss_type" value={$projectConfig?.training?.dop_loss_type || 'mse'} onchange={(e) => updateTraining('dop_loss_type', e.target.value)} options={[{value:'mse',label:'MSE'}, {value:'relative_mse',label:'Relative MSE'}, {value:'relative_huber',label:'Relative Huber'}]} tooltip="Relative losses normalize drift by the frozen prediction energy." />
					</div>
					{#if ($projectConfig?.training?.dop_mode || 'fixed') === 'caption_replace'}
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField fieldPath="training.dop_trigger" value={$projectConfig?.training?.dop_trigger || ''} oninput={(e) => updateTraining('dop_trigger', e.target.value)} placeholder="sks" tooltip="Single trigger token replaced by the class prompt." />
						<FormField fieldPath="training.dop_replacements" value={$projectConfig?.training?.dop_replacements || ''} oninput={(e) => updateTraining('dop_replacements', e.target.value)} placeholder="sks=>woman;sksdog=>dog" tooltip="Multi-concept trigger mappings. Use class1|class2 for variants." />
					</div>
					{/if}
					<div class="mt-2">
						<FormField fieldPath="training.dop_prompt_bank" value={$projectConfig?.training?.dop_prompt_bank || ''} oninput={(e) => updateTraining('dop_prompt_bank', e.target.value)} placeholder="person;woman outdoors" tooltip="Additional preservation prompts separated by semicolons." />
					</div>
					<div class="grid grid-cols-3 gap-2 mt-2">
						<FormField type="number" fieldPath="training.dop_huber_delta" value={$projectConfig?.training?.dop_huber_delta ?? 1.0} oninput={(e) => updateTraining('dop_huber_delta', Number(e.target.value))} step="0.1" min={0.000001} tooltip="Huber transition point." />
						<FormField type="number" fieldPath="training.dop_relative_eps" value={$projectConfig?.training?.dop_relative_eps ?? 0.000001} oninput={(e) => updateTraining('dop_relative_eps', Number(e.target.value))} step="0.000001" min={0.000000001} tooltip="Relative-loss denominator floor." />
						<FormField type="number" fieldPath="training.dop_temporal_weight" value={$projectConfig?.training?.dop_temporal_weight ?? 0.0} oninput={(e) => updateTraining('dop_temporal_weight', Number(e.target.value))} step="0.1" min={0} tooltip="Weight on frame-to-frame output-delta preservation." />
					</div>
					<div class="grid grid-cols-2 gap-2 mt-2">
						<FormField type="number" fieldPath="training.dop_inside_weight" value={$projectConfig?.training?.dop_inside_weight ?? 1.0} oninput={(e) => updateTraining('dop_inside_weight', Number(e.target.value))} step="0.1" min={0} tooltip="DOP weight inside the dataset loss mask." />
						<FormField type="number" fieldPath="training.dop_outside_weight" value={$projectConfig?.training?.dop_outside_weight ?? 1.0} oninput={(e) => updateTraining('dop_outside_weight', Number(e.target.value))} step="0.1" min={0} tooltip="DOP weight outside the dataset loss mask." />
					</div>
					<div class="grid grid-cols-4 gap-2 mt-2">
						<FormField type="number" fieldPath="training.dop_timestep_bins" value={$projectConfig?.training?.dop_timestep_bins ?? 0} oninput={(e) => updateTraining('dop_timestep_bins', Number(e.target.value))} step="1" min={0} tooltip="Number of deterministic sigma strata; zero reuses training timesteps." />
						<FormField type="number" fieldPath="training.dop_timestep_min" value={$projectConfig?.training?.dop_timestep_min ?? 0.0} oninput={(e) => updateTraining('dop_timestep_min', Number(e.target.value))} step="0.05" min={0} max={1} tooltip="Minimum DOP sigma." />
						<FormField type="number" fieldPath="training.dop_timestep_max" value={$projectConfig?.training?.dop_timestep_max ?? 1.0} oninput={(e) => updateTraining('dop_timestep_max', Number(e.target.value))} step="0.05" min={0} max={1} tooltip="Maximum DOP sigma." />
						<FormSelect fieldPath="training.dop_timestep_weight" value={$projectConfig?.training?.dop_timestep_weight || 'none'} onchange={(e) => updateTraining('dop_timestep_weight', e.target.value)} options={[{value:'none',label:'No weighting'}, {value:'snr',label:'SNR'}, {value:'inverse_snr',label:'Inverse SNR'}, {value:'mid',label:'Mid-sigma'}]} tooltip="Optional timestep-dependent loss weighting." />
					</div>
					<div class="grid grid-cols-3 gap-2 mt-2">
						<FormField type="number" fieldPath="training.dop_adaptive_target" value={$projectConfig?.training?.dop_adaptive_target ?? 0.0} oninput={(e) => updateTraining('dop_adaptive_target', Number(e.target.value))} step="0.001" min={0} tooltip="Target relative drift; zero disables adaptive strength." />
						<FormField type="number" fieldPath="training.dop_adaptive_ema" value={$projectConfig?.training?.dop_adaptive_ema ?? 0.95} oninput={(e) => updateTraining('dop_adaptive_ema', Number(e.target.value))} step="0.01" min={0} max={0.9999} tooltip="Drift EMA decay." />
						<FormField type="number" fieldPath="training.dop_adaptive_rate" value={$projectConfig?.training?.dop_adaptive_rate ?? 0.1} oninput={(e) => updateTraining('dop_adaptive_rate', Number(e.target.value))} step="0.01" min={0} tooltip="Adaptive multiplier response rate." />
					</div>
					<div class="grid grid-cols-3 gap-2 mt-2">
						<FormField type="number" fieldPath="training.dop_adaptive_min" value={$projectConfig?.training?.dop_adaptive_min ?? 0.0} oninput={(e) => updateTraining('dop_adaptive_min', Number(e.target.value))} step="0.1" min={0} tooltip="Minimum adaptive multiplier." />
						<FormField type="number" fieldPath="training.dop_adaptive_max" value={$projectConfig?.training?.dop_adaptive_max ?? 100.0} oninput={(e) => updateTraining('dop_adaptive_max', Number(e.target.value))} step="1" min={0} tooltip="Maximum adaptive multiplier." />
						<FormField type="number" fieldPath="training.dop_adaptive_warmup" value={$projectConfig?.training?.dop_adaptive_warmup ?? 0} oninput={(e) => updateTraining('dop_adaptive_warmup', Number(e.target.value))} step="1" min={0} tooltip="Steps before adaptive updates begin." />
					</div>
					<div class="grid grid-cols-4 gap-2 mt-2">
						<FormField type="number" fieldPath="training.dop_microbatch" value={$projectConfig?.training?.dop_microbatch ?? 0} oninput={(e) => updateTraining('dop_microbatch', Number(e.target.value))} step="1" min={0} tooltip="Preservation microbatch size; zero batches all conditions." />
						<FormField type="number" fieldPath="training.dop_anchor_size" value={$projectConfig?.training?.dop_anchor_size ?? 0} oninput={(e) => updateTraining('dop_anchor_size', Number(e.target.value))} step="1" min={0} tooltip="Number of exact input/output tuples retained for replay." />
						<FormField type="number" fieldPath="training.dop_anchor_interval" value={$projectConfig?.training?.dop_anchor_interval ?? 0} oninput={(e) => updateTraining('dop_anchor_interval', Number(e.target.value))} step="1" min={0} tooltip="Replay one cached teacher output every N steps." />
						<FormField type="number" fieldPath="training.dop_anchor_weight" value={$projectConfig?.training?.dop_anchor_weight ?? 1.0} oninput={(e) => updateTraining('dop_anchor_weight', Number(e.target.value))} step="0.1" min={0} tooltip="Anchor replay loss weight." />
					</div>
					<div class="grid grid-cols-2 gap-2 mt-2">
						<PathInput fieldPath="training.dop_anchor_path" value={$projectConfig?.training?.dop_anchor_path || ''} oninput={(e) => updateTraining('dop_anchor_path', e.target.value)} showFiles tooltip="Optional persistent deterministic teacher-output bank." />
						<FormToggle fieldPath="training.dop_strict_cache" checked={$projectConfig?.training?.dop_strict_cache ?? true} onchange={(e) => updateTraining('dop_strict_cache', e.target.checked)} tooltip="Reject prompt or text-encoder cache mismatches." />
					</div>
					<div class="mt-2">
						<FormField fieldPath="training.dop_args" value={$projectConfig?.training?.dop_args || ''} oninput={(e) => updateTraining('dop_args', e.target.value)} placeholder="class=person multiplier=1.0" tooltip="Additional values passed after --dop_args." />
					</div>
				</div>
				{/if}

				<!-- Prior Divergence -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-1">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">Prior Divergence</span>
						<FormToggle fieldPath="training.prior_divergence" checked={$projectConfig?.training?.prior_divergence ?? false} onchange={(e) => updateTraining('prior_divergence', e.target.checked)} />
					</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">
						KL-divergence regularization that penalizes the trained model from diverging too far from the original pretrained model weights.
					</p>
					<FormField type="number" fieldPath="training.prior_divergence_multiplier" value={$projectConfig?.training?.prior_divergence_multiplier ?? 0.1} oninput={(e) => updateTraining('prior_divergence_multiplier', Number(e.target.value))} step="0.01" min={0} tooltip="KL-divergence regularization strength (default 0.1)" />
					<div class="mt-2">
						<FormField fieldPath="training.prior_divergence_args" value={$projectConfig?.training?.prior_divergence_args || ''} oninput={(e) => updateTraining('prior_divergence_args', e.target.value)} placeholder="multiplier=0.1" tooltip="Additional values passed after --prior_divergence_args." />
					</div>
				</div>

				<!-- Precaching options -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-1">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">Precached Preservation</span>
						<FormToggle fieldPath="training.use_precached_preservation" checked={$projectConfig?.training?.use_precached_preservation ?? false} onchange={(e) => updateTraining('use_precached_preservation', e.target.checked)} />
					</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">
						Use pre-cached text encoder outputs for preservation prompts (must be cached during the caching step).
					</p>
					<PathInput fieldPath="training.preservation_prompts_cache" value={$projectConfig?.training?.preservation_prompts_cache || ''} oninput={(e) => updateTraining('preservation_prompts_cache', e.target.value)} showFiles tooltip="Directory with cached preservation embeddings" />
				</div>

				<!-- TARP / DCR -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-1">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">TARP (Temporal Aligned RoPE Partitioning)</span>
						<FormToggle fieldPath="training.tarp" checked={$projectConfig?.training?.tarp ?? false} onchange={(e) => updateTraining('tarp', e.target.checked)} />
					</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">
						Windowed cross-attention masks restricting each video frame to temporally nearby audio tokens. Requires AV mode. arXiv:2603.18600.
					</p>
					<FormField type="number" fieldPath="training.tarp_window_multiplier" value={$projectConfig?.training?.tarp_window_multiplier ?? 3} oninput={(e) => updateTraining('tarp_window_multiplier', Number(e.target.value))} step="1" min={1} tooltip="Window size = multiplier * (audio_tokens_per_frame). Default 3." />
					<div class="mt-2">
						<FormField fieldPath="training.tarp_args" value={$projectConfig?.training?.tarp_args || ''} oninput={(e) => updateTraining('tarp_args', e.target.value)} placeholder="window_multiplier=3" tooltip="Additional values passed after --tarp_args." />
					</div>
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-1">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">DCR (Dynamic Context Routing)</span>
						<FormToggle fieldPath="training.dcr" checked={$projectConfig?.training?.dcr ?? false} onchange={(e) => updateTraining('dcr', e.target.checked)} />
					</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">
						Per-sample gradient detachment in cross-attention for mixed audio/video batches. Detaches absent-audio and clean-reference streams. Requires AV mode. arXiv:2603.18600.
					</p>
					<FormToggle fieldPath="training.dcr_reference_detach" checked={$projectConfig?.training?.dcr_reference_detach ?? true} onchange={(e) => updateTraining('dcr_reference_detach', e.target.checked)} tooltip="Detach gradients when sigma=0 (clean reference conditioning)" />
					<div class="mt-2">
						<FormField fieldPath="training.dcr_args" value={$projectConfig?.training?.dcr_args || ''} oninput={(e) => updateTraining('dcr_args', e.target.value)} placeholder="reference_detach=false" tooltip="Additional values passed after --dcr_args." />
					</div>
				</div>

				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-1">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">AV Attention Loss</span>
						<FormToggle fieldPath="training.av_attention_loss_weighting" checked={$projectConfig?.training?.av_attention_loss_weighting ?? false} onchange={(e) => updateTraining('av_attention_loss_weighting', e.target.checked)} />
					</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">
						Uses A2V/V2A attention concentration to upweight selected denoising loss tokens. Requires AV mode.
					</p>
					<div class="grid grid-cols-2 gap-2">
						<FormField type="number" fieldPath="training.av_attention_loss_max" value={$projectConfig?.training?.av_attention_loss_max ?? 1.5} oninput={(e) => updateTraining('av_attention_loss_max', Number(e.target.value))} step="0.05" min={1} disabled={!$projectConfig?.training?.av_attention_loss_weighting} tooltip="Maximum token loss multiplier. Default 1.5." />
						<FormField type="number" fieldPath="training.av_attention_loss_warmup_steps" value={$projectConfig?.training?.av_attention_loss_warmup_steps ?? 400} oninput={(e) => updateTraining('av_attention_loss_warmup_steps', Number(e.target.value))} step="50" min={0} disabled={!$projectConfig?.training?.av_attention_loss_weighting} tooltip="Steps before reaching the maximum multiplier." />
					</div>
				</div>

				<!-- Audio Quality Metrics -->
				<div class="p-3" style="background: var(--bg-elevated); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
					<div class="flex items-center justify-between mb-1">
						<span class="text-[12px] font-semibold" style="color: var(--text-primary);">Audio Quality Metrics</span>
						<FormToggle fieldPath="training.audio_metrics" checked={$projectConfig?.training?.audio_metrics ?? false} onchange={(e) => updateTraining('audio_metrics', e.target.checked)} />
					</div>
					<p class="text-[11px] leading-relaxed mb-2" style="color: var(--text-muted);">
						Latent-space metrics (FD, temporal coherence, AV sync) run every step at ~0 cost. Mel-space and embedding-space metrics are opt-in.
					</p>
					<div class="grid grid-cols-5 gap-x-4 gap-y-1 mb-2">
						<FormToggle fieldPath="training.audio_metrics_mel_metrics" checked={$projectConfig?.training?.audio_metrics_mel_metrics ?? false} onchange={(e) => updateTraining('audio_metrics_mel_metrics', e.target.checked)} disabled={!$projectConfig?.training?.audio_metrics} tooltip="Spectral convergence, MCD, log-spectral distance (periodic, requires VAE decode)" />
						<FormToggle fieldPath="training.audio_metrics_clap_similarity" checked={$projectConfig?.training?.audio_metrics_clap_similarity ?? false} onchange={(e) => updateTraining('audio_metrics_clap_similarity', e.target.checked)} disabled={!$projectConfig?.training?.audio_metrics} tooltip="CLAP audio-text cosine similarity at sampling time" />
						<FormToggle fieldPath="training.audio_metrics_clap_fad" checked={$projectConfig?.training?.audio_metrics_clap_fad ?? false} onchange={(e) => updateTraining('audio_metrics_clap_fad', e.target.checked)} disabled={!$projectConfig?.training?.audio_metrics} tooltip="Dataset-level FAD-CLAP with full-rank covariance safeguards" />
						<FormToggle fieldPath="training.audio_metrics_av_onset_alignment" checked={$projectConfig?.training?.audio_metrics_av_onset_alignment ?? false} onchange={(e) => updateTraining('audio_metrics_av_onset_alignment', e.target.checked)} disabled={!$projectConfig?.training?.audio_metrics} tooltip="Correlation between audio onsets and decoded-video motion at sampling time" />
						<FormToggle fieldPath="training.audio_metrics_av_desync" checked={$projectConfig?.training?.audio_metrics_av_desync ?? false} onchange={(e) => updateTraining('audio_metrics_av_desync', e.target.checked)} disabled={!$projectConfig?.training?.audio_metrics} tooltip="Synchformer mean absolute AV offset and derived sync score" />
					</div>
					<div class="grid grid-cols-3 gap-2">
						<FormField type="number" fieldPath="training.audio_metrics_mel_compute_every" value={$projectConfig?.training?.audio_metrics_mel_compute_every ?? 100} oninput={(e) => updateTraining('audio_metrics_mel_compute_every', Number(e.target.value))} step="10" min={1} disabled={!$projectConfig?.training?.audio_metrics_mel_metrics} tooltip="Compute mel metrics every N steps" />
						<FormField type="number" fieldPath="training.audio_metrics_clap_fad_min_samples" value={$projectConfig?.training?.audio_metrics_clap_fad_min_samples ?? 513} oninput={(e) => updateTraining('audio_metrics_clap_fad_min_samples', Number(e.target.value))} step="1" min={2} disabled={!$projectConfig?.training?.audio_metrics_clap_fad} tooltip="Minimum paired samples. Runtime also requires embedding dimension + 1 and full covariance rank." />
						<FormField type="number" fieldPath="training.audio_metrics_av_desync_max_length_s" value={$projectConfig?.training?.audio_metrics_av_desync_max_length_s ?? 8} oninput={(e) => updateTraining('audio_metrics_av_desync_max_length_s', Number(e.target.value))} step="0.5" min={0.5} disabled={!$projectConfig?.training?.audio_metrics_av_desync} tooltip="Maximum seconds scored by Synchformer per sample." />
					</div>
					<div class="grid grid-cols-2 gap-2 mt-2">
						<PathInput fieldPath="training.audio_metrics_av_desync_checkpoint" value={$projectConfig?.training?.audio_metrics_av_desync_checkpoint || ''} oninput={(e) => updateTraining('audio_metrics_av_desync_checkpoint', e.target.value)} showFiles disabled={!$projectConfig?.training?.audio_metrics_av_desync} tooltip="Synchformer state-dict checkpoint used only for validation." />
						<FormSelect fieldPath="training.audio_metrics_av_desync_device" value={$projectConfig?.training?.audio_metrics_av_desync_device ?? 'cpu'} options={['cpu', 'cuda', 'auto']} onchange={(e) => updateTraining('audio_metrics_av_desync_device', e.target.value)} disabled={!$projectConfig?.training?.audio_metrics_av_desync} tooltip="CPU is safest for VRAM; CUDA is faster when memory permits." />
					</div>
					<div class="mt-2">
						<FormField fieldPath="training.audio_metrics_args" value={$projectConfig?.training?.audio_metrics_args || ''} oninput={(e) => updateTraining('audio_metrics_args', e.target.value)} placeholder="key=value ..." tooltip="Additional values passed after --audio_metrics_args." />
					</div>
				</div>
			</div>
		</div>
		{/if}
	</div>
{/if}
