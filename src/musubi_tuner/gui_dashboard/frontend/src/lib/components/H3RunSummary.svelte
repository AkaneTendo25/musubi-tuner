<script>
	import { tick } from 'svelte';
	import { projectConfig, projectDefaults, h3Metadata, saveProjectDebounced, formatDefaultValue } from '$lib/stores/project.js';
	import { uiMode, setUiMode, isAtLeast } from '$lib/stores/uiMode.js';
	import { presetDiff, applyPreset, hiddenOverrides, hasDataset } from '$lib/utils/h3Training.js';
	import { estimateTraining } from '$lib/utils/vramEstimate.js';

	let { validation, searching = $bindable(false) } = $props();
	let t = $derived($projectConfig.training);
	let method = $derived(t.h3_training_type);
	let memory = $derived(estimateTraining($projectConfig));
	let overrides = $derived(hiddenOverrides($h3Metadata?.flags ?? [], $uiMode, t, $projectDefaults.training));
	let pending = $state(null);
	let applied = $state('');
	let changes = $derived(pending ? presetDiff($projectConfig, $projectDefaults, pending.patch) : []);
	let datasetIssue = $derived(validation.errors?.some(issue => issue.page === 'dataset' || issue.field === 'training.dataset_config'));

	function choose(preset) {
		applied = '';
		pending = preset;
		if (!changes.some(change => change.edited)) apply();
	}

	function apply() {
		projectConfig.update(config => applyPreset(config, pending.patch));
		saveProjectDebounced();
		applied = pending.label;
		pending = null;
	}

	let query = $state('');
	let matches = $state.raw([]);
	let sections = $state.raw([]);


	async function search() {
		const term = query.trim().toLowerCase().replace(/^--/, '').replaceAll('_', ' ');
		searching = !!term;
		await tick();
		matches = term ? Array.from(document.querySelectorAll('main .form-group-card [aria-label]'))
			.filter(el => el.matches('input,select,textarea') &&
				(el.getAttribute('aria-label') + ' ' + (el.dataset.field || '')).toLowerCase().replaceAll('_', ' ').includes(term)) : [];
	}

	function jump(el) {
		el.focus({ preventScroll: true });
		el.closest('label')?.scrollIntoView({ block: 'center' });
		if (el.tagName === 'BUTTON') el.scrollIntoView({ block: 'start' });
	}

	$effect(() => {
		const mode = $uiMode;
		void method;
		query = '';
		searching = false;
		matches = [];
		if (mode !== 'basic') tick().then(() => {
			sections = Array.from(document.querySelectorAll('main .form-group-card > button'));
		});
	});
</script>

<section aria-label="Run summary">
	<div class="row">
		<strong>Run summary</strong>
		<a href="/dataset">Dataset · {datasetIssue ? 'Check errors' : hasDataset($projectConfig) ? 'Configured' : 'Add dataset'}</a>
		<span>Est. VRAM {memory ? memory.total.toFixed(1) + ' GB' : 'unavailable'}</span>
		<span>{t.h3_training_mode || 'fl2va'} · {t.h3_training_type || 'lora'}</span>
		{#if (t.h3_training_type || 'lora') === 'lora'}<span>Rank {t.network_dim ?? 32}</span>{/if}
		<span>{t.max_train_epochs ? t.max_train_epochs + ' epochs' : (t.max_train_steps ?? 1600) + ' steps'}</span>
		{#each ['advanced', 'research'] as tier}
			{#if !isAtLeast($uiMode, tier)}
				<button onclick={() => setUiMode(tier)}>{tier === 'advanced' ? 'Advanced' : 'Research'} overrides: {overrides[tier]} →</button>
			{/if}
		{/each}
	</div>
	{#if validation.errors?.length}
		<a href="#validation" style="color:var(--danger)">{validation.errors.length} errors · {validation.errors[0].message}</a>
	{/if}
	<div class="row">
		{#each $h3Metadata?.presets ?? [] as preset}
			<button data-tooltip={preset.description} onclick={() => choose(preset)}>
				{preset.label}{preset.target_surface === 'full_finetune' ? ' · Full Finetune' : ''}
			</button>
		{/each}
		<a href="/training/full-finetune">Open Full Finetune →</a>
	</div>
	{#if pending}
		<strong>{pending.label}</strong> · {pending.description}
		<ul class="max-h-44 overflow-auto font-mono my-2">
			{#each changes as change}
				<li class:edited={change.edited}>{change.path}: {formatDefaultValue(change.old)} → {formatDefaultValue(change.next)}</li>
			{/each}
		</ul>
		<button onclick={apply}>Apply preset</button>
		<button onclick={() => pending = null}>Cancel</button>
	{:else if applied}
		<p role="status">{applied} applied. Check cache compatibility before training.</p>
	{/if}
	{#if $uiMode !== 'basic'}
		<div class="row">
			<input type="search" aria-label="Search parameters" placeholder="Search parameters or CLI flags" bind:value={query} oninput={() => tick().then(search)} />
			<select aria-label="Jump to section" onchange={e => {
				jump(sections[e.target.value]);
				e.target.value = '';
			}}>
				<option value="" disabled selected>Jump to section</option>
				{#each sections as section, i}<option value={i}>{section.textContent.trim()}</option>{/each}
			</select>
			{#if $uiMode === 'research'}<a href="/training/techniques">Additional objectives →</a>{/if}
		</div>
		{#if searching}
			<div class="row max-h-40 overflow-auto">
				{#each matches as el}
					<button onclick={() => jump(el)}>{el.getAttribute('aria-label')}</button>
				{:else}
					No matching fields in this mode.
				{/each}
			</div>
		{/if}
	{/if}
</section>

<style>
	section { padding: 14px 16px; background: var(--bg-surface); border: 1px solid var(--border); border-radius: var(--radius-md); color: var(--text-secondary); font-size: 13px; overflow-wrap: anywhere; }
	.row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; }
	.row + .row, p { margin-top: 10px; }
	strong { color: var(--text-primary); font-size: 15px; }
	button, input, select { background: var(--bg-elevated); color: var(--text-primary); padding: 7px 10px; border: 1px solid var(--border); border-radius: var(--radius-sm); max-width: 100%; }
	input { flex: 1 1 240px; min-width: 0; }
	button:hover { border-color: var(--accent); }
	a, .edited { color: var(--accent); }
</style>
