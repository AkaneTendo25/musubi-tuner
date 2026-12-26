<script>
	import { isH3Project } from '$lib/utils/h3Training.js';
	import { page } from '$app/state';
	import { projectConfig, projectLoaded } from '$lib/stores/project.js';
	import { processStatuses } from '$lib/stores/processes.js';
	import { getConditioningIssues } from '$lib/utils/conditioningStatus.js';
	import { estimateLatentCaching, estimateTextCaching, estimateTraining } from '$lib/utils/vramEstimate.js';
	import { onMount, onDestroy } from 'svelte';

	let systemInfo = $state(null);
	let _sysInfoTimer = null;

	let gpu = $derived(systemInfo?.gpus?.[0]);
	let gpuName = $derived(gpu ? gpu.name.replace('NVIDIA ', '').replace('GeForce ', '') : '');
	let vramTotal = $derived(gpu?.vram_total_mb ? gpu.vram_total_mb / 1024 : 24);
	let vramUsed = $derived(gpu ? gpu.vram_used_mb / 1024 : null);
	let vramPercent = $derived(percentOf(vramUsed, vramTotal));
	let gpuLoadPercent = $derived(clampPercent(gpu?.utilization ?? vramPercent));
	let ramPercent = $derived(clampPercent(systemInfo?.ram?.percent));
	let diskUsedPercent = $derived(clampPercent(systemInfo?.disk?.percent));
	let cpuPercent = $derived(clampPercent(systemInfo?.cpu?.utilization));
	let { currentPageTitle } = $props();
	let conditioningIssues = $derived(getConditioningIssues($projectConfig));
	let hasConditioningIssue = $derived(conditioningIssues.errors.length > 0 || conditioningIssues.warnings.length > 0);
	let conditioningIssueTitle = $derived(conditioningIssues.all.map((issue) => issue.msg).join('\n'));
	let monitorConfigHref = $derived.by(() => {
		const training = $processStatuses.training || { state: 'idle' };
		const full = $processStatuses.full_finetune || { state: 'idle' };
		if (full.state === 'running' || full.state === 'stopping' || full.state === 'finished' || full.state === 'error') return '/training/full-finetune';
		return '/training';
	});

	let latentCachingVram = $derived(estimateLatentCaching($projectConfig));
	let textCachingVram = $derived(estimateTextCaching($projectConfig));
	let trainingVram = $derived(estimateTraining($projectConfig));
	let cachingVram = $derived.by(() => {
		const estimates = [
			latentCachingVram ? { ...latentCachingVram, mode: 'Latents' } : null,
			textCachingVram ? { ...textCachingVram, mode: 'Text' } : null,
		].filter(Boolean);
		if (!estimates.length) return null;
		return estimates.reduce((largest, current) => Number(current.total || 0) > Number(largest.total || 0) ? current : largest, estimates[0]);
	});

	let peak = $derived(Math.max(cachingVram?.total || 0, trainingVram?.total || 0));
	let excess = $derived(peak - vramTotal);
	let memoryPanel = $state();

	let activeProcess = $derived.by(() => {
		const order = [
			['training', 'Training'],
			['full_finetune', 'Fine-tune'],
			['cache_latents', 'Cache latents'],
			['cache_text', 'Cache text'],
			['cache_dino', 'Cache DINO'],
			['inference', 'Inference'],
			['remote_stage_launcher', 'Remote stage'],
			['remote_stage_server', 'Remote server'],
			['slider_training', 'Slider'],
		];
		for (const [type, label] of order) {
			const status = $processStatuses[type];
			if (status?.state === 'running' || status?.state === 'stopping') return { label, state: status.state };
		}
		for (const [type, label] of order) {
			const status = $processStatuses[type];
			if (status?.state === 'error') return { label, state: 'error' };
		}
		return { label: 'Idle', state: 'idle' };
	});

	function processColor(state) {
		if (state === 'running') return 'var(--success)';
		if (state === 'stopping') return 'var(--warning)';
		if (state === 'error') return 'var(--danger)';
		return 'var(--text-muted)';
	}

	function clampPercent(value) {
		const numeric = Number(value);
		if (!Number.isFinite(numeric)) return null;
		return Math.max(0, Math.min(100, numeric));
	}

	function percentOf(used, total) {
		const usedValue = Number(used);
		const totalValue = Number(total);
		if (!Number.isFinite(usedValue) || !Number.isFinite(totalValue) || totalValue <= 0) return null;
		return clampPercent((usedValue / totalValue) * 100);
	}

	function meterColor(percent) {
		if (percent == null) return 'var(--text-muted)';
		if (percent >= 90) return 'var(--danger)';
		if (percent >= 70) return 'var(--warning)';
		if (percent >= 35) return 'var(--accent)';
		return 'var(--success)';
	}

	function meterStyle(percent) {
		const value = clampPercent(percent) ?? 0;
		const color = meterColor(value);
		return `background: ${value > 0 ? color : 'var(--border)'};`;
	}

	function meterText(percent) {
		return percent == null ? '--%' : `${Math.round(percent)}%`;
	}

	async function refreshSystemInfo() {
		try {
			const res = await fetch('/api/system/info');
			if (res.ok) systemInfo = await res.json();
		} catch {}
	}

	onMount(async () => {
		await refreshSystemInfo();
		_sysInfoTimer = setInterval(refreshSystemInfo, 3000);
	});

	onDestroy(() => {
		if (_sysInfoTimer) clearInterval(_sysInfoTimer);
	});
</script>

<header class="flex flex-1 min-w-0 items-center gap-2 sm:gap-3 px-2 sm:px-4 h-12">
	<strong class="min-w-0 truncate">{currentPageTitle}</strong>
	{#if hasConditioningIssue && !isH3Project($projectConfig)}
		<a href="/training/conditioning" title={conditioningIssueTitle} aria-label="Conditioning recipe needs attention">⚠</a>
	{/if}
	{#if page.url.pathname === '/training/dashboard'}
		<a class="hidden sm:inline" href={monitorConfigHref}>Config</a>
	{/if}
	<span class="flex gap-1.5 items-center">
		<span class="size-2 rounded-full" style:background={processColor(activeProcess.state)}></span>
		{activeProcess.label}
	</span>
	{#if $projectLoaded && peak}
		<button class:warning={excess > 0} popovertarget="memory-info">
			{excess > 0 ? '⚠ ' : ''}<span class="hidden sm:inline">Est. </span>VRAM
			<span class="hidden sm:inline">{excess > 0 ? '+' + excess.toFixed(1) : peak.toFixed(1)} GB ▾</span>
		</button>
		<div id="memory-info" popover="auto" bind:this={memoryPanel}>
			<strong>Estimated VRAM</strong>
			<p>Cache · {cachingVram ? cachingVram.total.toFixed(1) + ' GB (' + cachingVram.mode + ')' : 'Unavailable'}</p>
			<p>Training · {trainingVram ? trainingVram.total.toFixed(1) + ' GB' : 'Unavailable'}</p>
			<p>Limit · {vramTotal.toFixed(1)} GB · {gpu?.vram_total_mb ? gpuName : 'Fallback estimate, GPU unknown'}</p>
			<a href={cachingVram?.total > (trainingVram?.total || 0) ? '/caching' : '/training'} onclick={() => memoryPanel.hidePopover()}>Review memory settings →</a>
		</div>
	{/if}
	<div class="ml-auto"></div>
	{#if systemInfo}
		<div class="hidden 2xl:flex items-center gap-2">{@render telemetry()}</div>
		<button class="2xl:hidden" aria-label="System" popovertarget="system-info">
			<span class="hidden sm:inline">System ▾</span><span class="sm:hidden">⋯</span>
		</button>
		<div id="system-info" popover="auto">
			<strong>System</strong>
			<div class="flex flex-col gap-2 mt-2">{@render telemetry()}</div>
		</div>
	{/if}
</header>

{#snippet telemetry()}
	{#if systemInfo}
		{#if gpu}
			<span class="min-w-0 inline-flex items-center gap-1" title={`GPU load ${meterText(gpuLoadPercent)} · VRAM ${meterText(vramPercent)}`}>
				<span class="status-meter" style={meterStyle(vramPercent)} aria-hidden="true"><span></span></span>
				<span><span style="color: var(--text-muted);">GPU</span> {gpuName} {vramUsed.toFixed(1)}/{vramTotal.toFixed(0)}G</span>
			</span>
		{/if}
		{#if systemInfo.ram}
			<span class="flex-shrink-0 inline-flex items-center gap-1" title={`RAM used ${meterText(ramPercent)}`}>
				<span class="status-meter" style={meterStyle(ramPercent)} aria-hidden="true"><span></span></span>
				<span><span style="color: var(--text-muted);">RAM</span> {systemInfo.ram.used_gb}/{systemInfo.ram.total_gb}G</span>
			</span>
		{/if}
		{#if systemInfo.disk}
			<span class="flex-shrink-0 inline-flex items-center gap-1" title={`Disk used ${meterText(diskUsedPercent)}`}>
				<span class="status-meter" style={meterStyle(diskUsedPercent)} aria-hidden="true"><span></span></span>
				<span><span style="color: var(--text-muted);">Disk</span> {systemInfo.disk.free_gb}G free</span>
			</span>
		{/if}
		{#if systemInfo.cpu}
			<span class="flex-shrink-0 inline-flex items-center gap-1" title={`CPU load ${meterText(cpuPercent)}`}>
				<span class="status-meter" style={meterStyle(cpuPercent)} aria-hidden="true"><span></span></span>
				<span><span style="color: var(--text-muted);">CPU</span> {systemInfo.cpu.cores}c</span>
			</span>
		{/if}
		{#if systemInfo.python}
			<span class="flex-shrink-0"><span style="color: var(--text-muted);">Python</span> {systemInfo.python}</span>
		{/if}
	{/if}
{/snippet}

<style>
	header {
		background: var(--bg-base);
		border-bottom: 1px solid var(--border-subtle);
		font-size: 13px;
		color: var(--text-secondary);
	}
	strong { color: var(--text-primary); }
	button, [popover] {
		background: var(--bg-surface);
		color: var(--text-primary);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		padding: 6px 10px;
		white-space: nowrap;
	}
	.warning { background: var(--warning-muted); color: var(--warning); }
	[popover] {
		inset: 50px 12px auto auto;
		margin: 0;
		padding: 16px;
		line-height: 1.8;
		box-shadow: var(--shadow-lg);
		max-width: calc(100vw - 24px);
		white-space: normal;
	}
	a { color: var(--accent); }

	.status-meter {
		width: 10px;
		height: 10px;
		display: inline-flex;
		align-items: center;
		justify-content: center;
		flex: 0 0 auto;
		border-radius: 999px;
	}

	.status-meter > span {
		width: 5px;
		height: 5px;
		border-radius: 999px;
		background: var(--bg-surface);
	}
</style>
