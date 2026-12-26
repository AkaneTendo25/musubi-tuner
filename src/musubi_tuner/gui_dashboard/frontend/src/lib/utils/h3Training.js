import { configValuesEqual } from '../stores/project.js';
import { isAtLeast } from '../stores/uiMode.js';

export function isH3Project(config) {
	return [config?.training, config?.caching].some(section => section?.model_type === 'minimax_h3');
}

export function blockedRoute(path, loaded, isH3) {
	return loaded && isH3 && ['/tools', '/training/conditioning'].includes(path.replace(/\/$/, ''));
}

export function presetDiff(config, defaults, patch) {
	const changes = [];
	for (const [section, values] of Object.entries(patch)) {
		for (const [key, next] of Object.entries(values)) {
			const base = defaults?.[section]?.[key];
			const old = config?.[section]?.[key];
			if (!configValuesEqual(old, next)) {
				changes.push({ path: section + '.' + key, old, next,
					edited: old !== undefined && !configValuesEqual(old, base) });
			}
		}
	}
	return changes;
}

export function applyPreset(config, patch) {
	const next = { ...config };
	for (const [section, values] of Object.entries(patch)) {
		next[section] = { ...config[section], ...values };
	}
	return next;
}

export function hiddenOverrides(flags, mode, training, defaults) {
	const counts = { advanced: 0, research: 0 };
	for (const { surface, tier, field } of flags) {
		if (surface !== 'training' || isAtLeast(mode, tier) || !(tier in counts)) continue;
		if (training[field] !== undefined && defaults?.[field] !== undefined &&
			!configValuesEqual(training[field], defaults[field])) counts[tier]++;
	}
	return counts;
}

export function hasDataset(config) {
	return Boolean(config?.training?.dataset_config?.trim() || config?.dataset?.datasets?.length);
}
