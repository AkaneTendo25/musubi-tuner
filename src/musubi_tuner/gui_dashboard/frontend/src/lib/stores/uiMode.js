import { derived, writable } from 'svelte/store';

export const UI_MODES = ['basic', 'advanced', 'research'];

const stored = typeof localStorage !== 'undefined' ? localStorage.getItem('uiMode') : null;
export function normalizeMode(value) {
	return UI_MODES.includes(value) ? value : 'basic';
}

export function isAtLeast(mode, tier) {
	return UI_MODES.includes(tier) && UI_MODES.indexOf(normalizeMode(mode)) >= UI_MODES.indexOf(tier);
}

export const uiMode = writable(normalizeMode(stored));
export const advancedMode = derived(uiMode, ($uiMode) => isAtLeast($uiMode, 'advanced'));

uiMode.subscribe((value) => {
	if (typeof localStorage !== 'undefined') {
		localStorage.setItem('uiMode', value);
	}
});

export function setUiMode(value) {
	if (UI_MODES.includes(value)) {
		uiMode.set(value);
	}
}

export function toggleUiMode() {
	uiMode.update((value) => UI_MODES[(UI_MODES.indexOf(value) + 1) % UI_MODES.length]);
}
