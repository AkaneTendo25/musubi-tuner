import test from 'node:test';
import assert from 'node:assert/strict';
import { get } from 'svelte/store';
import { isAtLeast, normalizeMode, setUiMode, uiMode, UI_MODES } from '../stores/uiMode.js';
import { projectConfig } from '../stores/project.js';
import { blockedRoute, isH3Project, applyPreset, presetDiff, hiddenOverrides } from './h3Training.js';

const defaults = { training: { network_dim: 32, blocks_to_swap: 0, extra_args: '' }, caching: { h3_task: 'fl2va' } };
const config = { ...defaults, training: { network_dim: 8, blocks_to_swap: 20, extra_args: '--debug' } };
const patch = { training: { network_dim: 16, blocks_to_swap: 20 }, caching: { h3_task: 'ref2va_omni' } };

test('valid stored modes survive migration and unknown values fall back to basic', () => {
	assert.deepEqual(UI_MODES, ['basic', 'advanced', 'research']);
	for (const mode of UI_MODES) assert.equal(normalizeMode(mode), mode);
	for (const mode of [undefined, null, '', 'expert']) assert.equal(normalizeMode(mode), 'basic');
	assert.ok(isAtLeast('research', 'advanced'));
	assert.ok(!isAtLeast('basic', 'advanced'));
	assert.ok(!isAtLeast('advanced', 'research'));
});

test('tier changes preserve the entire project', () => {
	projectConfig.set(config);
	for (const mode of [...UI_MODES, 'advanced', 'basic']) {
		setUiMode(mode);
		assert.equal(get(uiMode), mode);
		assert.equal(get(projectConfig), config);
	}
});

test('preview distinguishes user edits, unchanged values and cache defaults', () => {
	assert.deepEqual(presetDiff(config, defaults, patch), [
		{ path: 'training.network_dim', old: 8, next: 16, edited: true },
		{ path: 'caching.h3_task', old: 'fl2va', next: 'ref2va_omni', edited: false }
	]);
	assert.ok(!presetDiff(defaults, defaults, patch).some(change => change.edited));
});

test('preset application preserves unrelated fields and targets dense settings separately', () => {
	const result = applyPreset(config, patch);
	assert.equal(result.training.extra_args, '--debug');
	assert.equal(result.caching.h3_task, 'ref2va_omni');
	assert.equal(config.training.network_dim, 8);
	assert.deepEqual(presetDiff(result, defaults, patch), []);
	const dense = applyPreset(config, { h3_full_finetune: { blocks_to_swap: 3 } });
	assert.equal(dense.training, config.training);
	assert.equal(dense.h3_full_finetune.blocks_to_swap, 3);
});

test('counts only hidden training overrides', () => {
	const flags = ['network_dim', 'blocks_to_swap', 'extra_args'].map((field, i) =>
		({ field, surface: 'training', tier: UI_MODES[i] }));
	flags.push({ field: 'extra_args', surface: 'inference', tier: 'research' });
	const count = mode => hiddenOverrides(flags, mode, config.training, defaults.training);
	assert.deepEqual(count('basic'), { advanced: 1, research: 1 });
	assert.deepEqual(count('advanced'), { advanced: 0, research: 1 });
	assert.deepEqual(count('research'), { advanced: 0, research: 0 });
	assert.deepEqual(hiddenOverrides(flags, 'basic', defaults.training, defaults.training), count('research'));
});

test('only two LTX routes are blocked for loaded H3 projects', () => {
	assert.ok(isH3Project({ caching: { model_type: 'minimax_h3' } }));
	assert.ok(!isH3Project({ training: { model_type: 'ltx2' } }));
	for (const path of ['/tools', '/training/conditioning/']) {
		assert.ok(blockedRoute(path, true, true));
		assert.ok(!blockedRoute(path, false, true));
		assert.ok(!blockedRoute(path, true, false));
	}
	for (const path of ['/training/full-finetune', '/training/rl', '/samples', '/settings']) {
		assert.ok(!blockedRoute(path, true, true));
		assert.ok(!blockedRoute(path, false, false));
	}
});
