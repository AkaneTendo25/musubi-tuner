import test from 'node:test';
import assert from 'node:assert/strict';
import { adapterRows, editMultiplier, pixelBudget } from './h3Inference.js';

test('legacy scalar applies only to the first quoted adapter', () => {
	const rows = adapterRows('"C:\\my models\\a.safetensors" b.pt \'c d.pt\'', 0);
	assert.deepEqual(rows.map(row => row.name), ['a.safetensors', 'b.pt', 'c d.pt']);
	assert.deepEqual(editMultiplier(rows, 1, '0.25'), [0, 0.25, 1]);
});

test('non-breaking spaces stay inside unquoted adapter paths', () => {
	assert.deepEqual(adapterRows('my\u00a0adapter.pt\tsecond.pt', [0, 0.5]), [
		{ name: 'my\u00a0adapter.pt', multiplier: 0 },
		{ name: 'second.pt', multiplier: 0.5 }
	]);
});

test('array edits preserve positions and single adapter edits return a scalar', () => {
	const rows = adapterRows('a b c', [0.2, 0]);
	assert.deepEqual(editMultiplier(rows, 2, '-1'), [0.2, 0, -1]);
	assert.equal(editMultiplier(adapterRows('a', [0.2]), 0, '0'), 0);
	assert.equal(editMultiplier(adapterRows('', null), 0, ''), 1);
});

test('empty, uncapped and custom pixel budgets stay distinct', () => {
	assert.equal(pixelBudget(''), null);
	assert.equal(pixelBudget('0'), 0);
	assert.equal(pixelBudget('12345'), 12345);
});
