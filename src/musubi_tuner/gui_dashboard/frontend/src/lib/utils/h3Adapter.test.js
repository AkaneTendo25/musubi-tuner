import test from 'node:test';
import assert from 'node:assert/strict';
import { adapterOptions, editAdapter } from './h3Adapter.js';

test('adapter changes preserve unrelated quoted options and remove incompatible arguments', () => {
	const keep = 'include_patterns="a b"';
	const raw = keep + ' nora=forward sds=True loraplus_lr_ratio=2 init=bimi';
	const lokr = editAdapter(raw, 'algo', 'lokr');
	assert.equal(lokr, keep + ' algo=lokr');
	const loha = editAdapter(lokr + ' fraction=4', 'algo', 'loha');
	assert.equal(loha, keep + ' algo=loha');
	assert.equal(editAdapter(loha, 'algo', 'lora'), keep);
});

test('manual options round trip without duplicate values', () => {
	assert.equal(adapterOptions('"algo=LoKr" factor=4').algo, 'lokr');
	assert.equal(editAdapter('fraction=2 factor=4', 'factor', '8'), 'factor=8');
	assert.equal(editAdapter('nora=init nora=forward', 'nora', 'off'), '');
	assert.equal(editAdapter('', 'loraplus_lr_ratio', '0'), 'loraplus_lr_ratio=0');
	assert.equal(editAdapter('sds=True', 'sds', ''), '');
});

test('preserves escaped quotes and refuses to rewrite incomplete manual arguments', () => {
	const raw = String.raw`pattern="a \"b\" c"`;
	assert.equal(editAdapter(raw, 'algo', 'loha'), raw + ' algo=loha');
	const incomplete = 'nora=forward "pattern=two words';
	assert.equal(adapterOptions(incomplete).invalid, true);
	assert.equal(editAdapter(incomplete, 'algo', 'lokr'), incomplete);
});
