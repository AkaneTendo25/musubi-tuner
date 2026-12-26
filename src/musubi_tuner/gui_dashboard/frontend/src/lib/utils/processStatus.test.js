import test from 'node:test';
import assert from 'node:assert/strict';
import { activeProcessStatus, trainingActive } from './processStatus.js';

test('RL and slider activity takes priority over stale errors', () => {
	for (const [type, label] of [['rl_train', 'RL train'], ['rl_cache_rollouts', 'RL rollouts'], ['slider_training', 'Slider']]) {
		for (const state of ['running', 'stopping']) {
			const statuses = { training: { state: 'error' }, [type]: { state } };
			assert.deepEqual(activeProcessStatus(statuses), { label, state });
			assert.equal(trainingActive(statuses), type !== 'rl_cache_rollouts');
		}
	}
	assert.equal(trainingActive({ full_finetune: { state: 'finished' } }), true);
	assert.equal(activeProcessStatus({}).state, 'idle');
});
