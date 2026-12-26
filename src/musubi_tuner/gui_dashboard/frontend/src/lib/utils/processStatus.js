export const trainingTypes = ['training', 'full_finetune', 'slider_training', 'rl_train'];

export function trainingActive(statuses) {
	return trainingTypes.some(type => ['running', 'stopping', 'finished'].includes(statuses[type]?.state));
}

export function activeProcessStatus(statuses) {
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
		['rl_train', 'RL train'],
		['rl_cache_rollouts', 'RL rollouts'],
	];
	for (const [type, label] of order) {
		const status = statuses[type];
		if (status?.state === 'running' || status?.state === 'stopping') return { label, state: status.state };
	}
	for (const [type, label] of order) {
		const status = statuses[type];
		if (status?.state === 'error') return { label, state: 'error' };
	}
	return { label: 'Idle', state: 'idle' };
}
