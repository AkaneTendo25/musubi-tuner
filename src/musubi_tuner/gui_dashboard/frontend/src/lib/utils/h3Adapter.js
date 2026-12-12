// Keep network_args as the single source of truth for saved projects and manual edits.
function entries(raw) {
	// Only change complete arguments. Preserve escapes and quoted text verbatim.
	const tokens = (raw || '').match(/(?:\\[\s\S]|[^\s"'\\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')+|["'\\]/g) || [];
	if (tokens.some(token => ['"', "'", '\\'].includes(token))) return null;
	return tokens.map(token => {
		const bare = token.replace(/^(["'])(.*)\1$/, '$2');
		const i = bare.indexOf('=');
		return { token, key: i < 0 ? '' : bare.slice(0, i), value: bare.slice(i + 1).replace(/^(["'])(.*)\1$/, '$2') };
	});
}

export function adapterOptions(raw) {
	const parsed = entries(raw);
	if (!parsed) return { invalid: true };
	const options = Object.fromEntries(parsed.map(({ key, value }) => [key, value]));
	options.algo = (options.algo || 'lora').toLowerCase();
	return options;
}

export function editAdapter(raw, key, value) {
	const remove = new Set([key]);
	if (key === 'factor') remove.add('fraction');
	if (key === 'algo') {
		if (value !== 'lokr') {
			remove.add('factor');
			remove.add('fraction');
		}
		if (value !== 'lora') {
			for (const name of ['nora', 'init', 'loraplus_lr_ratio', 'sds', 'rank_dropout', 'module_dropout']) remove.add(name);
		}
	}
	const parsed = entries(raw);
	if (!parsed) return raw;
	const kept = parsed.filter(item => !remove.has(item.key)).map(item => item.token);
	if (value !== '' && !(key === 'algo' && value === 'lora') && !(key === 'nora' && value === 'off')) {
		kept.push(key + '=' + value);
	}
	return kept.join(' ');
}
