// Mirror the builder's non-POSIX shlex tokens, including quoted Windows paths.
export function adapterRows(weights, multipliers) {
	const paths = weights?.match(/"[^"]*"|'[^']*'|[^ \t\r\n]+/g) ?? [];
	const values = Array.isArray(multipliers) ? multipliers : [multipliers];
	return (paths.length ? paths : ['']).map((path, index) => ({
		name: path.replace(/^(["'])(.*)\1$/, '$2').split(/[\\/]/).pop(),
		multiplier: values[index] ?? 1
	}));
}

export function editMultiplier(rows, index, input) {
	const values = rows.map(row => row.multiplier);
	values[index] = input === '' ? 1 : Number(input);
	return values.length === 1 ? values[0] : values;
}

export function pixelBudget(input) {
	return input === '' ? null : Number(input);
}
