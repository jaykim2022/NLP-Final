import pandas as pd

d = pd.read_parquet('data/problems.parquet')
rows = []
for fmt in ('default', 'commas', 'spaced'):
    for s in (0, 1, 2):
        p = pd.read_parquet(f'runs/160m_{fmt}_s{s}/preds.parquet')
        p = p[(p.split == 'test') & (p.eval_fmt == fmt)][['pid', 'correct']].copy()
        p['fmt'], p['seed'] = fmt, s
        rows.append(p)
x = pd.concat(rows).merge(d, on='pid')
x['err'] = 1 - x.correct.astype(int)
x['L'] = x[['len_a', 'len_b']].max(axis=1)
x['mis'] = x.mis_default.clip(upper=4)

print('ERROR RATE by default-format misalignment (mean, sd over seeds)')
t = x.groupby(['fmt', 'seed', 'mis']).err.mean().reset_index()
print(t.groupby(['fmt', 'mis']).err.agg(['mean', 'std']).unstack(0).round(4))

print('\nERROR RATE by length L x mis (length held fixed); n = problems x 3 seeds')
e = x.groupby(['fmt', 'L', 'mis']).err.mean().unstack(0)
e['default-commas'] = e['default'] - e['commas']
n = x[x.fmt == 'default'].groupby(['L', 'mis']).size().rename('n')
print(e[['default', 'commas', 'spaced', 'default-commas']].join(n).round(3))

print('\nPAIRED per problem (same seed index, same test problems)')
w = x.pivot_table(index=['seed', 'pid'], columns='fmt', values='err')
for f in ('commas', 'spaced'):
    a = int(((w['default'] == 1) & (w[f] == 0)).sum()); b = int(((w['default'] == 0) & (w[f] == 1)).sum())
    print(f'default wrong & {f} right: {a} | default right & {f} wrong: {b}')