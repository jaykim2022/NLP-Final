import pandas as pd

d = pd.read_parquet('data/problems.parquet')
out = []
for fmt in ('default', 'commas', 'spaced'):
    for s in (0, 1, 2):
        p = pd.read_parquet(f'runs/160m_{fmt}_s{s}/preds.parquet')
        p = p[(p.split == 'test') & (p.eval_fmt == fmt)].merge(d, on='pid')
        p['fmt'], p['seed'] = fmt, s
        out.append(p)
x = pd.concat(out)
x['mis'] = x.mis_default.clip(upper=4)
t = x.groupby(['fmt', 'seed', 'mis']).correct.mean().groupby(['fmt', 'mis']).mean().unstack(0)
print(t.round(3))
x['L'] = x[['len_a', 'len_b']].max(axis=1)
print(x.groupby(['fmt', 'L']).correct.mean().unstack(0).round(3))