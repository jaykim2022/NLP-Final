import sys, pandas as pd
run = sys.argv[1]
p = pd.read_parquet(f'runs/{run}/preds.parquet')
d = pd.read_parquet('data/problems.parquet')
x = p[(p.split == 'test') & (p.eval_fmt == 'default')].merge(d, on='pid')
x['L'] = x[['len_a', 'len_b']].max(axis=1)
print('overall test:', round(x.correct.mean(), 3))
print(x.groupby('L').correct.agg(['mean', 'size']).round(3))
x['mis'] = x.mis_default.clip(upper=4)
print(x.groupby('mis').correct.agg(['mean', 'size']).round(3))
print(x.groupby(['L', 'mis']).correct.mean().unstack().round(2))