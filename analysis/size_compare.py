import pandas as pd
import h1_regression as h1
import h1_real as hr

d = pd.read_parquet('data/problems.parquet')


def errs(run, fmt):
    p = pd.read_parquet(f'runs/{run}/preds.parquet')
    p = p[(p.split == 'test') & (p.eval_fmt == fmt)][['pid', 'correct']].merge(d, on='pid')
    p['err'] = 1 - p.correct.astype(int)
    p['mis'] = p.mis_default.clip(upper=4)
    p['L'] = p[['len_a', 'len_b']].max(axis=1)
    return p


rows = {}
for size, seeds in (('160m', (0, 1, 2)), ('410m', (0,))):
    x = pd.concat([errs(f'{size}_default_s{s}', 'default') for s in seeds])
    rows[size] = (x.groupby('mis').err.mean(), x.groupby('L').err.mean(), x.err.mean())

print('default error rate by mis_default:')
print(pd.DataFrame({k: v[0] for k, v in rows.items()}).round(4))
print('\ndefault error rate by max length:')
print(pd.DataFrame({k: v[1] for k, v in rows.items()}).round(4))
print('\noverall default error:', {k: round(float(v[2]), 4) for k, v in rows.items()})

d4 = hr.prep(h1.load_real('410m_default_s0'))
print(f'\nH1 on 410m default seed 0 (n={len(d4)}, accuracy {d4.y.mean():.3f})')
hr.show('main', hr.lr_row(d4, hr.MAIN))