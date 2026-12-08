import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import DATA_DIR

df = pd.read_parquet(f'{DATA_DIR}/problems.parquet')
tr = df[df.split == 'train']

def explained(cols, min_n=5):
    """Share of mis_default variance explained by cell means over `cols` (cells with n >= min_n)."""
    g = tr.groupby(cols).mis_default
    d = tr[g.transform('size') >= min_n]
    cm = d.groupby(cols).mis_default.transform('mean')
    return 1 - ((d.mis_default - cm) ** 2).sum() / ((d.mis_default - d.mis_default.mean()) ** 2).sum(), len(d)

for cols in (['len_a', 'len_b'], ['len_a', 'len_b', 'carry_count'],
             ['len_a', 'len_b', 'carry_count', 'longest_chain']):
    r2, n = explained(cols)
    print(f'R2 of mis_default from {cols}: {r2:.3f}  (n={n})')

print('\nmean mis by format:', df[['mis_default', 'mis_commas', 'mis_spaced']].mean().round(3).to_dict())
print('mechanical zeros (min len == 1):', round((np.minimum(df.len_a, df.len_b) == 1).mean(), 3))
d = df.mis_commas - df.mis_default
print(f'commas vs default: better {(d < 0).mean():.3f} | same {(d == 0).mean():.3f} | worse {(d > 0).mean():.3f}')
print('\nmean mis_default by (len_a, len_b) pair, test split:')
print(df[df.split == 'test'].pivot_table(index='len_a', columns='len_b', values='mis_default', aggfunc='mean').round(2))