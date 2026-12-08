import random
import pandas as pd
from transformers import AutoTokenizer
from common import *


def sample_pair(rng, lo=1, hi=8):
    la, lb = rng.randint(lo, hi), rng.randint(lo, hi)

    def rnd(l):
        ds = [rng.randint(0, 9) for _ in range(l)]
        if l > 1 and ds[0] == 0:
            ds[0] = rng.randint(1, 9)
        return ds

    A, B = rnd(la), rnd(lb)                      # most-significant digit first
    if rng.random() < 0.5:                       # carry-boosted: make digit sums >= 9
        q = rng.choice([0.4, 0.6, 0.8, 0.95])
        ra, rb = A[::-1], B[::-1]
        for i in range(min(la, lb)):
            if rng.random() < q:
                rb[i] = rng.randint(9 - ra[i], 9)
        B = rb[::-1]
        if lb > 1 and B[0] == 0:
            B[0] = rng.randint(1, 9)
    return int(''.join(map(str, A))), int(''.join(map(str, B)))


def build_pool(n, lo, hi, seed):
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < n:
        a, b = sample_pair(rng, lo, hi)
        key = (min(a, b), max(a, b))             # unordered pair => no commutative leakage
        if key in seen:
            continue
        seen.add(key); out.append((a, b))
    return out


def make_dataset(out=f'{DATA_DIR}/problems.parquet', n_train=200_000, n_dev=5_000, n_test=10_000, n_len=5_000):
    pool = build_pool(n_train + n_dev + n_test, 1, 8, seed=0)
    lg = build_pool(n_len, 9, 10, seed=1)
    pairs = pool + lg
    df = pd.DataFrame({'a': [p[0] for p in pairs], 'b': [p[1] for p in pairs],
                       'split': ['train'] * n_train + ['dev'] * n_dev + ['test'] * n_test + ['lengen'] * n_len})
    df['sum'] = df.a + df.b
    df['len_a'] = df.a.astype(str).str.len()
    df['len_b'] = df.b.astype(str).str.len()
    cs = [carry_stats(a, b) for a, b in zip(df.a, df.b)]
    df['carry_count'] = [c[0] for c in cs]
    df['longest_chain'] = [c[1] for c in cs]
    tok = AutoTokenizer.from_pretrained(MODELS['160m'])
    for f in FORMATS:
        df[f'mis_{f}'] = misalignment_scores(tok, df.a.tolist(), df.b.tolist(), f)
    df.insert(0, 'pid', range(len(df)))
    df.to_parquet(out)
    return df


def report(df):
    tr = df[df.split == 'train']
    print(df.groupby('split').size(), '\n')
    print('mis_default distribution:\n', df.mis_default.value_counts().sort_index(), '\n')
    print('fraction nonzero mis_commas:', (df.mis_commas > 0).mean(), '| mis_spaced:', (df.mis_spaced > 0).mean())
    g = tr.groupby(['len_a', 'len_b', 'carry_count']).mis_default.agg(['size', 'nunique'])
    g = g[g['size'] >= 30]
    print(f"groups (n>=30): {len(g)}, fraction with >1 distinct misalignment: {(g['nunique'] > 1).mean():.2f}")
    print('corr(mis_default, len_a+len_b):', round(tr.mis_default.corr(tr.len_a + tr.len_b), 3))