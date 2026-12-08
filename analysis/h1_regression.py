import os, sys, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import log_loss
from patsy import dmatrix
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import DATA_DIR, RUNS_DIR

BASE = 'C(len_a) + C(len_b) + carry_count + longest_chain'
FULL = BASE + ' + mis_default'


def load_real(run_id, split='test', eval_fmt='default'):
    df = pd.read_parquet(f'{DATA_DIR}/problems.parquet')
    pr = pd.read_parquet(f'{RUNS_DIR}/{run_id}/preds.parquet')
    pr = pr[(pr.split == split) & (pr.eval_fmt == eval_fmt)][['pid', 'correct']]
    d = df.merge(pr, on='pid')
    d['y'] = d.correct.astype(int)
    return d


def load_fake(effect=0.0, seed=0):
    """Fake labels: failure depends on lengths and carries; `effect` adds a true misalignment penalty."""
    rng = np.random.RandomState(seed)
    d = pd.read_parquet(f'{DATA_DIR}/problems.parquet')
    d = d[d.split == 'test'].copy()
    logit = 3.0 - 0.25 * (d.len_a + d.len_b) - 0.15 * d.carry_count - effect * d.mis_default
    d['y'] = (rng.rand(len(d)) < 1 / (1 + np.exp(-logit))).astype(int)
    return d


def lr_test(d):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m0 = smf.glm(f'y ~ {BASE}', d, family=sm.families.Binomial()).fit()
        m1 = smf.glm(f'y ~ {FULL}', d, family=sm.families.Binomial()).fit()
    stat = 2 * (m1.llf - m0.llf)
    return dict(coef_mis=m1.params['mis_default'], se=m1.bse['mis_default'],
                odds_ratio=float(np.exp(m1.params['mis_default'])), LR=stat, p=float(chi2.sf(stat, 1)))


def heldout_logloss(d, k=5, seed=0, reg=100.0):
    res = {'base': [], 'full': []}
    for name, f in (('base', BASE), ('full', FULL)):
        X = np.asarray(dmatrix(f, d, return_type='dataframe').drop(columns='Intercept'))
        for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
            clf = LogisticRegression(C=reg, max_iter=2000).fit(X[tr], d.y.values[tr])
            res[name].append(log_loss(d.y.values[te], clf.predict_proba(X[te])[:, 1], labels=[0, 1]))
    return {k_: float(np.mean(v)) for k_, v in res.items()}


def run(d, label):
    print(f'== {label} (n={len(d)}, accuracy={d.y.mean():.3f})')
    print('LR test:', {k: round(v, 4) for k, v in lr_test(d).items()})
    print('CV log loss:', {k: round(v, 5) for k, v in heldout_logloss(d).items()})


if __name__ == '__main__':
    run(load_fake(effect=0.0), 'FAKE, no misalignment effect (expect p large, log loss ~equal)')
    run(load_fake(effect=0.4), 'FAKE, true misalignment effect (expect small p, full < base)')
    # Real use, once a run finishes:
    # run(load_real('160m_default_s0'), '160m default seed 0')