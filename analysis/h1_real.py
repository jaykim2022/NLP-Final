import warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import log_loss
from patsy import dmatrix
import h1_regression as h1

MAIN = 'C(len_a) + C(len_b) + has1 + carry_count + longest_chain'
RICH = 'C(len_a) + C(len_b) + has1 + C(carry_count) + C(longest_chain)'
NO1 = MAIN.replace(' + has1', '')          # for the min-len>=2 subset
MIS = 'mis_default'


def prep(d):
    d = d.copy()
    d['has1'] = (np.minimum(d.len_a, d.len_b) == 1).astype(int)
    return d


def fit(d, base, mis, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m0 = smf.glm(f'y ~ {base}', d, family=sm.families.Binomial()).fit()
        m1 = smf.glm(f'y ~ {base} + {mis}', d, family=sm.families.Binomial()).fit(**kw)
    return m0, m1


def lr_row(d, base, mis=MIS):
    m0, m1 = fit(d, base, mis)
    stat = 2 * (m1.llf - m0.llf)
    return dict(coef=m1.params[mis], se=m1.bse[mis], OR=np.exp(m1.params[mis]), LR=stat, p=chi2.sf(stat, 1))


def pooled_row(d, base, mis=MIS):
    _, m = fit(d, base, mis, cov_type='cluster', cov_kwds={'groups': d.pid.values})
    return dict(coef=m.params[mis], se=m.bse[mis], OR=np.exp(m.params[mis]), p=m.pvalues[mis])


def cv_loss(d, base, k=5, reg=100.0):
    out = {}
    for name, f in (('base', base), ('full', base + ' + ' + MIS)):
        X = np.asarray(dmatrix(f, d, return_type='dataframe').drop(columns='Intercept'))
        ls = []
        for tr, te in KFold(k, shuffle=True, random_state=0).split(X):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                clf = LogisticRegression(C=reg, max_iter=3000).fit(X[tr], d.y.values[tr])
            ls.append(log_loss(d.y.values[te], clf.predict_proba(X[te])[:, 1], labels=[0, 1]))
        out[name] = float(np.mean(ls))
    return out


def show(name, r):
    lr = f"  LR {r['LR']:.1f}" if 'LR' in r else ''
    print(f"{name:12s} coef {r['coef']:.3f} (se {r['se']:.3f})  OR {r['OR']:.3f}{lr}  p {r['p']:.2g}")


if __name__ == '__main__':
    print('H1: default-format models, test split. Outcome y = exact-match correct.')
    stack = []
    for s in (0, 1, 2):
        d = prep(h1.load_real(f'160m_default_s{s}'))
        d['seed'] = s; stack.append(d)
        print(f'\n-- seed {s}: n={len(d)}, accuracy={d.y.mean():.3f}')
        show('main', lr_row(d, MAIN))
        show('rich', lr_row(d, RICH))
        show('min len>=2', lr_row(d[d.has1 == 0], NO1))
        cv = cv_loss(d, MAIN)
        print(f"CV log loss: base {cv['base']:.4f}  full {cv['full']:.4f}  (base - full = {cv['base'] - cv['full']:.4f})")
    alld = pd.concat(stack, ignore_index=True)
    print('\n-- pooled over 3 seeds, cluster-robust SE by problem')
    show('main', pooled_row(alld, MAIN))
    show('rich', pooled_row(alld, RICH))

    print('\nEXPLORATORY: commas models, predictor = mis_commas (few errors, low power)')
    c = prep(pd.concat([h1.load_real(f'160m_commas_s{s}', eval_fmt='commas') for s in (0, 1, 2)], ignore_index=True))
    print('errors:', int((1 - c.y).sum()), 'of', len(c))
    try:
        show('main', pooled_row(c, MAIN, 'mis_commas'))
    except Exception as e:
        print('fit failed (too few errors / separation):', e)