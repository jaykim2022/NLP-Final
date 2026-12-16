import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

os.makedirs('figures', exist_ok=True)
d = pd.read_parquet('data/problems.parquet')
FMTS = ['default', 'commas', 'spaced']
COL = {'default': '#c0392b', 'commas': '#e69f00', 'spaced': '#2c7fb8'}


def test_acc(size, fmt, s):
    return json.load(open(f'runs/{size}_{fmt}_s{s}/results.json'))['test_acc']


def errs(run, fmt):
    p = pd.read_parquet(f'runs/{run}/preds.parquet')
    p = p[(p.split == 'test') & (p.eval_fmt == fmt)][['pid', 'correct']].merge(d, on='pid')
    p['err'] = 1 - p.correct.astype(int); p['mis'] = p.mis_default.clip(upper=4)
    return p


# Fig 1: test accuracy by input format and model size (dots = individual seeds)
fig, ax = plt.subplots(figsize=(6, 4)); w = 0.38
for j, (size, seeds) in enumerate((('160m', (0, 1, 2)), ('410m', (0,)))):
    for i, f in enumerate(FMTS):
        v = [test_acc(size, f, s) for s in seeds]; x = i + (j - 0.5) * w
        ax.bar(x, np.mean(v), w, color=COL[f], alpha=0.9 if j == 0 else 0.5, hatch='' if j == 0 else '//', edgecolor='k', linewidth=0.5)
        ax.scatter([x] * len(v), v, color='k', s=8, zorder=3)
ax.set_xticks(range(3)); ax.set_xticklabels(FMTS); ax.set_ylim(0, 1.02); ax.set_ylabel('test exact-match accuracy')
ax.legend(handles=[Patch(facecolor='w', edgecolor='k', label='160M (3 seeds)'), Patch(facecolor='w', edgecolor='k', hatch='//', label='410M (1 seed)')], frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig('figures/fig1_accuracy_by_format.png', dpi=200)

# Fig 2: test error rate by default-format misalignment
fig, ax = plt.subplots(figsize=(6, 4))
for f in FMTS:
    x = pd.concat([errs(f'160m_{f}_s{s}', f) for s in (0, 1, 2)])
    ax.plot(range(5), x.groupby('mis').err.mean(), marker='o', color=COL[f], label=f'160M {f}')
x = errs('410m_default_s0', 'default')
ax.plot(range(5), x.groupby('mis').err.mean(), marker='s', ls='--', color=COL['default'], label='410M default')
ax.set_xticks(range(5)); ax.set_xticklabels(['0', '1', '2', '3', '4+'])
ax.set_xlabel('misalignment score (default format)'); ax.set_ylabel('test error rate'); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig('figures/fig2_error_by_misalignment.png', dpi=200)

# Fig 3: H1 coefficient per seed under different controls (numbers copied from h1_robust.py / size_compare.py output)
sets = {'main controls': [(-0.100, .026), (-0.256, .026), (-0.298, .027)],
        '+ len_a x len_b': [(-0.064, .027), (-0.215, .027), (-0.264, .027)],
        '+ len x len + n tokens': [(-0.080, .028), (-0.246, .028), (-0.295, .028)]}
fig, ax = plt.subplots(figsize=(7, 4.5)); y, ticks, labels = 0, [], []
for name, vals in sets.items():
    for s, (c, se) in enumerate(vals):
        ax.errorbar(c, y, xerr=1.96 * se, fmt='o', color='k', capsize=3)
        ticks.append(y); labels.append(f'160M seed {s}: {name}'); y -= 1
    y -= 0.5
ax.errorbar(-0.091, y, xerr=1.96 * 0.033, fmt='s', color='gray', capsize=3)
ticks.append(y); labels.append('410M seed 0: main controls (full test)')
ax.axvline(0, color='k', lw=0.8, ls=':')
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7)
ax.set_xlabel('change in log-odds of correct per unit misalignment (95% CI)')
fig.tight_layout(); fig.savefig('figures/fig3_h1_coefficients.png', dpi=200)
print('saved to figures/')