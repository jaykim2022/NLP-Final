"""Within-problem H1 test: are answer digits next to a misaligned cut point wrong more often?

Run from the project root, after the 160M default-format runs exist:
    python analysis/misalign_positions.py

Uses runs/160m_default_s{0,1,2}/preds.parquet and data/problems.parquet.
Only answers with the right number of digits are used (digit positions are then comparable).

Cut k (k = 1 .. min(len_a, len_b) - 1) sits between answer digits k-1 and k, counting from
the right with 0 = units. A digit is "next to a misaligned cut" if either neighbouring cut
is misaligned, and "next to aligned cuts only" if it has at least one neighbouring cut and
none is misaligned. Digits with no neighbouring cut (beyond the shorter number) are skipped.
"""
import os, sys, warnings
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))


def boundary_sets(tok, A, B, fmt='default'):
    """Per problem: (set of cut positions for a, set for b, min length). Same rule as common.misalignment_scores."""
    from common import fmt_input
    out = []
    prompts = [fmt_input(a, b, fmt) for a, b in zip(A, B)]
    enc = tok(prompts, return_offsets_mapping=True, add_special_tokens=False)
    for p, offs in zip(prompts, enc['offset_mapping']):
        ends = {e for _, e in offs}
        plus, eq = p.index('+'), p.rindex('=')
        info = []
        for lo, hi in ((0, plus), (plus + 1, eq)):
            pos = [j for j in range(lo, hi) if p[j].isdigit()]
            L = len(pos)
            info.append((L, {L - 1 - j for j in range(L - 1)
                             if any(pos[j] + 1 <= e <= pos[j + 1] for e in ends)}))
        out.append((info[0][1], info[1][1], min(info[0][0], info[1][0])))
    return out


def carry_in(a, b):
    A, B = str(a)[::-1], str(b)[::-1]
    c, res = 0, []
    for i in range(max(len(A), len(B)) + 1):
        res.append(c)
        c = ((int(A[i]) if i < len(A) else 0) + (int(B[i]) if i < len(B) else 0) + c) // 10
    return res


def digit_table(p, bsets):
    """One row per answer digit of same-length answers."""
    rows = []
    for (pid, seed, a, b, gold, pred), (ba, bb, m) in zip(
            p[['pid', 'seed', 'a', 'b', 'gold', 'pred']].itertuples(index=False), bsets):
        if not pred.isdigit() or len(pred) != len(gold):
            continue
        mis_cuts = {k for k in (ba ^ bb) if 1 <= k < m}
        ci, G, Q = carry_in(a, b), gold[::-1], pred[::-1]
        for i in range(len(G)):
            nb = [k for k in (i, i + 1) if 1 <= k < m]          # neighbouring cuts that exist
            if not nb:
                continue
            rows.append(dict(pid=pid, seed=seed, pos=i, carry=ci[i] if i < len(ci) else 0,
                             near_mis=int(any(k in mis_cuts for k in nb)),
                             wrong=int(G[i] != Q[i]), lpair=f'{len(str(a))}x{len(str(b))}'))
    return pd.DataFrame(rows)


def show_token_split(tok, n):
    return '|'.join(tok.convert_tokens_to_string([t]).strip() for t in tok.tokenize(str(n)))


def main():
    from transformers import AutoTokenizer
    from common import MODELS
    import statsmodels.formula.api as smf

    tok = AutoTokenizer.from_pretrained(MODELS['160m'])
    d = pd.read_parquet('data/problems.parquet').drop(columns='split').set_index('pid')
    parts = []
    for s in (0, 1, 2):
        q = pd.read_parquet(f'runs/160m_default_s{s}/preds.parquet')
        parts.append(q[(q.split == 'test') & (q.eval_fmt == 'default')].assign(seed=s))
    p = pd.concat(parts).join(d, on='pid').reset_index(drop=True)
    p['gold'] = p['sum'].astype(str); p['pred'] = p.pred.astype(str).str.strip()

    bsets = boundary_sets(tok, p.a.tolist(), p.b.tolist())
    t = digit_table(p, bsets)
    print(f'{len(t)} digits from {t.pid.nunique()} problems x 3 seeds\n')

    print('Digit error rate, next to a misaligned cut vs aligned cuts only:')
    print(t.groupby(['seed', 'near_mis']).wrong.agg(['mean', 'size']).unstack().round(4), '\n')

    print('Same, split by carry into the digit (0 = no carry, 1 = carry), all seeds:')
    print(t.groupby(['carry', 'near_mis']).wrong.mean().unstack().round(4), '\n')

    # Within-problem: only problems that have both kinds of digit
    both = t.groupby(['seed', 'pid']).near_mis.transform('nunique') == 2
    w = t[both]
    print(f'Within-problem ({w.groupby(["seed", "pid"]).ngroups} seed-problem pairs with both kinds):')
    print(w.groupby(['seed', 'near_mis']).wrong.mean().unstack().round(4), '\n')

    # Regression: problem fixed effects are too many, so control for position, carry-in and length pair,
    # with standard errors clustered by problem.
    print('Logistic regression per seed: wrong ~ near_mis + C(pos) + carry + C(lpair), SE clustered by problem')
    for s in (0, 1, 2):
        x = t[t.seed == s]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = smf.logit('wrong ~ near_mis + C(pos) + carry + C(lpair)', x).fit(
                disp=0, cov_type='cluster', cov_kwds={'groups': x.pid.values})
        print(f'  seed {s}: coef {r.params["near_mis"]:.3f} (se {r.bse["near_mis"]:.3f}), '
              f'OR {np.exp(r.params["near_mis"]):.2f}, p {r.pvalues["near_mis"]:.2g}')

    # Candidate examples for the report table (seed 0)
    print('\nCandidate examples (seed 0): token splits shown with |')
    e = p[(p.seed == 0)].copy()
    e['ok'] = e.pred == e.gold
    picks = {
        'one wrong digit, score >= 2': e[~e.ok & (e.mis_default >= 2) & (e.pred.str.len() == e.gold.str.len())],
        'score 0 but wrong': e[~e.ok & (e.mis_default == 0) & (e[['len_a', 'len_b']].min(axis=1) >= 3)],
        'wrong length': e[~e.ok & (e.pred.str.len() != e.gold.str.len())],
    }
    for name, df in picks.items():
        print(f'-- {name} ({len(df)} cases), random 3:')
        for _, r in df.sample(min(3, len(df)), random_state=0).iterrows():
            print(f'   {show_token_split(tok, r.a)} + {show_token_split(tok, r.b)}  score {r.mis_default}  '
                  f'pred {r.pred}  true {r.gold}')


if __name__ == '__main__':
    main()
