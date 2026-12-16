import pandas as pd, numpy as np

d = pd.read_parquet('data/problems.parquet').drop(columns='split').set_index('pid')


def carry_in(a, b):
    A, B = str(a)[::-1], str(b)[::-1]
    c, out = 0, []
    for i in range(max(len(A), len(B))):
        out.append(c)
        c = ((int(A[i]) if i < len(A) else 0) + (int(B[i]) if i < len(B) else 0) + c) // 10
    out.append(c)                                   # carry into the extra leading digit
    return out


rows = []
for s in (0, 1, 2):
    p = pd.read_parquet(f'runs/160m_default_s{s}/preds.parquet')
    rows.append(p[(p.split == 'test') & (p.eval_fmt == 'default')].assign(seed=s))
p = pd.concat(rows).join(d, on='pid')
p['gold'] = p['sum'].astype(str); p['pred'] = p.pred.astype(str); p['correct'] = p.correct.astype(bool)

err = p[~p.correct]
kind = np.where(~err.pred.str.fullmatch(r'\d+'), 'non-numeric',
                np.where(err.pred.str.len() != err.gold.str.len(), 'wrong length', 'same length'))
print('error kinds:', pd.Series(kind).value_counts().to_dict(), 'of', len(err), 'errors')

pos_n, pos_err, cin_n, cin_err, nwrong = np.zeros(12), np.zeros(12), np.zeros(2), np.zeros(2), []
for a, b, g, q in zip(p.a, p.b, p.gold, p.pred):
    if len(q) != len(g) or not q.isdigit():
        continue
    ci, G, Q, w = carry_in(a, b), g[::-1], q[::-1], 0
    for i in range(len(G)):
        bad = int(G[i] != Q[i]); c = ci[i] if i < len(ci) else 0
        pos_n[i] += 1; pos_err[i] += bad; cin_n[c] += 1; cin_err[c] += bad; w += bad
    nwrong.append(w)

print('\ndigit error rate by position from the right (0 = units):')
print(pd.DataFrame({'n': pos_n, 'err': pos_err / np.maximum(pos_n, 1)}).round(4).iloc[:10].T)
print('\ndigit error rate by carry into that position (no carry, carry):', (cin_err / cin_n).round(4), 'n =', cin_n)
nw = pd.Series(nwrong)
print('wrong digits per same-length error:', nw[nw > 0].value_counts().sort_index().to_dict())