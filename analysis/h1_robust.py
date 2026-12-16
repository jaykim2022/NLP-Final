import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import fmt_input, MODELS
from transformers import AutoTokenizer
import h1_regression as h1
import h1_real as hr

tok = AutoTokenizer.from_pretrained(MODELS['160m'])
CELL = 'C(len_a) * C(len_b) + carry_count + longest_chain'   # full len_a x len_b interaction
TOK = CELL + ' + ntok'                                       # plus total prompt token count

for s in (0, 1, 2):
    d = hr.prep(h1.load_real(f'160m_default_s{s}'))
    g = d.groupby(['len_a', 'len_b']).y
    n_ok, n_err = g.transform('sum'), g.transform('size') - g.transform('sum')
    d = d[(n_ok >= 10) & (n_err >= 10)].copy()               # cells without outcome variation cause separation
    d['ntok'] = [len(x) for x in tok([fmt_input(a, b, 'default') for a, b in zip(d.a, d.b)],
                                     add_special_tokens=False)['input_ids']]
    ncell = d.groupby(['len_a', 'len_b']).ngroups
    print(f'\n-- seed {s}: n={len(d)}, cells kept={ncell}')
    for name, base in (('main', hr.MAIN), ('+ len x len', CELL), ('+ n tokens', TOK)):
        try:
            r = hr.lr_row(d, base)
        except Exception as e:
            print(f'{name:12s} failed: {e}'); continue
        if abs(r['coef']) > 10 or r['LR'] < 0:
            print(f'{name:12s} did not converge, ignore'); continue
        hr.show(name, r)