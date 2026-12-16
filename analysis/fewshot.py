import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import fmt_input, fmt_answer, MODELS, DATA_DIR, FORMATS
from transformers import AutoTokenizer, AutoModelForCausalLM

size = sys.argv[1] if len(sys.argv) > 1 else '410m'
K, N_TEST = 8, 5000
out = f'analysis/fewshot_{size}.parquet'
df = pd.read_parquet(f'{DATA_DIR}/problems.parquet')
test = df[df.split == 'test'].iloc[:N_TEST]
shots = df[df.split == 'train'].sample(K, random_state=0)      # fixed shots, mixed lengths

if not os.path.exists(out):
    tok = AutoTokenizer.from_pretrained(MODELS[size]); tok.pad_token = tok.eos_token; tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODELS[size], dtype=torch.bfloat16).cuda()   # never call .eval()/.train()
    recs = []
    for fmt in FORMATS:
        pre = ''.join(f'{fmt_input(a, b, fmt)}{fmt_answer(a + b)}\n' for a, b in zip(shots.a, shots.b))
        prompts = [pre + fmt_input(a, b, fmt) for a, b in zip(test.a, test.b)]
        preds = []
        for i in range(0, len(prompts), 64):
            enc = tok(prompts[i:i + 64], return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=14, do_sample=False, pad_token_id=tok.eos_token_id)
            preds += [t.split('\n')[0].strip() for t in tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
        recs.append(pd.DataFrame(dict(pid=test.pid.values, eval_fmt=fmt, pred=preds)))
        print(fmt, 'done', flush=True)
    pd.concat(recs).to_parquet(out)

r = pd.read_parquet(out).merge(df, on='pid')
r['correct'] = r.pred == r['sum'].astype(str)
r['L'] = r[['len_a', 'len_b']].max(axis=1); r['mis'] = r.mis_default.clip(upper=4)
print('\naccuracy by format:\n', r.groupby('eval_fmt').correct.mean().round(3))
print('\nby max length:\n', r.groupby(['L', 'eval_fmt']).correct.mean().unstack().round(3))
print('\nby mis_default:\n', r.groupby(['mis', 'eval_fmt']).correct.mean().unstack().round(3))