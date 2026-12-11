import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, pandas as pd
import train
from common import *

tok = train.get_tok(); eos = tok.eos_token_id
model = train.AutoModelForCausalLM.from_pretrained(MODELS['160m'], dtype=torch.float32).cuda()
r = model.load_state_dict(torch.load(f'{RUNS_DIR}/160m_default_s0_len3/best.pt', map_location='cpu'), strict=False)
print('unexpected keys:', len(r.unexpected_keys), '| missing keys:', len(r.missing_keys))

df = pd.read_parquet(f'{DATA_DIR}/problems.parquet')
d = df[(df.split == 'dev') & (df.len_a <= 3) & (df.len_b <= 3)].iloc[:200]
P, A = train.encode_prompts(tok, d, 'default'), train.encode_answers(tok, d)
gold = [str(s) for s in d['sum']]

for bs in (256, 1):
    preds = train.generate_answers(model, tok, P, bs=bs)
    print(f'generation bs={bs}: {sum(p == g for p, g in zip(preds, gold)) / len(gold):.3f}')
    if bs == 256:
        for i in range(8): print('  ', d.a.iloc[i], '+', d.b.iloc[i], '| gold', gold[i], '| pred', preds[i])

train.set_mode(model, False)
ok = 0
with torch.no_grad():
    for p, a in zip(P, A):
        ids = torch.tensor([p + a + [eos]]).cuda()
        pred = model(input_ids=ids).logits[0].argmax(-1).cpu()
        ok += int(all(pred[j - 1].item() == ids[0, j].item() for j in range(len(p), ids.shape[1])))
print(f'teacher-forced exact: {ok / len(P):.3f}')