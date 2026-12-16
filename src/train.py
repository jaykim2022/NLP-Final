import os, json, time, math, random
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import *
import contextlib

def set_mode(model, training):
    # Call torch's plain Module.train, skipping transformers' override,
    # which triggers a Hugging Face "kernels" lookup (429 rate limits).
    torch.nn.Module.train(model, training)

DEFAULT_CFG = {
    '160m': dict(lr=1e-4, bs=128, epochs=40, wd=0.0, warmup=100, eval_every=500, patience=10, dev_n=1000, max_train=20000, max_eval=None, ans='revspaced'),
    '410m': dict(lr=5e-5, bs=128, epochs=40, wd=0.0, warmup=100, eval_every=500, patience=10, dev_n=1000, max_train=20000, max_eval=None, ans='revspaced'),
}

def get_tok():
    tok = AutoTokenizer.from_pretrained(MODELS['160m'])   # same tokenizer for both sizes
    tok.pad_token = tok.eos_token
    return tok

def ans_str(s, mode):
    if mode == 'plain': return fmt_answer(s)
    d = str(s)[::-1]
    return ' ' + d if mode == 'rev' else ''.join(' ' + c for c in d)


def parse_ans(txt, mode):
    # undo the answer format so preds.parquet always stores the normal sum
    if mode == 'plain': return txt
    return txt.replace(' ', '')[::-1]

def encode_prompts(tok, df, fmt):
    return tok([fmt_input(a, b, fmt) for a, b in zip(df.a, df.b)], add_special_tokens=False)['input_ids']


def encode_answers(tok, df, mode='plain'):
    return tok([ans_str(s, mode) for s in df['sum']], add_special_tokens=False)['input_ids']


def get_device():
    if torch.cuda.is_available(): return 'cuda'
    if torch.backends.mps.is_available(): return 'mps'
    return 'cpu'


def amp_ctx(device):
    if device == 'cuda':
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast('cuda', dtype=dt)
    return contextlib.nullcontext()          # fp32 on MPS/CPU

def collate_train(P, A, idx, eos, device):
    seqs = [P[i] + A[i] + [eos] for i in idx]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(idx), L), eos); lab = torch.full((len(idx), L), -100)
    att = torch.zeros((len(idx), L), dtype=torch.long)
    for r, (s, i) in enumerate(zip(seqs, idx)):
        pl = len(P[i])
        ids[r, :len(s)] = torch.tensor(s); lab[r, pl:len(s)] = torch.tensor(s[pl:]); att[r, :len(s)] = 1
    return ids.to(device), att.to(device), lab.to(device)


@torch.no_grad()
def generate_answers(model, tok, P, bs=256, max_new=12):
    set_mode(model, False); eos = tok.eos_token_id; dev = next(model.parameters()).device
    order = np.argsort([len(p) for p in P]); res = [None] * len(P)
    for i in range(0, len(P), bs):
        idx = order[i:i + bs]; L = max(len(P[j]) for j in idx)
        ids = torch.full((len(idx), L), eos); att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, j in enumerate(idx):                      # left-pad prompts
            ids[r, L - len(P[j]):] = torch.tensor(P[j]); att[r, L - len(P[j]):] = 1
        with amp_ctx(dev.type):
            g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new,
                               do_sample=False, pad_token_id=eos)
        txt = tok.batch_decode(g[:, L:], skip_special_tokens=True)
        for r, j in enumerate(idx):
            res[j] = txt[r].strip()
    return res


def evaluate(model, tok, df, fmt, ans='plain', bs=256):
    preds = [parse_ans(p, ans) for p in generate_answers(model, tok, encode_prompts(tok, df, fmt), bs=bs)]
    gold = [str(s) for s in df['sum']]
    return preds, np.array([p == g for p, g in zip(preds, gold)])


def lr_at(step, total, cfg):
    if step < cfg['warmup']:
        return cfg['lr'] * (step + 1) / cfg['warmup']
    prog = (step - cfg['warmup']) / max(1, total - cfg['warmup'])
    return cfg['lr'] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


def save_atomic(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp); os.replace(tmp, path)


def run_one(model_key, fmt, seed, tag='', **overrides):
    cfg = {**DEFAULT_CFG[model_key], **overrides}
    cfg.setdefault('ans', 'plain')
    run_id = f'{model_key}_{fmt}_s{seed}' + (f'_{tag}' if tag else '')
    rd = f'{RUNS_DIR}/{run_id}'; os.makedirs(rd, exist_ok=True)
    if os.path.exists(f'{rd}/results.json'):
        print(f'[skip] {run_id} already done'); return
    t0 = time.time(); device = get_device()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

    df = pd.read_parquet(f'{DATA_DIR}/problems.parquet')
    cap = lambda d: d.iloc[:cfg['max_eval']] if cfg['max_eval'] else d
    tr = df[df.split == 'train']
    if cfg['max_train']: tr = tr.iloc[:cfg['max_train']]
    dev, te, lg = [cap(df[df.split == s]) for s in ('dev', 'test', 'lengen')]
    if cfg.get('max_len'):
        m = cfg['max_len']
        tr = tr[(tr.len_a <= m) & (tr.len_b <= m)]
        dev = dev[(dev.len_a <= m) & (dev.len_b <= m)]

    tok = get_tok(); eos = tok.eos_token_id
    P, A = encode_prompts(tok, tr, fmt), encode_answers(tok, tr, cfg['ans'])
    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.float32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda' and not torch.cuda.is_bf16_supported()))
    spe = len(tr) // cfg['bs']; total = spe * cfg['epochs']
    state = dict(step=0, best_dev=-1.0, best_step=0, bad=0, stopped=False, history=[])

    ck = f'{rd}/last.pt'
    if os.path.exists(ck):
        try:
            s = torch.load(ck, map_location='cpu', weights_only=False)
            model.load_state_dict(s['model']); opt.load_state_dict(s['opt'])
            scaler.load_state_dict(s['scaler']); state = s['state']
            print(f"[resume] {run_id} from step {state['step']}/{total}")
        except Exception as e:
            print(f'[warn] could not load checkpoint ({e}); starting from scratch')
    set_mode(model, True)
    perm_ep, perm = -1, None
    while state['step'] < total and not state['stopped']:
        ep, off = divmod(state['step'], spe)
        if ep != perm_ep:
            perm = np.random.RandomState(seed * 1000 + ep).permutation(len(tr)); perm_ep = ep
        idx = perm[off * cfg['bs']:(off + 1) * cfg['bs']]
        for g in opt.param_groups: g['lr'] = lr_at(state['step'], total, cfg)
        ids, att, lab = collate_train(P, A, idx, eos, device)
        with amp_ctx(device):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        state['step'] += 1

        if state['step'] % cfg['eval_every'] == 0 or state['step'] == total:
            __, corr = evaluate(model, tok, dev.iloc[:cfg['dev_n']], fmt, cfg['ans'])
            set_mode(model, True)
            acc = float(corr.mean())
            state['history'].append(dict(step=state['step'], loss=float(loss), dev_acc=acc))
            if acc > state['best_dev']:
                state.update(best_dev=acc, best_step=state['step'], bad=0)
                save_atomic({k: p.detach().half().cpu() for k, p in model.named_parameters()}, f'{rd}/best.pt')
            else:
                state['bad'] += 1
                if state['bad'] >= cfg['patience']: state['stopped'] = True
            save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), state=state), ck)
            atomic_json(dict(step=state['step'], total=total, best_dev=state['best_dev'], cfg=cfg), f'{rd}/status.json')
            try: update_progress_md()
            except Exception as e: print('[warn] progress md:', e)
            print(f"{run_id} step {state['step']}/{total} loss {float(loss):.4f} dev {acc:.3f} best {state['best_dev']:.3f} ({(time.time() - t0) / 60:.1f} min)")
    # ---- final evaluation with best weights ----
    model.load_state_dict(torch.load(f'{rd}/best.pt', map_location='cpu'), strict=False)
    res, recs = {}, []
    eval_fmts = [fmt] + ([f for f in FORMATS if f != fmt] if fmt == 'default' else [])
    for ef in eval_fmts:                                       # ef != fmt => inference-time reformatting
        for name, d in (('dev', dev), ('test', te), ('lengen', lg)):
            if ef != fmt and name == 'dev': continue
            preds, corr = evaluate(model, tok, d, ef, cfg['ans'])
            res[f'{name}_acc' if ef == fmt else f'{name}_acc_as_{ef}'] = float(corr.mean())
            recs.append(pd.DataFrame(dict(pid=d.pid.values, split=name, eval_fmt=ef, pred=preds, correct=corr)))
    pd.concat(recs).to_parquet(f'{rd}/preds.parquet')
    res.update(best_dev=state['best_dev'], best_step=state['best_step'], steps_run=state['step'],
               history=state['history'], cfg=cfg, minutes=(time.time() - t0) / 60)
    atomic_json(res, f'{rd}/results.json')                     # done marker (written last)
    if os.path.exists(ck): os.remove(ck)
    if fmt != 'default' and os.path.exists(f'{rd}/best.pt'): os.remove(f'{rd}/best.pt')
    try: update_progress_md()
    except Exception as e: print('[warn] progress md:', e)
    print(f"[done] {run_id}: test {res['test_acc']:.3f} lengen {res['lengen_acc']:.3f} ({res['minutes']:.1f} min)")
    del model, opt; torch.cuda.empty_cache() if device == 'cuda' else None


def run_all(models=('160m', '410m'), fmts=FORMATS, seeds=(0, 1, 2)):
    for seed in seeds:
        for m in models:
            for f in fmts:
                run_one(m, f, seed)