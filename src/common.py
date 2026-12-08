import os, json, re

PROJECT = os.environ.get('NLP_PROJECT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = f'{PROJECT}/data'
RUNS_DIR = f'{PROJECT}/runs'
PROGRESS = f'{PROJECT}/PROGRESS.md'
MODELS = {'160m': 'EleutherAI/pythia-160m', '410m': 'EleutherAI/pythia-410m'}
FORMATS = ['default', 'commas', 'spaced']


def fmt_input(a: int, b: int, fmt: str) -> str:
    if fmt == 'default':
        return f'{a} + {b} ='
    if fmt == 'commas':
        return f'{a:,} + {b:,} ='
    if fmt == 'spaced':
        return f"{' '.join(str(a))} + {' '.join(str(b))} ="
    raise ValueError(fmt)


def fmt_answer(s: int) -> str:
    return f' {s}'


def carry_stats(a: int, b: int):
    """Returns (number of carries, longest consecutive carry chain)."""
    x, y = str(a)[::-1], str(b)[::-1]
    c = count = run = best = 0
    for i in range(max(len(x), len(y))):
        s = (int(x[i]) if i < len(x) else 0) + (int(y[i]) if i < len(y) else 0) + c
        c = 1 if s >= 10 else 0
        if c:
            count += 1; run += 1; best = max(best, run)
        else:
            run = 0
    return count, best


def misalignment_scores(tok, A, B, fmt='default', batch=5000):
    """Shared digit positions (from the right) where exactly one operand has a token boundary."""
    out = []
    for i in range(0, len(A), batch):
        prompts = [fmt_input(a, b, fmt) for a, b in zip(A[i:i+batch], B[i:i+batch])]
        enc = tok(prompts, return_offsets_mapping=True, add_special_tokens=False)
        for p, offs in zip(prompts, enc['offset_mapping']):
            ends = {e for _, e in offs}
            plus, eq = p.index('+'), p.rindex('=')
            info = []
            for lo, hi in ((0, plus), (plus + 1, eq)):
                pos = [j for j in range(lo, hi) if p[j].isdigit()]
                L = len(pos)
                bset = {L - 1 - j for j in range(L - 1)
                        if any(pos[j] + 1 <= e <= pos[j + 1] for e in ends)}
                info.append((L, bset))
            m = min(info[0][0], info[1][0])
            out.append(len({k for k in (info[0][1] ^ info[1][1]) if k < m}))
    return out


def atomic_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def update_progress_md():
    rows = ['| run | status | step | best dev | test | lengen |', '|---|---|---|---|---|---|']
    for d in sorted(os.listdir(RUNS_DIR)):
        p = f'{RUNS_DIR}/{d}'
        if os.path.exists(f'{p}/results.json'):
            r = json.load(open(f'{p}/results.json'))
            rows.append(f"| {d} | done | {r['best_step']} | {r['best_dev']:.3f} | {r['test_acc']:.3f} | {r['lengen_acc']:.3f} |")
        elif os.path.exists(f'{p}/status.json'):
            s = json.load(open(f'{p}/status.json'))
            rows.append(f"| {d} | in progress | {s['step']}/{s['total']} | {s['best_dev']:.3f} | - | - |")
    table = '\n'.join(rows) if len(rows) > 2 else '(no runs yet)'
    md = open(PROGRESS).read()
    new = re.sub(r'<!-- RUNS_TABLE_START -->.*?<!-- RUNS_TABLE_END -->',
                 lambda m: f'<!-- RUNS_TABLE_START -->\n{table}\n<!-- RUNS_TABLE_END -->', md, flags=re.S)
    with open(PROGRESS, 'w') as f:
        f.write(new)