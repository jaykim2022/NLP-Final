import json, glob, os
import pandas as pd

rows = []
for f in sorted(glob.glob('runs/160m_*_s?/results.json')):    # 's?' skips _full and tagged runs
    r = json.load(open(f))
    rows.append(dict(run=os.path.basename(os.path.dirname(f)), best_dev=r['best_dev'],
                     test=r['test_acc'], steps=r['steps_run'], min=round(r['minutes'], 1)))
df = pd.DataFrame(rows)
print(df.round(3).to_string(index=False))
df['fmt'] = df.run.str.split('_').str[1]
print(df.groupby('fmt')[['best_dev', 'test']].agg(['mean', 'std']).round(3))