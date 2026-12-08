import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train

mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
if mode == 'smoke':
    train.run_one('160m', 'default', 0, tag='smoke', max_train=5000, epochs=1,
                  eval_every=20, dev_n=200, max_eval=300)
elif mode == 'sweep':
    for lr in [3e-5, 1e-4, 3e-4]:
        train.run_one('160m', 'default', 0, tag=f'lr{lr}', lr=lr, epochs=2)
elif mode == '160m':
    train.run_all(models=('160m',))
elif mode == '410m':
    train.run_all(models=('410m',))