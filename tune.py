import numpy as np, itertools
from cloud_optimizer import *
cfg = SimConfig(); H = cfg.boot_delay + 1
train = LoadSimulator(SimConfig(steps=6000, seed=999)).generate()
val_seeds = range(101, 104)   # separate from the eval seeds 1-10
res = []
for q in (0.9, 0.97):
    fc = SurgeAwareForecaster(horizon=H, quantile=q).fit(train)
    for safety, pat in itertools.product((1.0, 1.1, 1.2), (4,)):
        d, n = [], []
        for s in val_seeds:
            c = SimConfig(seed=s); load = LoadSimulator(c).generate()
            r = run_policy(PredictiveAutoscaler(fc, safety=safety, down_patience=pat), load, c, warmup=720)
            d.append(100 * r["drop_rate"]); n.append(r["avg_instances"])
        res.append((q, safety, pat, np.mean(d), np.mean(n)))
for r in sorted(res, key=lambda r: r[3]): print("q=%.2f safety=%.1f patience=%d  drop=%.2f%%  inst=%.2f" % r)
