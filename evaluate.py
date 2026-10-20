"""Train the ML model on one simulated trace, replay several unseen traces, compare policies."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cloud_optimizer import (SimConfig, LoadSimulator, run_policy, SurgeAwareForecaster,
                             StaticPeak, ReactiveThreshold, PredictiveAutoscaler)

cfg = SimConfig()
H = cfg.boot_delay + 1
train = LoadSimulator(SimConfig(steps=6000, seed=999)).generate()
fc = SurgeAwareForecaster(horizon=H, quantile=0.9).fit(train)
fc_hi = SurgeAwareForecaster(horizon=H, quantile=0.97).fit(train)
print(f"Estimated cycle length from data: {fc.period} steps (true {cfg.period})")

rows, last = [], None
for seed in range(1, 7):
    c = SimConfig(seed=seed)
    load = LoadSimulator(c).generate()
    pols = [StaticPeak(load.max(), c.capacity), ReactiveThreshold(),
            PredictiveAutoscaler(fc, safety=1.0), PredictiveAutoscaler(fc_hi, safety=1.1)]
    pols[2].name = "Predictive: balanced (q=0.90)"
    pols[3].name = "Predictive: near-zero-drop (q=0.97)"
    for p in pols:
        r = run_policy(p, load, c, warmup=3 * fc.period)
        rows.append(dict(seed=seed, policy=p.name, drop_pct=100 * r["drop_rate"],
                         avg_instances=r["avg_instances"], steps_with_drops_pct=100 * r["drop_steps"]))
        if seed == 1:
            last = last or {}; last[p.name] = r
    if seed == 1: load1 = load

df = pd.DataFrame(rows)
summ = df.groupby("policy")[["drop_pct", "avg_instances", "steps_with_drops_pct"]].mean().round(3)
print(summ.to_string())
summ.to_csv("results/summary.csv")

# plot a window of seed 1
a, b = 800, 1100
fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
ax[0].plot(range(a, b), load1[a:b], color="k", lw=1); ax[0].set_ylabel("requests / step"); ax[0].set_title("Incoming load")
for name, r in last.items():
    ax[1].plot(range(a, b), r["total"][a:b], label=name, lw=1.2)
    ax[2].plot(range(a, b), r["drops"][a:b], label=name, lw=1.2)
ax[1].set_ylabel("instances (billed)"); ax[1].legend(); ax[1].set_title("Instances provisioned")
ax[2].set_ylabel("dropped requests"); ax[2].set_xlabel("step"); ax[2].set_title("Dropped requests")
plt.tight_layout(); plt.savefig("results/comparison.png", dpi=130)
