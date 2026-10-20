import numpy as np
from cloud_optimizer import *
from cloud_optimizer.model import estimate_period

def test_period_estimation():
    t = np.arange(2000); x = 500 + 300*np.sin(2*np.pi*t/240)
    assert abs(estimate_period(x) - 240) <= 2

def test_no_lookahead_and_beats_reactive():
    cfg = SimConfig(); H = cfg.boot_delay + 1
    fc = SurgeAwareForecaster(horizon=H, quantile=0.95).fit(LoadSimulator(SimConfig(steps=4000, seed=999)).generate())
    load = LoadSimulator(SimConfig(seed=3)).generate()
    ml = run_policy(PredictiveAutoscaler(fc), load, cfg, warmup=720)
    re = run_policy(ReactiveThreshold(), load, cfg, warmup=720)
    assert ml["drop_rate"] < re["drop_rate"]

def test_static_peak_has_no_drops():
    cfg = SimConfig(); load = LoadSimulator(cfg).generate()
    assert run_policy(StaticPeak(load.max(), cfg.capacity), load, cfg)["dropped"] == 0
