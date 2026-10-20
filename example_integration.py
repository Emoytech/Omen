"""How the Simulation Team plugs this in. The only contract is:

    policy.reset()
    target_instances = policy.decide(load_history, state)

  load_history : 1-D numpy array of requests per step observed SO FAR (index 0 .. now)
  state        : dict(active=<instances serving>, pending=<instances booting>, cfg=<SimConfig-like object
                 exposing .capacity (requests/instance/step)>)
  returns      : desired TOTAL instance count (active + pending). The simulator starts/stops the difference.

Train once on any recorded trace of the load (no labels needed), then use it live.
"""
from cloud_optimizer import SimConfig, LoadSimulator, SurgeAwareForecaster, PredictiveAutoscaler, run_policy

cfg = SimConfig()                                   # match Akash's sim: capacity, boot_delay
history = LoadSimulator(SimConfig(steps=6000, seed=42)).generate()   # <- replace with a recorded trace from the real sim

forecaster = SurgeAwareForecaster(horizon=cfg.boot_delay + 1, quantile=0.97).fit(history)
policy = PredictiveAutoscaler(forecaster, safety=1.1)   # near-zero-drop preset
# policy = PredictiveAutoscaler(SurgeAwareForecaster(horizon=cfg.boot_delay+1, quantile=0.9).fit(history), safety=1.0)  # cheaper preset

test = LoadSimulator(SimConfig(seed=7)).generate()
r = run_policy(policy, test, cfg, warmup=720)
print(f"dropped {100*r['drop_rate']:.3f}% of requests, avg {r['avg_instances']:.1f} instances")
