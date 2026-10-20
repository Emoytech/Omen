"""Stand-in for the Simulation Team's environment.

Load per step = base + amp*sin(2*pi*t/period) + noise, plus a `spike_prob` chance
per step of starting a sudden spike that lasts a few steps.
Instances take `boot_delay` steps to become active (but are billed while booting).
Requests above active capacity are DROPPED.

The policy only ever sees the load history up to time t (never the future),
so any policy written against `policy.decide(history, state)` can be dropped
into the team's real simulator unchanged.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class SimConfig:
    steps: int = 2000
    base: float = 500.0
    amp: float = 300.0
    period: int = 240          # steps per sine cycle
    noise_std: float = 20.0
    spike_prob: float = 0.05   # chance a spike starts at any step
    spike_mult: tuple = (1.5, 3.0)   # spike adds base*mult
    spike_len: tuple = (3, 8)        # duration in steps
    capacity: float = 100.0    # requests/step one instance can serve
    boot_delay: int = 2        # steps before a new instance serves traffic
    seed: int = 0


class LoadSimulator:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg

    def generate(self) -> np.ndarray:
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        t = np.arange(c.steps)
        load = c.base + c.amp * np.sin(2 * np.pi * t / c.period) + rng.normal(0, c.noise_std, c.steps)
        spike = np.zeros(c.steps)
        i = 0
        while i < c.steps:
            if rng.random() < c.spike_prob:
                ln = rng.integers(c.spike_len[0], c.spike_len[1] + 1)
                mag = c.base * rng.uniform(*c.spike_mult)
                spike[i:i + ln] = mag
                i += ln
            else:
                i += 1
        return np.maximum(load + spike, 0)


def run_policy(policy, load: np.ndarray, cfg: SimConfig, warmup: int = 0):
    """Closed-loop replay. Returns dict of metrics + per-step traces."""
    n = len(load)
    active = max(1, int(np.ceil(load[0] / cfg.capacity)))
    pending = []  # list of (ready_time, count)
    act_tr, tot_tr, drop_tr = np.zeros(n), np.zeros(n), np.zeros(n)
    policy.reset()
    for t in range(n):
        ready = sum(c for rt, c in pending if rt <= t)
        pending = [(rt, c) for rt, c in pending if rt > t]
        active += ready
        pend_count = sum(c for _, c in pending)
        served = min(load[t], active * cfg.capacity)
        drop_tr[t] = load[t] - served
        act_tr[t] = active
        tot_tr[t] = active + pend_count
        target = int(policy.decide(load[: t + 1], dict(active=active, pending=pend_count, t=t, cfg=cfg)))
        target = max(1, target)
        have = active + pend_count
        if target > have:
            pending.append((t + 1 + cfg.boot_delay, target - have))
        elif target < have:
            cut = have - target
            while cut > 0 and pending:
                rt, c = pending[-1]
                k = min(c, cut)
                cut -= k
                if k == c:
                    pending.pop()
                else:
                    pending[-1] = (rt, c - k)
            active -= cut
    s = slice(warmup, n)
    return dict(
        drop_rate=drop_tr[s].sum() / load[s].sum(),
        dropped=drop_tr[s].sum(),
        avg_instances=tot_tr[s].mean(),
        drop_steps=(drop_tr[s] > 1e-9).mean(),
        active=act_tr, total=tot_tr, drops=drop_tr,
    )
