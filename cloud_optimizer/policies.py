"""Autoscaling policies. Interface: reset(), decide(history, state) -> target instance count."""
import math
import numpy as np


class StaticPeak:
    """Always provision for the worst case (zero drops, max cost)."""
    name = "Static (peak)"

    def __init__(self, peak_load, capacity):
        self.n = math.ceil(peak_load / capacity)

    def reset(self): pass
    def decide(self, history, state): return self.n


class ReactiveThreshold:
    """Classic autoscaler: sizes for the CURRENT load only (+margin), slow scale-down."""
    name = "Reactive threshold"

    def __init__(self, margin=0.2, down_patience=5):
        self.margin, self.pat = margin, down_patience
        self.reset()

    def reset(self): self.low = 0

    def decide(self, history, state):
        c = state["cfg"].capacity
        need = math.ceil(history[-1] * (1 + self.margin) / c)
        have = state["active"] + state["pending"]
        if need >= have:
            self.low = 0
            return need
        self.low += 1
        return need if self.low >= self.pat else have


class PredictiveAutoscaler:
    """ML policy: forecast upper-bound load over the boot window, plus an
    explicit surge rule and a hysteresis-based scale-down.

    target = ceil( max(forecast, surge_floor) * safety / capacity )
    Scale-down only after `down_patience` consecutive steps asking for fewer
    instances, and then only down to the largest target seen in that window
    (spikes end abruptly but often come in clusters).
    """
    name = "Predictive (ML + surge)"

    def __init__(self, forecaster, safety=1.05, surge_sigma=3.0, surge_boost=1.15,
                 down_patience=4):
        self.f, self.safety = forecaster, safety
        self.surge_sigma, self.surge_boost, self.pat = surge_sigma, surge_boost, down_patience
        self.reset()

    def reset(self):
        self.recent_targets = []
        self.noise = None

    def _surge(self, history):
        """True if the latest point jumps far above the recent level (robust z-score)."""
        if len(history) < 12:
            return False
        ref = history[-12:-1]
        med = np.median(ref)
        mad = np.median(np.abs(ref - med)) * 1.4826 + 1e-6
        # noise floor: diffs of a sine are small; use MAD of first differences too
        d = np.diff(ref)
        sig = max(mad * 0.15, np.median(np.abs(d - np.median(d))) * 1.4826, 5.0)
        return (history[-1] - history[-2]) > self.surge_sigma * sig

    def decide(self, history, state):
        c = state["cfg"].capacity
        pred = self.f.predict_upper(history)
        level = max(pred, history[-1])
        if self._surge(history):
            level = max(level, history[-1] * self.surge_boost)
        want = math.ceil(level * self.safety / c)
        have = state["active"] + state["pending"]
        self.recent_targets.append(want)
        self.recent_targets = self.recent_targets[-self.pat:]
        if want >= have:
            return want
        if len(self.recent_targets) >= self.pat and all(w < have for w in self.recent_targets):
            return max(self.recent_targets)
        return have
