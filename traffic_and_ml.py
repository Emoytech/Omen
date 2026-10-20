import math
import random
import threading
from collections import deque

import numpy as np

import infrastructure as infra
from cloud_optimizer.model import SurgeAwareForecaster


def generate_traffic(tick, rng=random):
    base_traffic = 1500+100*math.sin(tick/10)  # base traffic: min ~1400, max ~1600
    noise = rng.uniform(-100, 100)  # adding some fluctuations
    burst = 0
    if rng.random() < 0.05:  # 5% chance of random burst
        burst = 4000
    return max(0, int(base_traffic+noise+burst))  # To ensure traffic ain't -ve


def calculate_scorecard(traffic, capacity, state):
    dropped = max(0, traffic - capacity)
    state["dropped_requests"] += dropped

    idle = max(0, capacity - traffic)

    return state


def make_scaling_decision(traffic, capacity):
    utilization_percentage = traffic / capacity if capacity > 0 else 1.0

    if utilization_percentage > 0.85:
        return 1  # over 85% CPU, scale up
    elif utilization_percentage < 0.30:
        return -1  # under 30% CPU, scale down
    else:
        return 0


# ---------------------------------------------------------------------------
# The ML model
#
# One gradient-boosting quantile forecaster per quantile, trained once on a
# recorded traffic trace and shared by every policy instance (dashboard runs,
# the tuning grid and the live view all reuse it).
#
# The model predicts an UPPER BOUND of the largest traffic seen over the next
# HORIZON ticks. HORIZON = boot delay + 1, because a server ordered now only
# helps from that point on, so that is the window that has to be covered.
# ---------------------------------------------------------------------------

HORIZON = infra.BOOT_DELAY + 1
TRAIN_TICKS = 6000
TRAIN_SEED = 12345        # kept apart from the seeds the dashboard/tuning use (42, 43, ...)
MAX_QUANTILE = 0.999      # the boosting loss needs a quantile strictly inside (0, 1)

_models = {}
_models_lock = threading.Lock()


def training_trace():
    """Recorded traffic the model learns from (no labels, no future info needed)."""
    rng = random.Random(TRAIN_SEED)
    return np.array([generate_traffic(t, rng) for t in range(TRAIN_TICKS)], dtype=float)


def get_forecaster(quantile=0.97):
    """Return the fitted forecaster for this quantile, training it on first use."""
    key = round(min(float(quantile), MAX_QUANTILE), 3)
    with _models_lock:
        if key not in _models:
            _models[key] = SurgeAwareForecaster(horizon=HORIZON, quantile=key).fit(training_trace())
        return _models[key]


def warm_up(quantiles=(0.97,)):
    """Train the models up front so the first request is not slow."""
    for q in quantiles:
        get_forecaster(q)


# ---------------------------------------------------------------------------
# Scaling policies. Each policy exposes decide(traffic, capacity, state) and
# returns 1 (scale up), -1 (scale down) or 0 (hold)
# ---------------------------------------------------------------------------

class StaticPolicy:
    """Baseline: never scales. The fleet size is whatever the system started with."""
    label = "Static (Baseline)"

    def decide(self, traffic, capacity, state):
        return 0


class ReactivePolicy:
    """Threshold policy: wraps make_scaling_decision above."""
    label = "Reactive Threshold"

    def decide(self, traffic, capacity, state):
        return make_scaling_decision(traffic, capacity)


class PredictivePolicy:
    """
    ML policy: the trained forecaster decides how many servers are needed.

    Each tick:
      1. the model forecasts an upper bound (`quantile`) of the max traffic over
         the next HORIZON ticks, using only the traffic seen so far;
      2. needed = ceil(forecast * safety_margin / capacity_per_server),
         clamped to [1, max_servers];
      3. the gap between `needed` and the fleet (active + booting) becomes the
         action the infrastructure understands: scale up at once, but scale down
         only after `down_patience` consecutive ticks of needing fewer servers.

    `quantile` is the cost-vs-drops dial of the model itself; `safety_margin` and
    `down_patience` are applied on top of its forecast.
    """
    label = "Predictive (ML)"

    def __init__(self, quantile=0.97, safety_margin=1.1, down_patience=4,
                 capacity_per_server=infra.REQUESTS_PER_SERVER,
                 max_servers=infra.MAX_DB_CONNECTIONS, forecaster=None):
        self.quantile = quantile
        self.safety_margin = safety_margin
        self.down_patience = down_patience
        self.capacity_per_server = capacity_per_server
        self.max_servers = max_servers
        self.forecaster = forecaster or get_forecaster(quantile)
        self.reset()

    def reset(self):
        self.low_streak = 0
        self.last_forecast = None   # most recent model output (requests/tick)
        self._n = 0                 # ticks decided so far
        # Bounded buffer: the model only ever looks this far back.
        self._buf = deque(maxlen=self.forecaster.context)
        self._pre = None            # optional batch forecasts for a known trace
        self._pre_trace = None

    def prepare(self, trace, forecasts=None):
        """Optional speed-up for replaying a recorded trace.

        Computes the model's forecast for every tick in one batch call. This is not
        lookahead: forecast[t] only uses trace[:t+1], exactly what decide() would
        compute live at tick t. If the traffic later differs from `trace`, decide()
        silently falls back to live prediction.
        """
        self.reset()
        self._pre_trace = list(trace)
        self._pre = (forecasts if forecasts is not None
                     else self.forecaster.predict_series(np.asarray(trace, float)))

    def _forecast(self, traffic):
        n, self._n = self._n, self._n + 1
        self._buf.append(traffic)
        if self._pre is not None:
            if n < len(self._pre_trace) and self._pre_trace[n] == traffic:
                return float(self._pre[n])
            self._pre = None        # traffic diverged from the prepared trace
        return self.forecaster.predict_upper(np.fromiter(self._buf, float, len(self._buf)))

    def decide(self, traffic, capacity, state):
        self.last_forecast = self._forecast(traffic)
        needed = min(self.max_servers,
                     max(1, math.ceil(self.last_forecast * self.safety_margin
                                      / self.capacity_per_server)))
        provisioned = state["active_servers"] + len(state["booting_servers"])

        if needed > provisioned:
            self.low_streak = 0
            return 1
        if needed < provisioned:
            self.low_streak += 1
            if self.low_streak >= self.down_patience:
                self.low_streak = 0
                return -1
            return 0
        self.low_streak = 0
        return 0