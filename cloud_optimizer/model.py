"""Surge-aware load forecaster.

Predicts an UPPER bound (quantile) of the maximum load over the next `horizon`
steps, where horizon = boot_delay + 1. Capacity ordered now only helps after
the boot delay, so that is the window that matters.

Features (all computed from past data only, no absolute clock needed):
  * recent loads and short-term differences (captures the start of a surge)
  * jump vs. recent median (surge indicator)
  * seasonal reference: what the load did one/two/three cycles ago at the
    same point in the cycle (captures the sine pattern); the cycle length is
    auto-estimated from the data with an FFT, so we don't need to be told it.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def estimate_period(x: np.ndarray, min_p: int = 4, max_p: int = None) -> int:
    x = np.asarray(x, float)
    med = np.median(x)
    # Clip rare huge bursts so they don't smear the spectrum and hide the cycle.
    # (A clean sine is never clipped: its MAD-based band is wider than its amplitude.)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad > 0:
        x = np.clip(x, med - 6 * mad, med + 6 * mad)
    x = x - med
    n = len(x)
    max_p = max_p or n // 3
    spec = np.abs(np.fft.rfft(x * np.hanning(n)))
    freqs = np.fft.rfftfreq(n)
    best, best_p = -1.0, min_p
    for f, s in zip(freqs[1:], spec[1:]):
        p = 1.0 / f
        if min_p <= p <= max_p and s > best:
            best, best_p = s, p
    # refine the coarse FFT estimate with the autocorrelation peak nearby
    lo, hi = max(min_p, int(best_p * 0.85)), min(n - 1, int(best_p * 1.15) + 1)
    xc = x - x.mean()
    ac = {k: np.dot(xc[:-k], xc[k:]) / (n - k) for k in range(lo, hi + 1)}
    return int(max(ac, key=ac.get))


class SurgeAwareForecaster:
    def __init__(self, horizon: int = 3, quantile: float = 0.9, lags: int = 12,
                 n_cycles: int = 3, period: int = None, seed: int = 0):
        self.h, self.q, self.L, self.nc = horizon, quantile, lags, n_cycles
        self.period = period
        self.seed = seed
        self.model = None
        self.resid_std = 1.0

    # ---------- features ----------
    def _seasonal(self, x, t):
        """median over previous cycles of the load window [t+1, t+h]; max of that."""
        P = self.period
        vals = []
        for m in range(1, self.nc + 1):
            lo, hi = t + 1 - m * P, t + self.h - m * P
            if lo >= 0:
                vals.append(x[lo:hi + 1])
        if not vals:
            return np.nan
        return float(np.max(np.median(np.vstack(vals), axis=0)))

    def _features(self, x, t):
        L = self.L
        w = x[max(0, t - L + 1): t + 1]
        if len(w) < L:
            w = np.concatenate([np.full(L - len(w), w[0]), w])
        med5 = np.median(x[max(0, t - 6): max(1, t - 1)]) if t > 1 else x[t]
        seas = self._seasonal(x, t)
        seas_now = np.nan
        if t - self.period >= 0:
            seas_now = float(np.median([x[t - m * self.period] for m in range(1, self.nc + 1)
                                        if t - m * self.period >= 0]))
        return np.concatenate([
            w,
            np.diff(w[-4:]),
            [x[t] - med5, w.mean(), w.std(), seas, seas_now,
             (x[t] - seas_now) if not np.isnan(seas_now) else np.nan],
        ])

    # ---------- training ----------
    def fit(self, load):
        x = np.asarray(load, float)
        if self.period is None:
            self.period = estimate_period(x)
        start = self.L
        X, y = [], []
        for t in range(start, len(x) - self.h):
            X.append(self._features(x, t))
            y.append(x[t + 1: t + self.h + 1].max())
        X, y = np.array(X), np.array(y)
        self.model = HistGradientBoostingRegressor(
            loss="quantile", quantile=self.q, max_iter=250, learning_rate=0.06,
            max_leaf_nodes=15, random_state=self.seed)
        self.model.fit(X, y)
        return self

    # ---------- inference ----------
    @property
    def context(self) -> int:
        """Number of most recent steps predict_upper() needs to see. Keeping only this
        many gives exactly the same features as the full history (a live policy can
        therefore hold a bounded buffer)."""
        return self.nc * self.period + self.L + 2

    def predict_upper(self, history) -> float:
        x = np.asarray(history, float)
        t = len(x) - 1
        return float(self.model.predict(self._features(x, t).reshape(1, -1))[0])

    def predict_series(self, load) -> np.ndarray:
        """Forecast for every step of a recorded trace in one batch call.

        out[t] is the upper-bound forecast made at step t. It is built only from
        load[:t+1] (every feature looks backwards), so it equals what predict_upper()
        returns live at that step. This is just much faster than one call per step.
        """
        x = np.asarray(load, float)
        X = np.array([self._features(x, t) for t in range(len(x))])
        return self.model.predict(X)