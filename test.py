"""Tests for the ML model wired into the Flask-side simulation.

Run:  python -m pytest -q   (from this folder)
"""
import numpy as np
import pytest

import infrastructure as infra
import traffic_and_ml as data
from main import Simulation, make_traffic_trace, run_policy


@pytest.fixture(scope="module")
def forecaster():
    return data.get_forecaster(0.9)


def test_horizon_matches_infrastructure_boot_delay():
    assert data.HORIZON == infra.BOOT_DELAY + 1


def test_batch_forecast_equals_live_forecast(forecaster):
    """predict_series (fast replay) must give what predict_upper gives live, even with
    the policy's bounded history buffer (trace is longer than the model's context)."""
    trace = np.array(make_traffic_trace(forecaster.context + 150, seed=7), float)
    series = forecaster.predict_series(trace)
    for t in range(0, len(trace), 11):
        assert forecaster.predict_upper(trace[:t + 1]) == pytest.approx(series[t])
        window = trace[max(0, t + 1 - forecaster.context): t + 1]      # what the policy keeps
        assert forecaster.predict_upper(window) == pytest.approx(series[t])


def test_forecast_never_uses_the_future(forecaster):
    trace = np.array(make_traffic_trace(400, seed=3), float)
    altered = trace.copy()
    altered[250:] = 99999.0                     # rewrite everything after tick 249
    a, b = forecaster.predict_series(trace), forecaster.predict_series(altered)
    assert np.allclose(a[:250], b[:250])


def test_prepared_and_live_runs_make_identical_decisions():
    trace = make_traffic_trace(500, seed=5)
    rec_fast, s_fast = run_policy(data.PredictivePolicy(quantile=0.9), trace)
    live = data.PredictivePolicy(quantile=0.9)
    rec_live, s_live = run_policy(live, trace, prepare=False)
    assert [r["action"] for r in rec_fast] == [r["action"] for r in rec_live]
    assert s_fast == s_live


def test_prepared_policy_falls_back_if_traffic_differs():
    trace = make_traffic_trace(300, seed=1)
    other = make_traffic_trace(300, seed=2)
    p = data.PredictivePolicy(quantile=0.9)
    p.prepare(trace)                                    # prepared for a different trace...
    rec, _ = run_policy(p, other, prepare=False)        # ...but replays this one
    ref, _ = run_policy(data.PredictivePolicy(quantile=0.9), other, prepare=False)
    assert [r["action"] for r in rec] == [r["action"] for r in ref]


def test_model_makes_the_decision():
    """Scaling follows the model's forecast: a high forecast => scale up, low => hold/down."""
    class Fixed:
        context = 10
        def predict_upper(self, history): return self.value
    f = Fixed()
    p = data.PredictivePolicy(safety_margin=1.0, down_patience=2, forecaster=f)
    state = infra.initialize_system(3)
    f.value = 5200.0
    assert p.decide(1500, 3000, state) == 1             # needs 6 servers, has 3 -> up
    f.value = 900.0
    assert p.decide(1500, 3000, state) == 0             # needs 1, patience not reached
    assert p.decide(1500, 3000, state) == -1            # patience reached -> down


def test_ml_beats_baselines_over_several_seeds():
    ml, rx, st, inst = [], [], [], []
    for seed in (42, 43, 44):
        trace = make_traffic_trace(1440, seed)
        _, a = run_policy(data.PredictivePolicy(quantile=0.97), trace, 2)
        _, b = run_policy(data.ReactivePolicy(), trace, 2)
        _, c = run_policy(data.StaticPolicy(), trace, 4)
        ml.append(a["drop_pct"]); rx.append(b["drop_pct"]); st.append(c["drop_pct"]); inst.append(a["avg_instances"])
    assert np.mean(ml) < np.mean(rx) / 4
    assert np.mean(ml) < np.mean(st) / 4
    assert np.mean(inst) < infra.MAX_DB_CONNECTIONS


def test_quantile_is_a_cost_vs_drops_dial():
    trace = make_traffic_trace(1440, 42)
    _, low = run_policy(data.PredictivePolicy(quantile=0.7), trace, 2)
    _, high = run_policy(data.PredictivePolicy(quantile=0.99), trace, 2)
    assert low["avg_instances"] < high["avg_instances"]
    assert low["drop_pct"] > high["drop_pct"]


def test_extreme_quantiles_are_accepted():
    assert data.get_forecaster(1.0) is data.get_forecaster(0.999)


@pytest.fixture(scope="module")
def client():
    import app as flask_app
    return flask_app.app.test_client()


def test_api_simulate_exposes_ml_forecast(client):
    d = client.get("/api/simulate?ticks=200&seed=42").get_json()
    pred = d["policies"]["predictive"]
    assert pred["name"] == "Predictive (ML)"
    assert len(pred["forecast"]) == len(d["labels"])
    assert "forecast" not in d["policies"]["reactive"]


def test_api_tuning_grid(client):
    d = client.get("/api/tuning?ticks=200&seeds=1").get_json()
    assert len(d["rows"]) == 16
    assert {r["quantile"] for r in d["rows"]} == {0.70, 0.85, 0.90, 0.99}


def test_api_live_step_reports_forecast(client):
    client.post("/api/live/reset")
    s = client.post("/api/live/step", json={"steps": 3}).get_json()
    assert s["tick"] == 3 and s["forecast"] is not None