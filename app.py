import itertools
import os
import random
import threading
from collections import deque

from flask import Flask, jsonify, request, send_from_directory

import infrastructure as infra
import traffic_and_ml as data
from main import Simulation, make_traffic_trace, run_policy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_FILE = "cloud_simulation_dashboard.html"

app = Flask(__name__)

MAX_TICKS = 43830        # one month of minutes
MAX_CHART_POINTS = 200   # long runs are bucketed so the charts stay readable
BURST_THRESHOLD = 3000   # baseline traffic never exceeds ~1600, so anything above is a burst

# Helpers


class BadRequest(Exception):
    pass


@app.errorhandler(BadRequest)
def _bad_request(err):
    return jsonify({"error": str(err)}), 400


def read_arg(name, cast, default, lo=None, hi=None):
    """Read a query-string parameter, convert it and range-check it."""
    raw = request.args.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = cast(raw)
    except ValueError:
        raise BadRequest(f"'{name}' must be a valid {cast.__name__}")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise BadRequest(f"'{name}' must be between {lo} and {hi}")
    return value


def bucketize(records, size):
    """Collapse `size` ticks into one chart point (max traffic, mean servers, summed drops,
    max ML forecast when the policy has one)."""
    if size == 1:
        return records
    out = []
    for i in range(0, len(records), size):
        chunk = records[i:i + size]
        out.append({
            "tick": chunk[0]["tick"],
            "traffic": max(r["traffic"] for r in chunk),
            "servers": sum(r["servers"] for r in chunk) / len(chunk),
            "dropped": sum(r["dropped"] for r in chunk),
            "forecast": (max(r["forecast"] for r in chunk)
                         if chunk[0]["forecast"] is not None else None),
        })
    return out


def round_summary(s):
    return {
        "drop_pct": round(s["drop_pct"], 3),
        "avg_instances": round(s["avg_instances"], 2),
        "overwhelmed_pct": round(s["overwhelmed_pct"], 2),
        "total_cost": round(s["total_cost"], 2),
        "dropped_requests": s["dropped_requests"],
        "total_requests": s["total_requests"],
    }


# Pages

@app.route("/")
def index():
    return send_from_directory(BASE_DIR, DASHBOARD_FILE)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


# Main dashboard


@app.route("/api/simulate")
def simulate():
    ticks = read_arg("ticks", int, 120, 10, MAX_TICKS)
    seed = read_arg("seed", int, 42)
    static_servers = read_arg("static_servers", int, 4, 1, infra.MAX_DB_CONNECTIONS)
    quantile = read_arg("quantile", float, 0.97, 0.5, 1.0)
    safety_margin = read_arg("safety_margin", float, 1.1, 0.5, 5.0)
    down_patience = read_arg("down_patience", int, 4, 1, 100)

    trace = make_traffic_trace(ticks, seed)

    runs = {
        "static": (data.StaticPolicy(), static_servers),
        "reactive": (data.ReactivePolicy(), 2),
        "predictive": (data.PredictivePolicy(
            quantile=quantile, safety_margin=safety_margin, down_patience=down_patience,
            capacity_per_server=infra.REQUESTS_PER_SERVER,
            max_servers=infra.MAX_DB_CONNECTIONS), 2),
    }

    bucket = max(1, -(-ticks // MAX_CHART_POINTS))   # ceil division
    policies, labels, traffic_series = {}, None, None
    for key, (policy, initial_servers) in runs.items():
        records, summary = run_policy(policy, trace, initial_servers)
        points = bucketize(records, bucket)
        if labels is None:
            labels = [p["tick"] for p in points]
            traffic_series = [p["traffic"] for p in points]
        policies[key] = {
            "name": policy.label,
            "instances": [round(p["servers"], 2) for p in points],
            "dropped": [p["dropped"] for p in points],
            "summary": round_summary(summary),
        }
        if points[0]["forecast"] is not None:   # ML policy: expose what the model predicted
            policies[key]["forecast"] = [round(p["forecast"]) for p in points]

    # Winner = fewest dropped requests; ties go to the cheaper (fewer instances) policy.
    winner = min(policies, key=lambda k: (policies[k]["summary"]["drop_pct"],
                                          policies[k]["summary"]["avg_instances"]))

    return jsonify({
        "config": {"ticks": ticks, "seed": seed, "static_servers": static_servers,
                   "quantile": quantile, "safety_margin": safety_margin,
                   "down_patience": down_patience},
        "bucket": bucket,
        "labels": labels,
        "traffic": traffic_series,
        "traffic_summary": {
            "peak": max(trace),
            "mean": round(sum(trace) / len(trace), 1),
            "burst_ticks": sum(1 for t in trace if t > BURST_THRESHOLD),
        },
        "policies": policies,
        "winner": winner,
    })



# Tuning


# Quantile is the ML model's own dial (each value is a separately trained model);
# safety margin and down patience are applied on top of its forecast.
GRID = {
    "quantile": [0.70, 0.85, 0.90, 0.99],
    "safety_margin": [1.0, 1.2],
    "down_patience": [2, 6],
}


@app.route("/api/tuning")
def tuning():
    ticks = read_arg("ticks", int, 1440, 60, 10000)
    n_seeds = read_arg("seeds", int, 3, 1, 10)
    base_seed = read_arg("seed", int, 42)
    max_drop = read_arg("max_drop", float, 1.0, 0.0, 100.0)

    traces = [make_traffic_trace(ticks, base_seed + i) for i in range(n_seeds)]

    # The model's forecasts depend only on the traffic and the quantile, not on
    # safety margin or patience, so each (quantile, trace) is forecast just once.
    forecasts = {
        q: [data.get_forecaster(q).predict_series(trace) for trace in traces]
        for q in GRID["quantile"]
    }

    rows = []
    for q, m, p in itertools.product(GRID["quantile"], GRID["safety_margin"],
                                     GRID["down_patience"]):
        drops, instances = [], []
        for trace, series in zip(traces, forecasts[q]):
            policy = data.PredictivePolicy(
                quantile=q, safety_margin=m, down_patience=p,
                capacity_per_server=infra.REQUESTS_PER_SERVER,
                max_servers=infra.MAX_DB_CONNECTIONS)
            policy.prepare(trace, series)
            _, s = run_policy(policy, trace, initial_servers=2, prepare=False)
            drops.append(s["drop_pct"])
            instances.append(s["avg_instances"])
        rows.append({
            "quantile": q, "safety_margin": m, "down_patience": p,
            "avg_drop_rate": round(sum(drops) / n_seeds, 3),
            "avg_instances": round(sum(instances) / n_seeds, 2),
        })

    # Best = cheapest configuration that meets the drop-rate target; if none
    # does, fall back to the configuration with the lowest drop rate.
    ok = [i for i, r in enumerate(rows) if r["avg_drop_rate"] <= max_drop]
    if ok:
        best = min(ok, key=lambda i: rows[i]["avg_instances"])
    else:
        best = min(range(len(rows)), key=lambda i: rows[i]["avg_drop_rate"])

    return jsonify({
        "rows": rows,
        "best_index": best,
        "target_met": bool(ok),
        "config": {"ticks": ticks, "seeds": n_seeds, "seed": base_seed, "max_drop": max_drop},
    })



# Live view


class LiveSession:
    WINDOW = 60   # ticks used for the "current" drop rate

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.rng = random.Random()
        self.sim = Simulation(data.PredictivePolicy(
            capacity_per_server=infra.REQUESTS_PER_SERVER,
            max_servers=infra.MAX_DB_CONNECTIONS))
        self.recent = deque(maxlen=2 * self.WINDOW)   # (traffic, dropped)
        self.last = None

    def step(self, n=1):
        for _ in range(n):
            traffic = data.generate_traffic(self.sim.tick, self.rng)
            self.last = self.sim.step(traffic)
            self.recent.append((self.last["traffic"], self.last["dropped"]))

    @staticmethod
    def _drop_pct(items):
        total = sum(t for t, _ in items)
        return 100.0 * sum(d for _, d in items) / total if total else 0.0

    def snapshot(self):
        s = self.sim.summary()
        recent = list(self.recent)
        current = recent[-self.WINDOW:]
        previous = recent[:-self.WINDOW]

        trend = "warming_up"
        if len(previous) >= self.WINDOW:
            now, before = self._drop_pct(current), self._drop_pct(previous)
            trend = "down" if now < before else "up" if now > before else "flat"

        status = "idle"
        if self.last:
            status = ("overloaded" if self.last["dropped"] > 0
                      else "scaling" if self.last["booting"] > 0 else "stable")

        return {
            "tick": self.sim.tick,
            "traffic": self.last["traffic"] if self.last else 0,
            "capacity": self.last["capacity"] if self.last else 0,
            "active_servers": self.sim.state["active_servers"],
            "target_servers": self.last["target_servers"] if self.last else self.sim.state["active_servers"],
            "window_drop_pct": round(self._drop_pct(current), 3),
            "trend": trend,
            "avg_instances": round(s["avg_instances"], 2),
            "total_cost": round(s["total_cost"], 2),
            "forecast": round(self.last["forecast"]) if self.last and self.last["forecast"] is not None else None,
            "status": status,
        }


LIVE = LiveSession()


@app.route("/api/live", methods=["GET"])
def live_state():
    with LIVE.lock:
        return jsonify(LIVE.snapshot())


@app.route("/api/live/step", methods=["POST"])
def live_step():
    body = request.get_json(silent=True) or {}
    try:
        steps = int(body.get("steps", 1))
    except (TypeError, ValueError):
        raise BadRequest("'steps' must be an integer")
    if not 1 <= steps <= 100:
        raise BadRequest("'steps' must be between 1 and 100")
    with LIVE.lock:
        LIVE.step(steps)
        return jsonify(LIVE.snapshot())


@app.route("/api/live/reset", methods=["POST"])
def live_reset():
    with LIVE.lock:
        LIVE.reset()
        return jsonify(LIVE.snapshot())


if __name__ == "__main__":
    data.warm_up()   # train the default ML model now so the first request is not slow
    app.run(host="127.0.0.1", port=5000, debug=True)