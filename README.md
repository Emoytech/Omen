# Intelligent Cloud Resource Management & Cost Optimization

An autoscaler where a **trained ML model makes the scaling decision**. It watches incoming requests, forecasts how high the load will get during the time a new server needs to boot, and orders servers early enough that requests aren't dropped, without paying for a maximum-size fleet.

## How the ML model is wired into the simulation

```
traffic (this tick) ──► PredictivePolicy ──► SurgeAwareForecaster (trained GBM, quantile loss)
                              │                      │
                              │   upper bound of max traffic over next boot_delay+1 ticks
                              ▼
              needed = ceil(forecast × safety_margin / 1000), clamped to [1, 40]
                              │
          compare with fleet (active + booting) ──► +1 / 0 / -1 ──► infrastructure.apply_action
```

|File|Role|
|---|---|
|`cloud_optimizer/model.py`|`SurgeAwareForecaster`: scikit-learn `HistGradientBoostingRegressor` (quantile loss). Features: recent loads, short-term differences, jump vs recent median, load one/two/three cycles ago (cycle length auto-detected, no clock needed).|
|`traffic_and_ml.py`|`get_forecaster(q)` trains one model per quantile on a recorded trace (seed 12345, kept apart from the dashboard seeds) and caches it. `PredictivePolicy` asks the model every tick and turns its forecast into an action.|
|`infrastructure.py`|The environment (unchanged rules). `BOOT_DELAY=3` and `COOLDOWN=5` are now named constants; the model's horizon is `BOOT_DELAY + 1`.|
|`main.py`|`Simulation` / `run_policy`. Records now include the model's forecast. CLI: `python main.py --policy ml\|reactive\|static --ticks N --seed S`.|
|`app.py` + `cloud_simulation_dashboard.html`|Flask dashboard. The load chart overlays the ML forecast, the tuning tab sweeps quantile / safety margin / patience, the live view shows the model's current forecast.|
|`cloud_optimizer/sim.py`, `policies.py`, `evaluate.py`, `tune.py`|The model team's original stand-alone simulator and benchmark (different traffic shape; kept as is).|

**Knobs.** `quantile` is the model's own cost-vs-drops dial (each value is a separately trained model). `safety_margin` and `down_patience` are applied on top of its forecast.

**No lookahead.** Every feature looks backwards only; `tests` check that rewriting the future of a trace does not change earlier forecasts. For long replays, `PredictivePolicy.prepare(trace)` computes the same forecasts in one batch call (about 20x faster than one call per tick); live use calls the model per tick.

## Results (this Flask simulation, measured on the final code)

|Run|Policy|Dropped|Avg servers|
|---|---|---|---|
|30 days (43,830 min, seed 3)|**ML (q=0.97, safety 1.1)**|**0.002 %**|6.94|
||Reactive threshold|3.76 %|4.22|
||Static, 4 servers|4.36 %|4.00|
|3 traces × 2,000 min|previous rolling-quantile heuristic|1.17 %|6.19|
||**ML (q=0.90, safety 1.0)**|**0.25 %**|**5.89**|
||**ML (q=0.97, safety 1.1)**|**0.10 %**|6.89|

Tuning grid (3 traces × 1,440 min): q=0.70 → ~2.5–3.4 servers but 7–10 % dropped; q=0.85 → ~5–6 servers, 0.4–2.7 %; q=0.90 / 0.99 → ~6 servers, 0.2–0.9 %. Open the _Tuning & Opt_ tab to re-run it.

## Things to know

- **Burst onset cannot be predicted here.** Bursts are an independent 5 % coin flip every minute, so no model can see one coming. What the model learns is how likely a burst is within the next 4 minutes and how big it would be; the quantile decides whether the fleet is sized for it (about 6 servers) or not.
- **Short runs look worse than long ones.** The fleet starts at 2 servers and the environment adds one server per 5-minute cooldown, so reaching 6 takes ~20 minutes. In the default 120-minute dashboard run that ramp-up dominates the drop rate (≈3.8 % for ML). Over a month it is negligible (0.002 %).
- **Safety margin 1.1 costs a server.** The largest possible load is ~5,700, so 6 servers already suffice; with margin 1.1 the model asks for 7. Margin 1.0 is the better default for this traffic.
- Cost in `infrastructure.calculate_cost` bills only active servers, not booting ones.

## Run

```bash
pip install -r requirements.txt
python app.py                      # dashboard at http://127.0.0.1:5000 (trains the model at start, ~2 s)
python main.py --policy ml         # CLI month-long run
python -m pytest -q                # test_basic.py (stand-alone sim) + test_integration.py (this simulation)
```

## Status
Complete / not actively maintained. Built for a competition. But feel free to add PRs.
