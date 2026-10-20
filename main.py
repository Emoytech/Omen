import argparse
import random

import infrastructure as infra
import traffic_and_ml as data


class Simulation:
    """One policy running against the infrastructure, advanced one tick at a time.

    The order of operations inside step() is the same as the original loop:
    traffic -> capacity -> scorecard -> decision -> apply_action -> cost.
    """

    def __init__(self, policy, initial_servers=2):
        self.policy = policy
        self.state = infra.initialize_system(initial_servers)
        self.tick = 0
        self.total_traffic = 0
        self.instance_ticks = 0      # sum of active servers over all ticks
        self.overwhelmed_ticks = 0   # ticks where traffic > capacity

    def step(self, traffic):
        state = self.state
        active_before = state["active_servers"]
        capacity = infra.calculate_capacity(state)

        dropped_before = state["dropped_requests"]
        state = data.calculate_scorecard(traffic, capacity, state)
        dropped = state["dropped_requests"] - dropped_before

        action = self.policy.decide(traffic, capacity, state)
        state = infra.apply_action(state, action, self.tick)
        state = infra.calculate_cost(state)
        self.state = state

        self.total_traffic += traffic
        self.instance_ticks += active_before
        if dropped > 0:
            self.overwhelmed_ticks += 1

        record = {
            "tick": self.tick,
            "traffic": traffic,
            "capacity": capacity,
            "servers": active_before,                      # servers that served this tick
            "target_servers": state["active_servers"] + len(state["booting_servers"]),
            "booting": len(state["booting_servers"]),
            "action": action,
            "dropped": dropped,
            "total_cost": state["total_cost"],
            # What the ML model predicted this tick (None for non-ML policies)
            "forecast": getattr(self.policy, "last_forecast", None),
        }
        self.tick += 1
        return record

    def summary(self):
        ticks = max(self.tick, 1)
        total = max(self.total_traffic, 1)
        return {
            "ticks": self.tick,
            "total_requests": self.total_traffic,
            "dropped_requests": self.state["dropped_requests"],
            "drop_pct": 100.0 * self.state["dropped_requests"] / total,
            "avg_instances": self.instance_ticks / ticks,
            "overwhelmed_pct": 100.0 * self.overwhelmed_ticks / ticks,
            "total_cost": self.state["total_cost"],
        }


def make_traffic_trace(total_ticks, seed=None):
    """Pre-generate one traffic trace so several policies can be compared fairly."""
    rng = random.Random(seed)
    return [data.generate_traffic(t, rng) for t in range(total_ticks)]


def run_policy(policy, trace, initial_servers=2, prepare=True):
    """Run a policy over a whole trace. Returns (per-tick records, summary).

    ML policies can batch their forecasts for a recorded trace (`prepare`); the
    forecast at each tick still only uses traffic up to that tick. Pass
    prepare=False if the policy was already prepared by the caller.
    """
    if prepare and hasattr(policy, "prepare"):
        policy.prepare(trace)
    sim = Simulation(policy, initial_servers)
    records = [sim.step(traffic) for traffic in trace]
    return records, sim.summary()


POLICIES = {
    "ml": lambda: data.PredictivePolicy(),
    "reactive": lambda: data.ReactivePolicy(),
    "static": lambda: data.StaticPolicy(),
}


def run_simulation(total_ticks, policy_name="ml", seed=None):
    """CLI run of one policy over a fresh trace, printed every 10 minutes."""
    policy = POLICIES[policy_name]()
    print(f"Starting sim ({policy.label})")
    trace = make_traffic_trace(total_ticks, seed)
    records, summary = run_policy(policy, trace)

    for r in records:
        if r["tick"] % 10 == 0:
            line = (f"minute {r['tick']:05d} | Traffic: {r['traffic']:04d} | "
                    f"Capacity: {r['capacity']:04d} | "
                    f"Servers: {r['servers']} | Action: {r['action']:+d}")
            if r["forecast"] is not None:
                line += f" | ML forecast: {r['forecast']:.0f}"
            print(line)

    print(f"Total minutes Simulated: {total_ticks}")
    print(f"Total Cost: ${summary['total_cost']:.2f}")
    print(f"Total Dropped Requests: {summary['dropped_requests']} ({summary['drop_pct']:.2f}%)")
    print(f"Average servers: {summary['avg_instances']:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run one scaling policy over a simulated traffic trace.")
    ap.add_argument("--ticks", type=int, default=43830, help="minutes to simulate (default: one month)")
    ap.add_argument("--policy", choices=sorted(POLICIES), default="ml")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run_simulation(args.ticks, args.policy, args.seed)