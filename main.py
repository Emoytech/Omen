import infrastructure as infra
import traffic_and_ml as data

def run_simulation(total_ticks):
    print("Starting sim")
    state = infra.initialize_system()
    for current_tick in range(total_ticks):
        current_traffic = data.generate_traffic(current_tick)
        current_capacity = infra.calculate_capacity(state)
        state = data.calculate_scorecard(current_traffic, current_capacity, state)
        action = data.make_scaling_decision(current_traffic, current_capacity)
        state = infra.apply_action(state, action, current_tick)
        state = infra.calculate_cost(state)

        if current_tick % 10 == 0:
            print(f"minute {current_tick:03d} | Traffic: {current_traffic:04d} |"
                  f"Capacity: {current_capacity:04d} |"
                  f"Servers: {state['active_servers']} | Action: {action}")

    print(f"Total minutes Simulated: {total_ticks}")
    print(f"Total Cost: ${state['total_cost']:.2f}")
    print(f"Total Dropped Requests: {state['dropped_requests']}")

if __name__=="__main__":
    run_simulation(43830) # number of min in a month