def initialize_system():
    return{
        "active_servers": 2,
        "booting_servers": [],
        "total_cost": 0.0,
        "cooldown_until": 0,
        "dropped_requests": 0
    }


def calculate_capacity(state):
    max_db_connections = 40 #Downstream bottleneck
    effective_servers = min(state["active_servers"], max_db_connections)
    return effective_servers*1000 #one server can handle a max of 1000 requests


def apply_action(state, action, current_tick):
    remaining_booting = []
    for server in state["booting_servers"]:
        if server["ready_at_tick"] <= current_tick:
            state["active_servers"] += 1 # once server finishes booting it would move to active
        else:
            remaining_booting.append(server)
    state["booting_servers"] = remaining_booting
    # To prevent fluctuations when a ml model is applied
    if current_tick >= state["cooldown_until"]:
        if action == 1:
            state["booting_servers"].append({"ready_at_tick": current_tick + 3})
            state["cooldown_until"] = current_tick + 5

        elif (action == -1) and (state["active_servers"] > 1):  
            state["active_servers"] -= 1                        
            state["cooldown_until"] = current_tick +5

    return state


def calculate_cost(state):
    state["total_cost"] += (state["active_servers"] * 0.05)
    return state