REQUESTS_PER_SERVER = 1000   # one server can handle a max of 1000 requests
MAX_DB_CONNECTIONS = 40      # downstream bottleneck
BOOT_DELAY = 3               # ticks before a newly ordered server serves traffic
COOLDOWN = 5                 # ticks between two scaling actions (prevents flapping)


def initialize_system(active_servers=2):
    return{
        "active_servers": active_servers,
        "booting_servers": [],
        "total_cost": 0.0,
        "cooldown_until": 0,
        "dropped_requests": 0
    }


def calculate_capacity(state):
    effective_servers = min(state["active_servers"], MAX_DB_CONNECTIONS)
    return effective_servers*REQUESTS_PER_SERVER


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
            state["booting_servers"].append({"ready_at_tick": current_tick + BOOT_DELAY})
            state["cooldown_until"] = current_tick + COOLDOWN

        elif (action == -1) and (state["active_servers"] > 1):
            state["active_servers"] -= 1
            state["cooldown_until"] = current_tick + COOLDOWN

    return state


def calculate_cost(state):
    state["total_cost"] += (state["active_servers"] * 0.05)
    return state