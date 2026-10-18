import math
import random

def generate_traffic(tick):
    base_traffic = 1500+100*math.sin(tick/10) #base traffic min 500 max 1500
    noise = random.uniform(-100, 100) #adding some fluctuations
    burst = 0
    if random.random() < 0.05: #5% chance of random burst
        burst = 4000
    return max(0, int(base_traffic+noise+burst))#To ensure traffic ain't -ve


def calculate_scorecard(traffic, capacity, state):
    dropped = max(0, traffic - capacity)
    state["dropped_requests"] += dropped

    idle = max(0, capacity - traffic)

    return state


def make_scaling_decision(traffic, capacity):
    #temp until ML is ready
    utilization_percentage = traffic / capacity if capacity > 0 else 1.0

    if utilization_percentage > 0.85:
        return 1  # over 85% CPU, scale up
    elif utilization_percentage < 0.30:
        return -1 # under 30% CPU, scale down
    else:
        return 0
