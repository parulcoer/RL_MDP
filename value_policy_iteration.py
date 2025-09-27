import numpy as np

# Define the gridworld environment
# 0-15 states, where 15 is the goal
# 0 is the start state, 15 is the goal state
# Actions: 0=up, 1=right, 2=down, 3=left
# All other states give -1 reward for any action, goal state gives 0
# State 15 is the goal
# State 0 is the top-left, 15 is the bottom-right

GRID_SIZE = 4
TERMINAL_STATE = 15
GAMMA = 0.9

def get_next_state(s, a):
    row, col = s // GRID_SIZE, s % GRID_SIZE
    if a == 0:  # up
        row = max(0, row - 1)
    elif a == 1:  # right
        col = min(GRID_SIZE - 1, col + 1)
    elif a == 2:  # down
        row = min(GRID_SIZE - 1, row + 1)
    elif a == 3:  # left
        col = max(0, col - 1)
    return row * GRID_SIZE + col

def get_reward(s, s_next):
    if s_next == TERMINAL_STATE:
        return 0
    return -1

# Value Iteration
def value_iteration():
    V = np.zeros(GRID_SIZE * GRID_SIZE)
    while True:
        delta = 0
        new_V = np.copy(V)
        for s in range(GRID_SIZE * GRID_SIZE):
            if s == TERMINAL_STATE:
                continue
            
            q_values = []
            for a in range(4):
                s_next = get_next_state(s, a)
                reward = get_reward(s, s_next)
                q_value = reward + GAMMA * V[s_next]
                q_values.append(q_value)
            
            new_V[s] = max(q_values)
            delta = max(delta, abs(new_V[s] - V[s]))
        
        V = new_V
        if delta < 1e-4:
            break
    
    # Extract optimal policy
    policy = np.zeros(GRID_SIZE * GRID_SIZE, dtype=int)
    for s in range(GRID_SIZE * GRID_SIZE):
        if s == TERMINAL_STATE:
            continue
        q_values = []
        for a in range(4):
            s_next = get_next_state(s, a)
            reward = get_reward(s, s_next)
            q_value = reward + GAMMA * V[s_next]
            q_values.append(q_value)
        policy[s] = np.argmax(q_values)
    
    return V, policy

# Policy Iteration
def policy_iteration():
    policy = np.random.randint(4, size=GRID_SIZE * GRID_SIZE)
    V = np.zeros(GRID_SIZE * GRID_SIZE)
    
    while True:
        # 1. Policy Evaluation
        while True:
            delta = 0
            new_V = np.copy(V)
            for s in range(GRID_SIZE * GRID_SIZE):
                if s == TERMINAL_STATE:
                    continue
                a = policy[s]
                s_next = get_next_state(s, a)
                reward = get_reward(s, s_next)
                new_V[s] = reward + GAMMA * V[s_next]
                delta = max(delta, abs(new_V[s] - V[s]))
            V = new_V
            if delta < 1e-4:
                break
        
        # 2. Policy Improvement
        policy_stable = True
        new_policy = np.copy(policy)
        for s in range(GRID_SIZE * GRID_SIZE):
            if s == TERMINAL_STATE:
                continue
            old_action = policy[s]
            
            q_values = []
            for a in range(4):
                s_next = get_next_state(s, a)
                reward = get_reward(s, s_next)
                q_value = reward + GAMMA * V[s_next]
                q_values.append(q_value)
            
            new_action = np.argmax(q_values)
            new_policy[s] = new_action
            
            if old_action != new_action:
                policy_stable = False
        
        policy = new_policy
        if policy_stable:
            break
    
    return V, policy

if __name__ == "__main__":
    print("--- Value Iteration ---")
    optimal_V_vi, optimal_policy_vi = value_iteration()
    print("Optimal Value Function:")
    print(np.round(optimal_V_vi.reshape(GRID_SIZE, GRID_SIZE), 2))
    print("\nOptimal Policy (0=up, 1=right, 2=down, 3=left):")
    print(optimal_policy_vi.reshape(GRID_SIZE, GRID_SIZE))

    print("\n--- Policy Iteration ---")
    optimal_V_pi, optimal_policy_pi = policy_iteration()
    print("Optimal Value Function:")
    print(np.round(optimal_V_pi.reshape(GRID_SIZE, GRID_SIZE), 2))
    print("\nOptimal Policy (0=up, 1=right, 2=down, 3=left):")
    print(optimal_policy_pi.reshape(GRID_SIZE, GRID_SIZE))
