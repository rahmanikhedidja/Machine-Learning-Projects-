import numpy as np
import random

# grille 5x5
grid_size = 5
goal = (4,4)
alpha = 0.1
gamma = 0.9
episodes = 2000

# Q-table
Q = np.zeros((grid_size, grid_size, 4))  # 4 actions: up, down, left, right

def step(state, action):
    x, y = state
    if action == 0: x = max(0, x-1)
    if action == 1: x = min(grid_size-1, x+1)
    if action == 2: y = max(0, y-1)
    if action == 3: y = min(grid_size-1, y+1)
    new_state = (x,y)
    
    reward = 1 if new_state == goal else -0.01
    return new_state, reward

for _ in range(episodes):
    state = (0,0)
    while state != goal:
        action = random.randint(0,3)
        new_state, reward = step(state, action)
        Q[state][action] += alpha * (reward + gamma * np.max(Q[new_state]) - Q[state][action])
        state = new_state

print("Q-table entraînée :")
print(Q)
