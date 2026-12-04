# Google: deterministic rl gridmap tutorial
#  
# This example shows a deterministic Reinforcement Learning (RL) 
# strategy to solve the gridmap traversal problem using
# the "Tabular Q-Learning" approach.
#
# Miguel Torres-Torriti (c) 2026.12.01

import numpy as np


class DeterministicGridWorld:

  def __init__(self, size=4):
    self.size = size
    self.start = (0, 0)
    self.goal = (3, 3)
    self.traps = [(1, 1), (2, 3)]
    self.state = self.start

  def reset(self):
    self.state = self.start
    return self._state_to_idx(self.state)

  def _state_to_idx(self, pos):
    return pos[0] * self.size + pos[1]

  def step(self, action):
    r, c = self.state

    # Deterministic movement (clamped to grid boundaries)
    if action == 0:  # Up
      r = max(0, r - 1)
    elif action == 1:  # Down
      r = min(self.size - 1, r + 1)
    elif action == 2:  # Left
      c = max(0, c - 1)
    elif action == 3:  # Right
      c = min(self.size - 1, c + 1)

    self.state = (r, c)

    # Check terminal conditions and assign rewards
    if self.state == self.goal:
      return self._state_to_idx(self.state), 10.0, True
    elif self.state in self.traps:
      return self._state_to_idx(self.state), -10.0, True
    else:
      return self._state_to_idx(self.state), -1.0, False
      
env = DeterministicGridWorld(size=4)
n_states = env.size * env.size
n_actions = 4

# Initialize Q-table with zeros
Q = np.zeros((n_states, n_actions))

# Hyperparameters
gamma = 0.9
epsilon = 1.0
epsilon_decay = 0.995
min_epsilon = 0.01
episodes = 500

for ep in range(episodes):
  state = env.reset()
  done = False

  while not done:
    # Epsilon-greedy action selection
    if np.random.rand() < epsilon:
      action = np.random.randint(n_actions)
    else:
      action = np.argmax(Q[state])

    next_state, reward, done = env.step(action)

    # Deterministic Bellman update (alpha = 1)
    best_next_q = 0 if done else np.max(Q[next_state])
    Q[state, action] = reward + gamma * best_next_q

    state = next_state

  # Decay exploration rate
  epsilon = max(min_epsilon, epsilon * epsilon_decay)

# Visualize the learned optimal policy
action_symbols = {0: "↑", 1: "↓", 2: "←", 3: "→"}
print("Learned Optimal Policy:")
for r in range(env.size):
  row_str = ""
  for c in range(env.size):
    if (r, c) == env.goal:
      row_str += " G "
    elif (r, c) in env.traps:
      row_str += " X "
    else:
      best_a = np.argmax(Q[r * env.size + c])
      row_str += f" {action_symbols[best_a]} "
  print(row_str)