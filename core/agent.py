# agent.py
import numpy as np
from core.config import *

class TaxiAgent:
    def __init__(self):
        # 500 states x 6 actions, all zeros
        self.q_table = np.zeros([500, 6])
        self.epsilon = EPSILON

    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(6)        # EXPLORE
        return np.argmax(self.q_table[state])  # EXPLOIT

    def learn(self, state, action, reward, next_state):
        current_q = self.q_table[state, action]
        best_next = np.max(self.q_table[next_state])

        # Bellman equation
        new_q = current_q + ALPHA * (
                    reward + GAMMA * best_next - current_q
                )
        self.q_table[state, action] = new_q

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_MIN,
                           self.epsilon * EPSILON_DECAY)

    def save(self, path="models/q_table.npy"):
        np.save(path, self.q_table)
        print("✅ Q-table saved!")

    def load(self, path="models/q_table.npy"):
        self.q_table = np.load(path)
        print("✅ Q-table loaded!")
 


# **Quick explanation of what each method does:**
# __init__       → Creates empty Q-table (all zeros)
# choose_action  → Explore randomly OR exploit learned knowledge
# learn          → Updates Q-table using Bellman equation
# decay_epsilon  → Reduces exploration after every episode
# save/load      → Store and retrieve learned Q-table