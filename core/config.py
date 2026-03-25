# config.py

# Training
TOTAL_EPISODES = 10000
MAX_STEPS      = 200

# Q-Learning Hyperparameters
ALPHA          = 0.1      # learning rate
GAMMA          = 0.99     # discount factor

# Exploration
EPSILON        = 1.0      # start (100% random)
EPSILON_MIN    = 0.01     # floor (1% random)
EPSILON_DECAY  = 0.995    # decay per episode