# train.py
import gymnasium as gym
from tqdm import tqdm
from backend.agent import TaxiAgent
from backend.config import *
import numpy as np
import os

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

env   = gym.make("Taxi-v3")
agent = TaxiAgent()

rewards_log = []
steps_log   = []
success_log = []

print("🚕 Training started...\n")

for episode in tqdm(range(TOTAL_EPISODES)):
    state, _ = env.reset()
    total_reward = 0
    steps        = 0
    success      = False

    for _ in range(MAX_STEPS):
        action                         = agent.choose_action(state)
        next_state, reward, done, _, _ = env.step(action)

        agent.learn(state, action, reward, next_state)

        state         = next_state
        total_reward += reward
        steps        += 1

        if done:
            success = True
            break

    agent.decay_epsilon()
    rewards_log.append(total_reward)
    steps_log.append(steps)
    success_log.append(1 if success else 0)

    # Print progress every 1000 episodes
    if (episode + 1) % 1000 == 0:
        avg_reward   = np.mean(rewards_log[-1000:])
        avg_steps    = np.mean(steps_log[-1000:])
        success_rate = np.mean(success_log[-1000:]) * 100
        tqdm.write(
            f"Episode {episode+1:5d} | "
            f"Avg Reward: {avg_reward:6.1f} | "
            f"Avg Steps: {avg_steps:5.1f} | "
            f"Success: {success_rate:.1f}% | "
            f"ε: {agent.epsilon:.3f}"
        )

agent.save()
np.save("models/rewards.npy", rewards_log)
np.save("models/steps.npy",   steps_log)
print("\n🎉 Training Complete!")