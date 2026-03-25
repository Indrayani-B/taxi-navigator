# evaluate.py
import gymnasium as gym
import time
from backend.agent import TaxiAgent

env   = gym.make("Taxi-v3", render_mode="human")
agent = TaxiAgent()
agent.load()
agent.epsilon = 0.0    # NO exploration, pure learned policy

ACTION_NAMES = ["South", "North", "East", "West", "Pickup", "Dropoff"]

print("🚕 Watching trained agent solve Taxi-v3...\n")
print("=" * 50)

total_rewards = []
total_steps   = []

for episode in range(5):         # watch 5 runs
    state, _ = env.reset()
    total_reward = 0
    steps        = 0

    print(f"\n🎬 Episode {episode + 1} starting...")

    while True:
        env.render()
        time.sleep(0.4)          # slow down so you can watch

        action                     = agent.choose_action(state)
        state, reward, done, _, _ = env.step(action)
        total_reward += reward
        steps        += 1

        print(f"  Step {steps:2d} | "
              f"Action: {ACTION_NAMES[action]:8s} | "
              f"Reward: {reward:4d} | "
              f"Total: {total_reward:5d}")

        if done:
            total_rewards.append(total_reward)
            total_steps.append(steps)
            print(f"\n  ✅ Solved! "
                  f"Reward = {total_reward} | "
                  f"Steps = {steps}")
            print("=" * 50)
            time.sleep(1.5)
            break

env.close()

# Summary
print(f"\n📊 Summary across 5 episodes:")
print(f"  Avg Reward : {sum(total_rewards)/len(total_rewards):.1f}")
print(f"  Avg Steps  : {sum(total_steps)/len(total_steps):.1f}")
print(f"  All Solved : {'✅ Yes!' if all(r > 0 for r in total_rewards) else '❌ No'}")