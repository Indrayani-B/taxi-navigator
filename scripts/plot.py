# plot.py
import numpy as np
import matplotlib.pyplot as plt
import os

rewards = np.load("models/rewards.npy")
steps   = np.load("models/steps.npy")

def smooth(data, window=200):
    return np.convolve(data,
                       np.ones(window) / window,
                       mode='valid')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("🚕 Taxi Agent – Training Progress",
             fontsize=14, fontweight='bold')

# Reward curve
axes[0].plot(smooth(rewards), color='steelblue', linewidth=2)
axes[0].set_title("Average Reward per Episode")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Reward")
axes[0].axhline(y=8, color='green',
                linestyle='--', label='Target (~8)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Steps curve
axes[1].plot(smooth(steps), color='coral', linewidth=2)
axes[1].set_title("Steps per Episode")
axes[1].set_xlabel("Episode")
axes[1].set_ylabel("Steps")
axes[1].axhline(y=13, color='green',
                linestyle='--', label='Optimal (~13)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
os.makedirs("results", exist_ok=True)
plt.savefig("results/training_curves.png", dpi=150)
plt.show()
print("📊 Plot saved to results/training_curves.png")