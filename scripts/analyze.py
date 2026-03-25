# analyze.py
import numpy as np
import matplotlib.pyplot as plt
import os

q_table = np.load("models/q_table.npy")

ACTION_NAMES = ["South", "North", "East", "West", "Pickup", "Dropoff"]
ACTION_ARROWS = ["↓", "↑", "→", "←", "P", "D"]

print("=" * 55)
print("        🧠 Q-TABLE ANALYSIS — Taxi Navigator")
print("=" * 55)

# ── 1. Basic Stats ──────────────────────────────────────────
print("\n📊 Basic Stats:")
print(f"  Q-table shape     : {q_table.shape}  (500 states x 6 actions)")
print(f"  Non-zero entries  : {np.count_nonzero(q_table)} / {q_table.size}")
print(f"  Max Q-value       : {q_table.max():.2f}")
print(f"  Min Q-value       : {q_table.min():.2f}")
print(f"  Mean Q-value      : {q_table.mean():.2f}")

# ── 2. Best Action Per State (sample) ───────────────────────
print("\n🗺️  Best Action for First 20 States:")
print(f"  {'State':>6} | {'Best Action':^12} | {'Q-Value':>8}")
print(f"  {'-'*6}-+-{'-'*12}-+-{'-'*8}")
for state in range(20):
    best_action = np.argmax(q_table[state])
    best_value  = np.max(q_table[state])
    print(f"  {state:>6} | {ACTION_NAMES[best_action]:^12} | {best_value:>8.2f}")

# ── 3. Action Distribution ───────────────────────────────────
print("\n🎯 Most Preferred Actions Across All States:")
best_actions = np.argmax(q_table, axis=1)
for i, name in enumerate(ACTION_NAMES):
    count = np.sum(best_actions == i)
    bar   = "█" * (count // 5)
    print(f"  {name:>8} ({i}) | {bar:30s} {count:4d} states")

# ── 4. Heatmap — Max Q-value per state ──────────────────────
print("\n📊 Generating Q-value heatmap...")

# Max Q-value for each state (agent's confidence)
max_q_per_state = np.max(q_table, axis=1)          # shape (500,)

# Reshape to 25x20 for visualization (500 = 25 taxi pos x 20 combos)
heatmap_data = max_q_per_state.reshape(25, 20)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Taxi Navigator - Q-Table Analysis",
             fontsize=14, fontweight='bold')

# Heatmap
im = axes[0].imshow(heatmap_data, cmap='RdYlGn', aspect='auto')
axes[0].set_title("Max Q-Value per State\n(Green = Confident, Red = Uncertain)")
axes[0].set_xlabel("Passenger & Destination Combos")
axes[0].set_ylabel("Taxi Position (0-24)")
plt.colorbar(im, ax=axes[0])

# Action distribution bar chart
action_counts = [np.sum(best_actions == i) for i in range(6)]
colors = ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860']
bars = axes[1].bar(ACTION_NAMES, action_counts, color=colors, edgecolor='white')
axes[1].set_title("Most Preferred Action per State\n(What agent learned to do most)")
axes[1].set_xlabel("Action")
axes[1].set_ylabel("Number of States")
axes[1].grid(True, alpha=0.3, axis='y')

for bar, count in zip(bars, action_counts):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 str(count),
                 ha='center', fontweight='bold')

plt.tight_layout()
os.makedirs("results", exist_ok=True)
plt.savefig("results/q_table_analysis.png", dpi=150)
plt.show()

print("✅ Heatmap saved to results/q_table_analysis.png")
print("\n✅ Analysis Complete!")
print("=" * 55)