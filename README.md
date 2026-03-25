# 🚕📍Taxi Navigator — Reinforcement Learning with Q-Learning

A beginner-friendly Reinforcement Learning project where an agent learns to navigate a 5x5 grid, pick up a passenger, and drop them off at the correct destination — purely through trial and error using Q-Learning.

---

## What is This Project?

This project implements **Tabular Q-Learning** on OpenAI Gymnasium's `Taxi-v3` environment. The agent starts with zero knowledge and learns the optimal policy after thousands of episodes of exploration and exploitation.

No neural networks. No pretrained models. Just a Q-table and the Bellman equation.

---

## Results ✨

| Metric | Untrained Agent | Trained Agent |
|---|---|---|
| Avg Reward | -200 | +7.4 |
| Avg Steps | 200 | ~13 |
| Success Rate | ~10% | 100% |
| Episodes to Converge | — | ~2000 |

The agent converged to a 100% success rate by episode 2000 and maintained it through episode 10,000.

---

## Environment — Taxi-v3

```
+---------+
|R: | : :G|
| : | : : |
| : : : : |
| | : | : |
|Y| : |B: |
+---------+
```

- **Grid**: 5x5 (25 taxi positions)
- **State Space**: 500 states (25 positions x 5 passenger locations x 4 destinations)
- **Action Space**: 6 actions (South, North, East, West, Pickup, Dropoff)
- **Reward**: +20 for correct dropoff, -1 per step, -10 for illegal pickup/dropoff

---

## Core Concept — Q-Learning

Q-Learning is a model-free, off-policy RL algorithm. The agent maintains a Q-table of size `[500 x 6]` and updates it using the **Bellman Equation**:

```
Q(s, a) <- Q(s, a) + alpha * [r + gamma * max(Q(s', a')) - Q(s, a)]
```

Where:
- `alpha` = learning rate (how fast to update)
- `gamma` = discount factor (how much future rewards matter)
- `r` = immediate reward
- `s'` = next state

### Exploration vs Exploitation (Epsilon-Greedy)

```
if random() < epsilon:
    action = random          # EXPLORE
else:
    action = argmax(Q[s])    # EXPLOIT

Epsilon decays from 1.0 -> 0.01 over training
```

---

## Project Structure


```
taxi-navigator/
├── app.py                 # 🚕 Streamlit web app (interactive RL demo)
├── README.md              # 📄 Project documentation
├── requirements.txt       # 📦 Dependencies
├── .gitignore             # 🚫 Ignored files

├── core/                  # 🧠 Core RL logic
│   ├── agent.py           # Q-Learning agent (Q-table, learning logic)
│   └── config.py          # Hyperparameters (alpha, gamma, epsilon)

├── scripts/               # ⚙️ Training & analysis scripts
│   ├── train.py           # Training loop
│   ├── evaluate.py        # Run trained agent in terminal
│   ├── plot.py            # Plot learning curves
│   └── analyze.py         # Q-table visualization & insights

├── models/                # 💾 Saved model
│   └── q_table.npy        # Trained Q-table (used by app)

└── results/               # 📊 Generated outputs (optional)
    ├── training_curves.png
    └── q_table_analysis.png
```


---

## Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| Total Episodes | 10,000 | Number of training runs |
| Max Steps | 200 | Max steps per episode |
| Alpha | 0.1 | Learning rate |
| Gamma | 0.99 | Discount factor |
| Epsilon Start | 1.0 | 100% exploration initially |
| Epsilon Min | 0.01 | Minimum exploration floor |
| Epsilon Decay | 0.995 | Decay rate per episode |

---

## Setup & Installation

**Requirements**: Python 3.10 or 3.11

```bash
# 1. Clone the repo
# git clone https://github.com/Indrayani-B/taxi-navigator.git
# cd taxi-navigator

# 2. Create virtual environment
python -m venv proj_env

# 3. Activate it
# Windows:
proj_env\Scripts\activate
# Mac/Linux:
source proj_env/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

---

## How to Run

### Step 1 — Train the Agent
```bash
python train.py
```
Trains for 10,000 episodes. Takes about 5 seconds. Saves `q_table.npy` on completion.

### Step 2 — Plot Learning Curves
```bash
python plot.py
```
Generates reward and steps curves saved to `results/training_curves.png`.

### Step 3 — Watch the Trained Agent Live
```bash
python evaluate.py
```
Renders the agent solving 5 episodes live in your terminal. Taxi moves step by step.

### Step 4 — Analyze the Q-Table
```bash
python analyze.py
```
Prints Q-table stats, best actions per state, and saves heatmap to `results/q_table_analysis.png`.

---

## Training Progress

```
Episode  1000 | Avg Reward: -165.2 | Avg Steps:  90.5 | Success:  78.9% | e: 0.010
Episode  2000 | Avg Reward:    4.7 | Avg Steps:  15.8 | Success: 100.0% | e: 0.010
Episode  5000 | Avg Reward:    7.4 | Avg Steps:  13.3 | Success: 100.0% | e: 0.010
Episode 10000 | Avg Reward:    7.4 | Avg Steps:  13.2 | Success: 100.0% | e: 0.010
```

---

## Key Learnings

- The agent learns purely from reward signals — no hardcoded rules or human guidance
- Epsilon decay is critical — without it the agent never stops exploring and never converges
- The Q-table converges fast on small environments — 2000 episodes was enough for 100% success
- Tabular Q-Learning does not scale to large state spaces — that is where Deep Q-Networks (DQN) come in

---

## Dependencies

```
gymnasium==0.29.1
numpy==1.26.4
matplotlib==3.8.4
seaborn==0.13.2
tqdm==4.66.4
```

---

## Possible Extensions

- Implement SARSA and compare convergence with Q-Learning
- Add a decay schedule comparison (linear vs exponential)
- Build a custom maze environment and apply the same agent
- Scale up to Deep Q-Network (DQN) with a neural network replacing the Q-table

---

## References

- [Gymnasium Taxi-v3 Documentation](https://gymnasium.farama.org/environments/toy_text/taxi/)
- [Q-Learning — Sutton & Barto, Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- [Bellman Equation — Wikipedia](https://en.wikipedia.org/wiki/Bellman_equation)

---

## Author

Built as a beginner RL project to understand Q-Learning from scratch.