# app.py
import streamlit as st
import numpy as np
import gymnasium as gym
import sys, os, time
import base64
from PIL import Image
import io
from core.agent import TaxiAgent

ACTION_NAMES = ["South","North","East","West","Pickup","Dropoff"]

st.set_page_config(
    page_title = "Taxi Navigator",
    page_icon  = "🚕",
    layout     = "wide"
)
st.markdown("""
<style>
.stApp { background-color: #020a20 !important; }

[data-testid="stSidebar"] {
    background-color: #caae0f !important;
    border-right: 1px solid #a89000 !important;
}

/* All sidebar text default */
[data-testid="stSidebar"] * {
    color: #181515 !important;
}

/* ── Stats heading ── */
[data-testid="stSidebar"] h3 {
    font-size: 22px !important;
    font-weight: 700 !important;
    color: #020a20 !important;
}

/* ── Table ── */
[data-testid="stSidebar"] table {
    background: #0a1628 !important;
    border: 1px solid #1a2a4a !important;
    width: 100% !important;
}
[data-testid="stSidebar"] th {
    background: #0f2040 !important;
    color: #f5c518 !important;
    padding: 8px 12px !important;
    font-size: 15px !important;
}
/* Metric column text → white */
[data-testid="stSidebar"] td:first-child {
    color: #ffffff !important;
    padding: 8px 12px !important;
    font-size: 14px !important;
}
/* Value column text → white, no box */
[data-testid="stSidebar"] td:last-child {
    color: #ffffff !important;
    padding: 8px 12px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
}
/* Remove white box from code */
[data-testid="stSidebar"] code {
    background: transparent !important;
    border: none !important;
    color: #ffffff !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    padding: 0 !important;
    box-shadow: none !important;
}

/* ── Speed label ── */
[data-testid="stSidebar"] .stSlider label p {
    font-size: 22px !important;
    font-weight: 700 !important;
    color: #020a20 !important;
}

 
 
/* Red thumb pointer */
[data-testid="stSidebar"] .stSlider span {
     
    border-color: #ff4444 !important;
}

/* ── Divider ── */
[data-testid="stSidebar"] hr {
    border-color: #a89000 !important;
}

/* ── Log ── */
[data-testid="stSidebar"] pre {
    background: #0a1628 !important;
    border: 1px solid #1a2a4a !important;
    border-radius: 8px !important;
    color: #e8eaf0 !important;
    font-size: 12px !important;
}
</style>
""", unsafe_allow_html=True)
 
st.markdown("""
    <h1 style='text-align:center; color:#f5c518;
               font-family:monospace; letter-spacing:3px;'>
        🚕 TAXI NAVIGATOR
    </h1>
    <p style='text-align:center; color:#888; margin-top:-10px;'>
        Q-Learning Agent · Taxi-v3 · Trained from scratch
    </p>
    <hr style='border-color:#2a2d3a;'/>
""", unsafe_allow_html=True)

# ── Load agent once (cached) ──────────────────────────────────
@st.cache_resource
def load_agent():
    agent = TaxiAgent()
    agent.load(os.path.join(
        os.path.dirname(__file__),
        "models/q_table.npy"
    ))
    agent.epsilon = 0.0
    return agent

@st.cache_resource
def load_env():
    return gym.make("Taxi-v3", render_mode="rgb_array")

agent = load_agent()
env   = load_env()

# ── Sidebar — stats, controls, log ───────────────────────────
with st.sidebar:
    st.markdown("### 📊 Stats")
    stat_placeholder = st.empty()     # ← stats update in place
    st.markdown("---")
    speed = st.slider("📍 Speed (ms per step)", 100, 1000, 400, 100)
    st.markdown("---")

    b1, b2    = st.columns(2)
    start_btn = b1.button("⚡ Auto Run", use_container_width=True, type="primary")
    reset_btn = b2.button("↺ Reset",    use_container_width=True)
    step_btn  = st.button("▶ One Step", use_container_width=True)
    st.markdown("---")
    log_placeholder = st.empty()       # ← log updates in place

# ── Main area — game frame only ───────────────────────────────
frame_placeholder = st.empty()      # ← only this updates, no blink

# ── Helper to render frame ────────────────────────────────────
def show_frame():

    frame = env.render()
    img   = Image.fromarray(frame)

    # Convert to base64
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    # Centered HTML image
    frame_placeholder.markdown(f"""
        <div style="display:flex; justify-content:center; align-items:center;">
            <img src="data:image/png;base64,{b64}"
                 width="600"
                 style="border-radius:8px;"/>
        </div>
    """, unsafe_allow_html=True)

def show_stats(steps, total_reward, episode, solved, last_action):
    stat_placeholder.markdown(f"""
    | Metric  | Value |
    |---------|-------|
    | 👣 Steps   | `{steps}` |
    | 💰 Reward  | `{total_reward}` |
    | 🎬 Episode | `{episode}` |
    | ✅ Solved  | `{solved}` |
    | 🎮 Action  | `{last_action}` |
    """)

def show_log(history):
    if history:
        log_placeholder.code("\n".join(history[-10:]), language=None)

# ── Session state ─────────────────────────────────────────────
if "obs"          not in st.session_state:
    st.session_state.obs, _ = env.reset()
if "total_reward" not in st.session_state:
    st.session_state.total_reward = 0
if "steps"        not in st.session_state:
    st.session_state.steps        = 0
if "done"         not in st.session_state:
    st.session_state.done         = False
if "episode"      not in st.session_state:
    st.session_state.episode      = 1
if "solved"       not in st.session_state:
    st.session_state.solved       = 0
if "last_action"  not in st.session_state:
    st.session_state.last_action  = "—"
if "history"      not in st.session_state:
    st.session_state.history      = []

# ── Step function ─────────────────────────────────────────────
def do_step():
    if st.session_state.done:
        return
    obs    = st.session_state.obs
    action = agent.choose_action(int(obs))
    next_obs, reward, done, _, _ = env.step(action)

    st.session_state.obs          = next_obs
    st.session_state.total_reward += int(reward)
    st.session_state.steps        += 1
    st.session_state.done         = bool(done)
    st.session_state.last_action  = ACTION_NAMES[action]

    st.session_state.history.append(
        f"S{st.session_state.steps:02d} | "
        f"{ACTION_NAMES[action]:8s} | "
        f"r={reward:+d} | "
        f"total={st.session_state.total_reward}"
    )
    if done:
        st.session_state.solved += 1
        st.session_state.history.append(
            f"✅ SOLVED! reward={st.session_state.total_reward} "
            f"steps={st.session_state.steps}"
        )

def do_reset():
    st.session_state.obs, _       = env.reset()
    st.session_state.total_reward = 0
    st.session_state.steps        = 0
    st.session_state.done         = False
    st.session_state.last_action  = "—"
    st.session_state.history      = []
    st.session_state.episode     += 1

# ── Handle single step button ─────────────────────────────────
if step_btn:
    do_step()

if reset_btn:
    do_reset()

# ── Show current frame always ─────────────────────────────────
show_frame()
show_stats(
    st.session_state.steps,
    st.session_state.total_reward,
    st.session_state.episode,
    st.session_state.solved,
    st.session_state.last_action,
)
show_log(st.session_state.history)

# ── Auto run loop (NO blink — updates placeholders in place) ──
if start_btn:
    for _ in range(200):  # max steps per run
        if st.session_state.done:
            time.sleep(1.5)
            do_reset()

        do_step()

        # Update ONLY the placeholders — page never reruns
        show_frame()
        show_stats(
            st.session_state.steps,
            st.session_state.total_reward,
            st.session_state.episode,
            st.session_state.solved,
            st.session_state.last_action,
        )
        show_log(st.session_state.history)
        time.sleep(speed / 1000)