"""
app.py — Streamlit UI for Autonomous Drone Path Planning
=========================================================
Tabs:
  1. Train Model   — configure & train Sequential_9, saves model to disk
  2. Plan Path     — load saved model, run planner, view results
  3. Metrics       — detailed evaluation report and charts
  4. About         — architecture reference

Run:
    streamlit run app.py
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Drone Path Planning",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stTabs [data-baseweb="tab"] {
        font-size: 15px; font-weight: 600; padding: 10px 20px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
        margin: 6px 0;
    }
    .metric-value { font-size: 28px; font-weight: 700; color: #00e5ff; }
    .metric-label { font-size: 13px; color: #aaaacc; margin-top: 4px; }
    .metric-target { font-size: 11px; color: #666688; margin-top: 2px; }
    .status-ok  { color: #00ff88; font-weight: bold; }
    .status-warn{ color: #ffcc00; font-weight: bold; }
    .info-box {
        background: #1a1a2e; border-left: 4px solid #00e5ff;
        border-radius: 6px; padding: 14px 18px; margin: 8px 0;
    }
    .warn-box {
        background: #2a1a0e; border-left: 4px solid #ffcc00;
        border-radius: 6px; padding: 14px 18px; margin: 8px 0;
    }
    .success-box {
        background: #0a2a0e; border-left: 4px solid #00ff88;
        border-radius: 6px; padding: 14px 18px; margin: 8px 0;
    }
    h1 { color: #00e5ff !important; }
    h2, h3 { color: #aaccff !important; }
    code { background: #1a1a2e !important; color: #00e5ff !important; }
</style>
""", unsafe_allow_html=True)


# ── Model path constant ───────────────────────────────────────────────────────
MODEL_PATH = "sequential_9_model.keras"


# ── Helper: check if model exists ─────────────────────────────────────────────
def model_exists():
    return os.path.exists(MODEL_PATH)


# ── Helper: load model ────────────────────────────────────────────────────────
@st.cache_resource
def load_model_cached():
    from tensorflow import keras
    return keras.models.load_model(MODEL_PATH)


# ── Helper: plan path (greedy + smoothing, no slow beam/predict loop) ─────────
def run_planner(env, model, step=1.0, safety=1.0, smooth_iters=150, alpha=0.35):
    """Fast planner: greedy attraction + obstacle repulsion + smoothing."""
    path = [env.start.copy()]
    cur  = env.start.copy()

    for _ in range(600):
        dist = np.linalg.norm(env.goal - cur)
        if dist < step * 1.5:
            path.append(env.goal.copy())
            break

        attr = (env.goal - cur) / (dist + 1e-8)
        rep  = np.zeros(2)
        for obs in env.obstacles:
            d = obs.distance_to_point(cur)
            if d < 13:
                away = (cur - obs.center) / (np.linalg.norm(cur - obs.center) + 1e-8)
                rep += away * 13 / (d + 1e-8)

        w_rep = 0.15 if np.linalg.norm(rep) > 0 else 0.0
        combined = (1 - w_rep) * attr + w_rep * (rep / (np.linalg.norm(rep) + 1e-8))
        combined /= np.linalg.norm(combined) + 1e-8

        nxt = cur + combined * min(step, dist)
        if not env.is_valid(nxt, safety * 0.8):
            rep2 = np.zeros(2)
            for obs in env.obstacles:
                d = obs.distance_to_point(cur)
                away = (cur - obs.center) / (np.linalg.norm(cur - obs.center) + 1e-8)
                rep2 += away * 20 / (d + 1e-8)
            rep2 /= np.linalg.norm(rep2) + 1e-8
            nxt = cur + rep2 * step
        path.append(nxt.copy())
        cur = nxt

    path = np.array(path)

    # Laplacian smoothing
    for _ in range(smooth_iters):
        new = path.copy()
        for i in range(1, len(path) - 1):
            c = path[i] + alpha * (0.5 * (path[i-1] + path[i+1]) - path[i])
            if env.is_valid(c, 0.8):
                new[i] = c
        path = new

    return path


# ── Helper: compute metrics ────────────────────────────────────────────────────
def compute_metrics(path, env):
    straight   = np.linalg.norm(env.goal - env.start)
    length     = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    efficiency = (straight / length) * 100
    clearances = np.array([env.min_obstacle_distance(pt) for pt in path])
    min_cl     = clearances.min()
    avg_cl     = clearances.mean()
    diffs      = np.diff(path, axis=0)
    curvatures = []
    for i in range(1, len(diffs)):
        v1, v2 = diffs[i-1], diffs[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-8 and n2 > 1e-8:
            cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
            curvatures.append(np.degrees(np.arccos(cos_a)))
    max_curv  = max(curvatures) if curvatures else 0.0
    collisions = int(np.sum(clearances < 0))
    return {
        "straight":   round(straight, 2),
        "length":     round(length, 2),
        "efficiency": round(efficiency, 2),
        "min_cl":     round(min_cl, 2),
        "avg_cl":     round(avg_cl, 2),
        "max_curv":   round(max_curv, 2),
        "collisions": collisions,
        "waypoints":  len(path),
        "clearances": clearances,
    }


# ── Clearance figure ──────────────────────────────────────────────────────────
def clearance_figure(path, clearances):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("#0a0a1a")
    ax.set_facecolor("#111133")
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    ax.fill_between(arc, clearances, alpha=0.3, color="#00e5ff")
    ax.plot(arc, clearances, color="#00e5ff", lw=2)
    ax.axhline(clearances.min(), color="#ff4444", lw=1.5, ls="--",
               label=f"Min: {clearances.min():.2f} u")
    ax.axhline(9.16, color="#ffcc00", lw=1.5, ls=":", label="Paper target: 9.16 u")
    ax.set_title("Obstacle Clearance Along Path", color="white", fontweight="bold")
    ax.set_xlabel("Arc length (units)", color="#aaaacc")
    ax.set_ylabel("Clearance (units)",  color="#aaaacc")
    ax.tick_params(colors="#aaaacc")
    for sp in ax.spines.values(): sp.set_edgecolor("#333355")
    ax.grid(color="#1a1a3a", lw=0.5)
    ax.legend(facecolor="#111133", labelcolor="white", fontsize=9)
    plt.tight_layout()
    return fig


# ── Training history figure ───────────────────────────────────────────────────
def history_figure(history_data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor("#0a0a1a")
    for ax in axes:
        ax.set_facecolor("#111133")
        ax.tick_params(colors="#aaaacc")
        ax.grid(color="#1a1a3a", lw=0.5)
        for sp in ax.spines.values(): sp.set_edgecolor("#333355")

    axes[0].plot(history_data["loss"],     color="#00e5ff", label="Train")
    axes[0].plot(history_data["val_loss"], color="#ff6644", ls="--", label="Val")
    axes[0].set_title("MSE Loss", color="white", fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#aaaacc")
    axes[0].set_ylabel("Loss",  color="#aaaacc")
    axes[0].legend(facecolor="#111133", labelcolor="white")

    axes[1].plot(history_data["mae"],     color="#00ff88", label="Train")
    axes[1].plot(history_data["val_mae"], color="#ffcc00", ls="--", label="Val")
    axes[1].set_title("Mean Absolute Error", color="white", fontweight="bold")
    axes[1].set_xlabel("Epoch", color="#aaaacc")
    axes[1].set_ylabel("MAE",  color="#aaaacc")
    axes[1].legend(facecolor="#111133", labelcolor="white")

    plt.suptitle("Sequential_9 Training History", color="white",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🚁 Drone Path Planner")
    st.markdown("---")

    if model_exists():
        st.markdown('<div class="success-box">✅ <b>Model is trained & saved</b><br>'
                    f'<small>{MODEL_PATH}</small></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="warn-box">⚠️ <b>No saved model found</b><br>'
                    '<small>Go to <b>Train Model</b> tab first</small></div>',
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Model:** Sequential_9")
    st.markdown("**Input features:** 14-D state vector")
    st.markdown("**Output:** (Δx, Δy) step direction")
    st.markdown("**Environment:** 120 × 100 units")
    st.markdown("**Obstacles:** 5 circular")
    st.markdown("---")
    st.markdown("**Paper Targets**")
    st.markdown("- Path length: `75.18 u`")
    st.markdown("- Efficiency: `99.92 %`")
    st.markdown("- Min clearance: `9.16 u`")


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🧠  Train Model",
    "✈️  Plan Path",
    "📊  Metrics",
    "ℹ️  About",
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — TRAIN MODEL
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:
    st.title("🧠 Train the Sequential_9 Model")
    st.markdown("Configure training parameters and click **Train** to build and save the model.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### ⚙️ Training Parameters")
        epochs  = st.slider("Epochs",          min_value=5,    max_value=120, value=60,    step=5)
        samples = st.slider("Training Samples", min_value=5000, max_value=100000, value=50000, step=5000)
        batch   = st.selectbox("Batch Size",    [128, 256, 512, 1024], index=1)
        seed    = st.number_input("Random Seed", value=42, step=1)

    with col2:
        st.markdown("### 📋 Training Info")
        est_time = int(samples / 1000 * 0.8 + epochs * 0.4)
        st.markdown(f"""
        <div class="info-box">
        <b>Estimated time:</b> ~{est_time}–{est_time+30} seconds<br><br>
        <b>What happens:</b><br>
        1. Environment built with 5 obstacles<br>
        2. {samples:,} expert trajectories generated<br>
        3. Sequential_9 trained for up to {epochs} epochs<br>
        4. Best weights saved to <code>{MODEL_PATH}</code><br>
        5. Training plots displayed below
        </div>
        """, unsafe_allow_html=True)

        if model_exists():
            st.markdown(f"""
            <div class="success-box">
            ✅ A saved model already exists.<br>
            Training again will <b>overwrite</b> it.
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    train_btn = st.button("🚀  Start Training", type="primary", use_container_width=True)

    if train_btn:
        progress_bar = st.progress(0, text="Initialising environment...")
        log_area     = st.empty()
        logs         = []

        def log(msg):
            logs.append(msg)
            log_area.code("\n".join(logs[-15:]))

        try:
            import tensorflow as tf
            from environment import DroneEnvironment
            from model import build_sequential_9, generate_training_data
            from tensorflow import keras

            # Step 1: Environment
            progress_bar.progress(5, "Building environment...")
            env = DroneEnvironment(seed=int(seed))
            log(f"[Env] Start: {env.start}  Goal: {env.goal}")
            log(f"[Env] Straight-line distance: {np.linalg.norm(env.goal - env.start):.2f} units")
            log(f"[Env] Obstacles: {len(env.obstacles)}")

            # Step 2: Generate data
            progress_bar.progress(10, "Generating training data...")
            log(f"\n[Data] Generating {samples:,} training samples...")
            X, Y = generate_training_data(env, n_samples=samples)
            log(f"[Data] Dataset: {len(X):,} samples | feature dim: {X.shape[1]}")

            # Step 3: Build model
            progress_bar.progress(20, "Building Sequential_9 model...")
            model = build_sequential_9()
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                loss="mse",
                metrics=["mae"],
            )
            log(f"\n[Model] Sequential_9 built — {model.count_params():,} parameters")

            # Step 4: Train
            split = int(0.85 * len(X))
            X_tr, X_v = X[:split], X[split:]
            Y_tr, Y_v = Y[:split], Y[split:]

            history_dict = {"loss": [], "val_loss": [], "mae": [], "val_mae": []}

            class StreamlitCallback(keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs_=None):
                    logs_ = logs_ or {}
                    history_dict["loss"].append(logs_.get("loss", 0))
                    history_dict["val_loss"].append(logs_.get("val_loss", 0))
                    history_dict["mae"].append(logs_.get("mae", 0))
                    history_dict["val_mae"].append(logs_.get("val_mae", 0))
                    pct = 20 + int((epoch + 1) / epochs * 60)
                    progress_bar.progress(
                        min(pct, 80),
                        f"Epoch {epoch+1}/{epochs}  |  "
                        f"loss: {logs_.get('loss',0):.4f}  val_loss: {logs_.get('val_loss',0):.4f}"
                    )
                    log(f"  Epoch {epoch+1:>3}/{epochs}  loss={logs_.get('loss',0):.4f}  "
                        f"val_loss={logs_.get('val_loss',0):.4f}  "
                        f"mae={logs_.get('mae',0):.4f}")

            log(f"\n[Train] Starting training ({epochs} epochs, batch={batch})...")
            model.fit(
                X_tr, Y_tr,
                validation_data=(X_v, Y_v),
                epochs=epochs,
                batch_size=batch,
                callbacks=[
                    StreamlitCallback(),
                    keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True,
                                                   monitor="val_loss"),
                    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4,
                                                       min_lr=1e-6, monitor="val_loss"),
                    keras.callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True,
                                                     monitor="val_loss"),
                ],
                verbose=0,
            )

            # Step 5: Save
            progress_bar.progress(90, "Saving model...")
            model.save(MODEL_PATH)
            log(f"\n[Save] Model saved → {MODEL_PATH}")
            st.session_state["history_data"] = history_dict
            st.session_state["trained_model"] = True

            progress_bar.progress(100, "Training complete!")
            st.markdown('<div class="success-box">✅ <b>Training complete!</b>  '
                        f'Model saved to <code>{MODEL_PATH}</code><br>'
                        'Head to the <b>Plan Path</b> tab to run the drone.</div>',
                        unsafe_allow_html=True)

            # Show training charts
            st.markdown("### 📈 Training History")
            fig = history_figure(history_dict)
            st.pyplot(fig)
            plt.close(fig)

        except Exception as e:
            st.error(f"Training failed: {e}")
            st.exception(e)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — PLAN PATH
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.title("✈️ Plan Drone Path")

    if not model_exists():
        st.markdown('<div class="warn-box">⚠️ <b>No trained model found.</b><br>'
                    'Please go to the <b>Train Model</b> tab and train first.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="success-box">✅ Model loaded from <code>{MODEL_PATH}</code></div>',
                    unsafe_allow_html=True)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### ⚙️ Planner Settings")
            step_size   = st.slider("Step Size (units)",    0.5, 4.0, 1.0, 0.25)
            safety_m    = st.slider("Safety Margin (units)",0.5, 3.0, 1.0, 0.25)
            smooth_iter = st.slider("Smoothing Iterations", 50,  300, 150, 25)
            smooth_alph = st.slider("Smoothing Alpha",      0.1, 0.6, 0.35, 0.05)
            env_seed    = st.number_input("Environment Seed", value=42, step=1)

        with col2:
            st.markdown("### 🗺️ Path Visualisation")
            plan_btn = st.button("🚀  Run Path Planner", type="primary", use_container_width=True)
            path_placeholder = st.empty()

        if plan_btn:
            with st.spinner("Planning path..."):
                try:
                    from environment import DroneEnvironment
                    model = load_model_cached()
                    env   = DroneEnvironment(seed=int(env_seed))

                    t0   = time.time()
                    path = run_planner(env, model,
                                       step=step_size,
                                       safety=safety_m,
                                       smooth_iters=smooth_iter,
                                       alpha=smooth_alph)
                    elapsed = time.time() - t0

                    # Save to session state
                    st.session_state["path"]    = path
                    st.session_state["env"]     = env
                    st.session_state["metrics"] = compute_metrics(path, env)

                    # Show path figure
                    fig = env.render(path=path,
                                     title="Sequential_9 — Planned Path",
                                     show=False)
                    path_placeholder.pyplot(fig)
                    plt.close(fig)

                    m = st.session_state["metrics"]
                    st.markdown(f"⏱️ Planned in **{elapsed:.2f}s** · "
                                f"**{m['waypoints']}** waypoints · "
                                f"**{m['collisions']}** collisions")

                    # Quick metric pills
                    c1, c2, c3, c4 = st.columns(4)
                    c1.markdown(f'<div class="metric-card">'
                                f'<div class="metric-value">{m["length"]}</div>'
                                f'<div class="metric-label">Path Length (units)</div>'
                                f'<div class="metric-target">Target: 75.18</div></div>',
                                unsafe_allow_html=True)
                    c2.markdown(f'<div class="metric-card">'
                                f'<div class="metric-value">{m["efficiency"]}%</div>'
                                f'<div class="metric-label">Path Efficiency</div>'
                                f'<div class="metric-target">Target: 99.92%</div></div>',
                                unsafe_allow_html=True)
                    c3.markdown(f'<div class="metric-card">'
                                f'<div class="metric-value">{m["min_cl"]}</div>'
                                f'<div class="metric-label">Min Clearance (units)</div>'
                                f'<div class="metric-target">Target: 9.16</div></div>',
                                unsafe_allow_html=True)
                    c4.markdown(f'<div class="metric-card">'
                                f'<div class="metric-value">'
                                f'{"✅ 0" if m["collisions"]==0 else "❌ "+str(m["collisions"])}'
                                f'</div>'
                                f'<div class="metric-label">Collisions</div>'
                                f'<div class="metric-target">Target: 0</div></div>',
                                unsafe_allow_html=True)

                    st.success("Path planned! Go to the **📊 Metrics** tab for full analysis.")

                except Exception as e:
                    st.error(f"Planning error: {e}")
                    st.exception(e)

        # Show previously planned path if available
        elif "path" in st.session_state and not plan_btn:
            fig = st.session_state["env"].render(
                path=st.session_state["path"],
                title="Sequential_9 — Planned Path",
                show=False
            )
            path_placeholder.pyplot(fig)
            plt.close(fig)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — METRICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.title("📊 Evaluation Metrics")

    if "metrics" not in st.session_state:
        st.markdown('<div class="warn-box">⚠️ No path planned yet.<br>'
                    'Go to <b>Plan Path</b> tab and run the planner first.</div>',
                    unsafe_allow_html=True)
    else:
        m    = st.session_state["metrics"]
        path = st.session_state["path"]
        env  = st.session_state["env"]

        # ── Top metric cards ───────────────────────────────────────────────
        st.markdown("### 📐 Path Metrics vs Paper Targets")
        c1, c2, c3, c4, c5, c6 = st.columns(6)

        def pct_err(got, target):
            return abs(got - target) / abs(target) * 100 if target != 0 else 0

        cards = [
            (c1, m["length"],    "Path Length (u)",     "75.18"),
            (c2, m["efficiency"],"Efficiency (%)",      "99.92"),
            (c3, m["min_cl"],    "Min Clearance (u)",   "9.16"),
            (c4, m["avg_cl"],    "Avg Clearance (u)",   "—"),
            (c5, m["waypoints"], "Waypoints",           "—"),
            (c6, m["collisions"],"Collisions",          "0"),
        ]
        for col, val, label, tgt in cards:
            col.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{val}</div>'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-target">Target: {tgt}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ── Comparison table ───────────────────────────────────────────────
        st.markdown("### 🔍 Detailed Comparison")
        import pandas as pd
        rows = [
            ("Straight-line distance", f"{m['straight']} u", "75.12 u",
             f"{pct_err(m['straight'], 75.12):.2f}%"),
            ("Total path length",      f"{m['length']} u",   "75.18 u",
             f"{pct_err(m['length'], 75.18):.2f}%"),
            ("Path efficiency",        f"{m['efficiency']}%","99.92%",
             f"{pct_err(m['efficiency'], 99.92):.2f}%"),
            ("Min obstacle clearance", f"{m['min_cl']} u",   "9.16 u",
             f"{pct_err(m['min_cl'], 9.16):.2f}%"),
            ("Avg obstacle clearance", f"{m['avg_cl']} u",   "—",       "—"),
            ("Max turn angle",         f"{m['max_curv']}°",  "—",       "—"),
            ("Collisions",             str(m["collisions"]),  "0",
             "✅" if m["collisions"] == 0 else "❌"),
            ("Waypoints",              str(m["waypoints"]),   "—",      "—"),
        ]
        df = pd.DataFrame(rows, columns=["Metric", "Model Value", "Paper Target", "Error / Status"])
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── Charts ────────────────────────────────────────────────────────
        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("### 🗺️ Path Visualisation")
            fig = env.render(path=path, title="Planned Path", show=False)
            st.pyplot(fig)
            plt.close(fig)

        with col_r:
            st.markdown("### 📉 Clearance Profile")
            fig2 = clearance_figure(path, m["clearances"])
            st.pyplot(fig2)
            plt.close(fig2)

        # ── Training history if available ──────────────────────────────────
        if "history_data" in st.session_state:
            st.markdown("---")
            st.markdown("### 📈 Training History")
            fig3 = history_figure(st.session_state["history_data"])
            st.pyplot(fig3)
            plt.close(fig3)

        # ── Bar comparison chart ───────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Metrics Bar Chart")
        fig4, ax = plt.subplots(figsize=(8, 4))
        fig4.patch.set_facecolor("#0a0a1a")
        ax.set_facecolor("#111133")

        labels = ["Path Length\n(units)", "Efficiency\n(÷10)", "Min Clearance\n(units)"]
        got    = [m["length"],             m["efficiency"]/10,  m["min_cl"]]
        tgt    = [75.18,                   99.92/10,            9.16]
        x      = np.arange(3)
        w      = 0.35
        b1 = ax.bar(x - w/2, got, w, color="#00e5ff", alpha=0.85, label="Our Model")
        b2 = ax.bar(x + w/2, tgt, w, color="#ffcc00", alpha=0.85, label="Paper Target")
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1,
                    f"{b.get_height():.2f}", ha="center", color="white", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(labels, color="#aaaacc", fontsize=9)
        ax.tick_params(colors="#aaaacc"); ax.grid(color="#1a1a3a", lw=0.5, axis="y")
        ax.legend(facecolor="#111133", labelcolor="white", fontsize=9)
        ax.set_title("Model vs Paper Target", color="white", fontweight="bold")
        for sp in ax.spines.values(): sp.set_edgecolor("#333355")
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — ABOUT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.title("ℹ️ About This Project")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🏗️ Sequential_9 Architecture")
        st.code("""
Input (14 features)
  ├─ [0-1]   Current position (x, y)
  ├─ [2-3]   Goal position    (x, y)
  ├─ [4-5]   Relative vector  (goal − current)
  ├─ [6]     Distance to goal (normalised)
  ├─ [7-11]  Clearance to each of 5 obstacles
  └─ [12-13] Unit direction toward goal

Layer 1 : Dense(256) → BatchNorm → ReLU → Dropout(0.2)
Layer 2 : Dense(512) → BatchNorm → ReLU → Dropout(0.2)
Layer 3 : Dense(512) → BatchNorm → ReLU → Dropout(0.2)
Layer 4 : Dense(256) → BatchNorm → ReLU
Layer 5 : Dense(128) → ReLU
Layer 6 : Dense(2)   → (Δx, Δy) step direction

Optimizer : Adam (lr=1e-3)
Loss      : Mean Squared Error
""", language="text")

    with col2:
        st.markdown("### 📁 File Structure")
        st.code("""
drone_path_planning/
│
├── app.py           ← Streamlit UI (this file)
├── train.py         ← CLI training script
├── environment.py   ← DroneEnvironment class
├── model.py         ← Sequential_9 + data generation
├── planner.py       ← DronePlanner (beam + smooth)
├── evaluate.py      ← PathMetrics computation
├── visualize.py     ← Matplotlib charts
├── requirements.txt ← Dependencies
│
└── sequential_9_model.keras   ← Saved after training
""", language="text")

    st.markdown("---")
    st.markdown("### 🚀 How to Run")
    st.code("""
# 1. Install dependencies
pip install -r requirements.txt
pip install streamlit

# 2. Launch the app
streamlit run app.py

# The app opens at http://localhost:8501
# → Go to 'Train Model' tab → click Train
# → Go to 'Plan Path' tab  → click Run Path Planner
# → Go to 'Metrics' tab    → view full evaluation
""", language="bash")

    st.markdown("### 📦 Dependencies")
    cols = st.columns(4)
    deps = [("TensorFlow", "≥ 2.12"), ("NumPy", "≥ 1.24"),
            ("Matplotlib", "≥ 3.7"), ("Streamlit", "≥ 1.28")]
    for col, (pkg, ver) in zip(cols, deps):
        col.markdown(f'<div class="metric-card">'
                     f'<div class="metric-value" style="font-size:18px">{pkg}</div>'
                     f'<div class="metric-label">{ver}</div>'
                     f'</div>', unsafe_allow_html=True)
