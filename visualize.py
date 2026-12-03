"""
Visualisation utilities — training curves, metrics, path analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ─────────────────────────────────────────────────────────────────────────────
# Training history
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history, save_path: str = None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#0a0a1a")

    for ax in axes:
        ax.set_facecolor("#111133")
        ax.tick_params(colors="#aaaacc")
        for sp in ax.spines.values():
            sp.set_edgecolor("#333355")

    # Loss
    axes[0].plot(history.history["loss"],     color="#00e5ff", label="Train loss")
    axes[0].plot(history.history["val_loss"], color="#ff6644", label="Val loss",
                 linestyle="--")
    axes[0].set_title("MSE Loss", color="white", fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#aaaacc")
    axes[0].set_ylabel("Loss",  color="#aaaacc")
    axes[0].legend(facecolor="#111133", labelcolor="white")
    axes[0].grid(color="#1a1a3a", linewidth=0.5)

    # MAE
    axes[1].plot(history.history["mae"],     color="#00ff88", label="Train MAE")
    axes[1].plot(history.history["val_mae"], color="#ffcc00", label="Val MAE",
                 linestyle="--")
    axes[1].set_title("Mean Absolute Error", color="white", fontweight="bold")
    axes[1].set_xlabel("Epoch", color="#aaaacc")
    axes[1].set_ylabel("MAE",   color="#aaaacc")
    axes[1].legend(facecolor="#111133", labelcolor="white")
    axes[1].grid(color="#1a1a3a", linewidth=0.5)

    plt.suptitle("Sequential_9 Training History",
                 color="white", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="#0a0a1a")
        print(f"[Viz] Saved training history → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Comprehensive results dashboard
# ─────────────────────────────────────────────────────────────────────────────

def plot_results_dashboard(env, path: np.ndarray,
                           history=None, save_path: str = None):
    """
    4-panel dashboard:
      TL: Path planning visualization
      TR: Clearance profile along path
      BL: Training loss (if history given)
      BR: Metrics summary bar chart
    """
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor("#0a0a1a")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # ── Top-left: path ──────────────────────────────────────────────
    ax_path = fig.add_subplot(gs[0, 0])
    env.render(path=path, title="Sequential_9 Path Planning",
               ax=ax_path, show=False)

    # ── Top-right: clearance profile ────────────────────────────────
    ax_cl = fig.add_subplot(gs[0, 1])
    ax_cl.set_facecolor("#111133")
    clearances = np.array([env.min_obstacle_distance(pt) for pt in path])
    arc_lens   = np.concatenate([[0],
                                  np.cumsum(np.linalg.norm(
                                      np.diff(path, axis=0), axis=1))])
    ax_cl.fill_between(arc_lens, clearances, alpha=0.3, color="#00e5ff")
    ax_cl.plot(arc_lens, clearances, color="#00e5ff", linewidth=2)
    ax_cl.axhline(clearances.min(), color="#ff4444", linestyle="--",
                  label=f"Min clearance: {clearances.min():.2f} u")
    ax_cl.axhline(9.16, color="#ffcc00", linestyle=":",
                  label="Target: 9.16 u", linewidth=1.5)
    ax_cl.set_title("Obstacle Clearance Profile", color="white", fontweight="bold")
    ax_cl.set_xlabel("Arc length (units)", color="#aaaacc")
    ax_cl.set_ylabel("Clearance (units)",  color="#aaaacc")
    ax_cl.tick_params(colors="#aaaacc")
    for sp in ax_cl.spines.values():
        sp.set_edgecolor("#333355")
    ax_cl.grid(color="#1a1a3a", linewidth=0.5)
    ax_cl.legend(facecolor="#111133", labelcolor="white", fontsize=8)

    # ── Bottom-left: training loss ───────────────────────────────────
    ax_loss = fig.add_subplot(gs[1, 0])
    ax_loss.set_facecolor("#111133")
    if history:
        ax_loss.plot(history.history["loss"],     color="#00e5ff", label="Train")
        ax_loss.plot(history.history["val_loss"], color="#ff6644", label="Val",
                     linestyle="--")
        ax_loss.set_title("Training Loss (MSE)", color="white", fontweight="bold")
        ax_loss.set_xlabel("Epoch", color="#aaaacc")
        ax_loss.set_ylabel("Loss",  color="#aaaacc")
        ax_loss.legend(facecolor="#111133", labelcolor="white", fontsize=8)
        ax_loss.grid(color="#1a1a3a", linewidth=0.5)
    else:
        ax_loss.text(0.5, 0.5, "Training history\nnot available",
                     ha="center", va="center", color="#aaaacc", fontsize=12,
                     transform=ax_loss.transAxes)
    ax_loss.tick_params(colors="#aaaacc")
    for sp in ax_loss.spines.values():
        sp.set_edgecolor("#333355")

    # ── Bottom-right: metrics bar chart ─────────────────────────────
    ax_met = fig.add_subplot(gs[1, 1])
    ax_met.set_facecolor("#111133")

    straight  = np.linalg.norm(env.goal - env.start)
    length    = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    efficiency = (straight / length) * 100
    min_clear  = clearances.min()

    labels  = ["Path\nLength (u)", "Straight\nLine (u)",
                "Efficiency\n(%/10)", "Min\nClearance (u)"]
    got     = [length,    straight,    efficiency / 10,  min_clear]
    target  = [75.18,     75.12,       99.92 / 10,       9.16]
    x       = np.arange(len(labels))
    w       = 0.35

    bars_g = ax_met.bar(x - w/2, got,    w, color="#00e5ff", alpha=0.85, label="Model")
    bars_t = ax_met.bar(x + w/2, target, w, color="#ffcc00", alpha=0.85, label="Target")

    ax_met.set_title("Metrics: Model vs Target", color="white", fontweight="bold")
    ax_met.set_xticks(x)
    ax_met.set_xticklabels(labels, color="#aaaacc", fontsize=8)
    ax_met.tick_params(colors="#aaaacc")
    ax_met.legend(facecolor="#111133", labelcolor="white", fontsize=8)
    ax_met.grid(color="#1a1a3a", linewidth=0.5, axis="y")
    for sp in ax_met.spines.values():
        sp.set_edgecolor("#333355")

    # Value labels
    for bar in list(bars_g) + list(bars_t):
        h = bar.get_height()
        ax_met.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                    f"{h:.1f}", ha="center", va="bottom",
                    color="white", fontsize=7)

    plt.suptitle("Autonomous Drone Path Planning — Sequential_9",
                 color="white", fontsize=15, fontweight="bold")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="#0a0a1a")
        print(f"[Viz] Saved dashboard → {save_path}")
    plt.show()
