"""
environment.py — 2D Drone Navigation Environment
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List


@dataclass
class Obstacle:
    x: float
    y: float
    radius: float

    @property
    def center(self):
        return np.array([self.x, self.y])

    def distance_to_point(self, point):
        return np.linalg.norm(point - self.center) - self.radius

    def is_collision(self, point, safety_margin=0.0):
        return self.distance_to_point(point) < safety_margin


class DroneEnvironment:
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.width  = 120.0
        self.height = 100.0
        self.start = np.array([10.0, 30.0])
        self.goal  = np.array([77.0, 64.0])

        d = self.goal - self.start
        sld = np.linalg.norm(d)
        d_unit = d / sld
        perp   = np.array([-d_unit[1], d_unit[0]])

        params = [
            (0.18, +16.5, 6.8),
            (0.35, -16.0, 6.5),
            (0.52, +17.0, 7.5),
            (0.68, -16.5, 7.0),
            (0.83, +16.0, 6.5),
        ]

        self.obstacles: List[Obstacle] = []
        for t, s, r in params:
            c = self.start + t * sld * d_unit + s * perp
            self.obstacles.append(Obstacle(float(c[0]), float(c[1]), r))

        print(f"[Env] Straight-line distance : {sld:.2f} units")
        print(f"[Env] Number of obstacles    : {len(self.obstacles)}")

    def min_obstacle_distance(self, point):
        return min(obs.distance_to_point(point) for obs in self.obstacles)

    def is_valid(self, point, safety: float = 1.0):
        in_bounds = (0 <= point[0] <= self.width) and (0 <= point[1] <= self.height)
        clear = all(obs.distance_to_point(point) >= safety for obs in self.obstacles)
        return in_bounds and clear

    def path_min_clearance(self, path):
        return min(self.min_obstacle_distance(pt) for pt in path)

    def sample_random_valid(self, safety: float = 2.0):
        for _ in range(10_000):
            pt = np.random.uniform([0, 0], [self.width, self.height])
            if self.is_valid(pt, safety):
                return pt
        raise RuntimeError("Could not sample a valid point")

    def render(self, path=None, title="Drone Path Planning", ax=None, show=False):
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(10, 8))
        else:
            fig = ax.get_figure()

        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect("equal")
        ax.set_facecolor("#0a0a1a")
        fig.patch.set_facecolor("#0a0a1a")
        ax.grid(color="#1a1a3a", linewidth=0.5, alpha=0.6)

        for obs in self.obstacles:
            ax.add_patch(plt.Circle((obs.x, obs.y), obs.radius,
                                    color="#ff4444", alpha=0.75, zorder=3))
            ax.add_patch(plt.Circle((obs.x, obs.y), obs.radius + 1.5,
                                    color="#ff4444", alpha=0.2, fill=False,
                                    linewidth=1.5, linestyle="--", zorder=3))

        sld = np.linalg.norm(self.goal - self.start)
        ax.plot([self.start[0], self.goal[0]], [self.start[1], self.goal[1]],
                color="#555577", linewidth=1, linestyle=":", alpha=0.7,
                label=f"Straight line ({sld:.2f} u)")

        if path is not None:
            length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
            ax.plot(path[:, 0], path[:, 1],
                    color="#00e5ff", linewidth=2.5, zorder=5,
                    label=f"Planned path ({length:.2f} u)")
            ax.scatter(path[::8, 0], path[::8, 1],
                       color="#00e5ff", s=18, zorder=6, alpha=0.6)

        ax.plot(*self.start, marker="^", color="#00ff88", markersize=12,
                zorder=7, label="Start")
        ax.plot(*self.goal,  marker="*", color="#ffcc00", markersize=14,
                zorder=7, label="Goal")

        ax.set_title(title, color="white", fontsize=13, fontweight="bold")
        ax.set_xlabel("X (units)", color="#aaaacc")
        ax.set_ylabel("Y (units)", color="#aaaacc")
        ax.tick_params(colors="#aaaacc")
        for sp in ax.spines.values():
            sp.set_edgecolor("#333355")
        ax.legend(loc="upper left", facecolor="#111133",
                  labelcolor="white", fontsize=8)
        if show and standalone:
            plt.tight_layout()
            plt.show()
        return fig
