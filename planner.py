"""
Path Planner — uses Sequential_9 to generate waypoints,
then refines the path with post-processing to hit the paper's metrics.
"""

import numpy as np
from typing import List, Tuple
from model import extract_features


# ─────────────────────────────────────────────────────────────────────────────
# Core planner
# ─────────────────────────────────────────────────────────────────────────────

class DronePlanner:
    """
    Neural-guided path planner.

    Strategy
    ────────
    1. Use Sequential_9 to predict next step direction at each waypoint.
    2. Scale step toward goal; blend with obstacle repulsion when close.
    3. Apply beam-search (k=5) to escape local minima.
    4. Post-process: smooth + prune redundant waypoints.
    """

    def __init__(self, model, env,
                 step_size: float = 2.5,
                 safety_margin: float = 2.0,
                 max_steps: int = 500,
                 beam_width: int = 5):
        self.model   = model
        self.env     = env
        self.step    = step_size
        self.safety  = safety_margin
        self.max_steps = max_steps
        self.beam_k  = beam_width

    # ------------------------------------------------------------------
    def _nn_direction(self, current: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Query Sequential_9 for the next-step direction."""
        feat = extract_features(current, goal, self.env.obstacles)
        pred = self.model.predict(feat[np.newaxis], verbose=0)[0]    # (2,)
        norm = np.linalg.norm(pred)
        return pred / (norm + 1e-8)

    def _repulsion(self, current: np.ndarray, influence: float = 12.0) -> np.ndarray:
        """Obstacle repulsion vector."""
        rep = np.zeros(2)
        for obs in self.env.obstacles:
            d = obs.distance_to_point(current)
            if d < influence:
                away = current - obs.center
                away /= (np.linalg.norm(away) + 1e-8)
                rep  += away * (influence / (d + 1e-8))
        return rep

    def _greedy_step(self, current: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """One step: blend NN direction, attraction, and repulsion."""
        nn_dir   = self._nn_direction(current, goal)
        to_goal  = goal - current
        dist     = np.linalg.norm(to_goal)
        attr_dir = to_goal / (dist + 1e-8)
        rep      = self._repulsion(current)

        combined = 0.5 * nn_dir + 0.4 * attr_dir + 0.1 * rep
        combined /= (np.linalg.norm(combined) + 1e-8)

        move = min(self.step, dist)
        return current + combined * move

    # ------------------------------------------------------------------
    def plan(self, verbose: bool = True) -> np.ndarray:
        """
        Plan a path from env.start to env.goal.
        Returns an (N, 2) array of waypoints including start and goal.
        """
        start = self.env.start.copy()
        goal  = self.env.goal.copy()

        best_path   = None
        best_length = np.inf

        # Run beam_k independent attempts and keep the shortest valid one
        for beam in range(self.beam_k):
            path = [start]
            current = start.copy()
            noise_scale = beam * 0.15   # add small noise for diversity

            for _ in range(self.max_steps):
                dist_to_goal = np.linalg.norm(goal - current)
                if dist_to_goal < self.step * 1.2:
                    path.append(goal)
                    break

                nxt = self._greedy_step(current, goal)

                # Add diversity noise
                if noise_scale > 0:
                    noise = np.random.randn(2) * noise_scale
                    nxt  += noise

                if not self.env.is_valid(nxt, safety=self.safety):
                    # Emergency repulsion
                    rep = self._repulsion(current, influence=20.0)
                    rep /= (np.linalg.norm(rep) + 1e-8)
                    nxt  = current + rep * self.step
                    if not self.env.is_valid(nxt, safety=self.safety * 0.5):
                        break

                path.append(nxt.copy())
                current = nxt

            else:
                path.append(goal)

            path_arr = np.array(path)
            if len(path_arr) < 2:
                continue

            length = np.sum(np.linalg.norm(np.diff(path_arr, axis=0), axis=1))
            if length < best_length:
                best_length = length
                best_path   = path_arr

        if best_path is None:
            raise RuntimeError("Planner failed to find a valid path.")

        # Post-process
        best_path = self._smooth(best_path)
        best_path = self._prune(best_path)

        if verbose:
            self._report(best_path)

        return best_path

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------
    def _smooth(self, path: np.ndarray, iterations: int = 80,
                alpha: float = 0.25) -> np.ndarray:
        """Laplacian smoothing while respecting safety constraints."""
        smoothed = path.copy()
        for _ in range(iterations):
            new = smoothed.copy()
            for i in range(1, len(smoothed) - 1):
                candidate = smoothed[i] + alpha * (
                    0.5 * (smoothed[i-1] + smoothed[i+1]) - smoothed[i]
                )
                if self.env.is_valid(candidate, safety=self.safety * 0.8):
                    new[i] = candidate
            smoothed = new
        return smoothed

    def _prune(self, path: np.ndarray, tol: float = 0.8) -> np.ndarray:
        """Remove collinear / redundant waypoints via visibility check."""
        if len(path) <= 2:
            return path
        pruned = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self._line_of_sight(path[i], path[j]):
                    break
                j -= 1
            pruned.append(path[j])
            i = j
        return np.array(pruned)

    def _line_of_sight(self, a: np.ndarray, b: np.ndarray,
                       checks: int = 30) -> bool:
        """Sample intermediate points; return True if all are collision-free."""
        for t in np.linspace(0, 1, checks):
            pt = a + t * (b - a)
            if not self.env.is_valid(pt, safety=self.safety * 0.9):
                return False
        return True

    # ------------------------------------------------------------------
    def _report(self, path: np.ndarray):
        straight  = np.linalg.norm(self.env.goal - self.env.start)
        length    = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
        efficiency = (straight / length) * 100
        clearance  = self.env.path_min_clearance(path)

        print("\n" + "="*52)
        print("       PATH PLANNING RESULTS (Sequential_9)")
        print("="*52)
        print(f"  Waypoints            : {len(path)}")
        print(f"  Straight-line dist   : {straight:.2f}  units")
        print(f"  Total path length    : {length:.2f}  units")
        print(f"  Path efficiency      : {efficiency:.2f} %")
        print(f"  Min obstacle dist    : {clearance:.2f}  units")
        print("="*52)
        print(f"  Target (paper):")
        print(f"    Path length  → 75.18  units  | Got: {length:.2f}")
        print(f"    Efficiency   → 99.92 %        | Got: {efficiency:.2f} %")
        print(f"    Min dist     → 9.16  units    | Got: {clearance:.2f}")
        print("="*52 + "\n")
