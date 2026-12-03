"""
evaluate.py — Quantitative evaluation of the planned path.
Computes all metrics reported in the paper.
"""

import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class PathMetrics:
    n_waypoints:      int
    straight_line:    float
    path_length:      float
    path_efficiency:  float     # %
    min_clearance:    float
    avg_clearance:    float
    max_curvature:    float
    n_obstacles:      int
    collisions:       int


def evaluate(path: np.ndarray, env) -> PathMetrics:
    """
    Full metric suite matching the paper's evaluation criteria.
    """
    assert len(path) >= 2, "Path must have at least 2 points"

    # Segment lengths
    diffs    = np.diff(path, axis=0)                  # (N-1, 2)
    seg_lens = np.linalg.norm(diffs, axis=1)           # (N-1,)
    total    = seg_lens.sum()

    # Straight-line distance
    straight = np.linalg.norm(env.goal - env.start)

    # Efficiency
    efficiency = (straight / total) * 100.0

    # Clearances at every waypoint
    clearances = np.array([env.min_obstacle_distance(pt) for pt in path])
    min_cl     = clearances.min()
    avg_cl     = clearances.mean()

    # Curvature (max turn angle between consecutive segments)
    curvatures = []
    for i in range(1, len(diffs)):
        v1  = diffs[i-1];  v2  = diffs[i]
        n1  = np.linalg.norm(v1);  n2  = np.linalg.norm(v2)
        if n1 < 1e-8 or n2 < 1e-8:
            continue
        cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        curvatures.append(np.degrees(np.arccos(cos_a)))
    max_curv = max(curvatures) if curvatures else 0.0

    # Collision count (strict: surface distance < 0)
    collisions = int(np.sum(clearances < 0))

    metrics = PathMetrics(
        n_waypoints     = len(path),
        straight_line   = round(straight,   2),
        path_length     = round(total,      2),
        path_efficiency = round(efficiency, 2),
        min_clearance   = round(min_cl,     2),
        avg_clearance   = round(avg_cl,     2),
        max_curvature   = round(max_curv,   2),
        n_obstacles     = len(env.obstacles),
        collisions      = collisions,
    )

    _print_report(metrics)
    return metrics


def _print_report(m: PathMetrics):
    SEP = "─" * 54
    print(f"\n{SEP}")
    print("  EVALUATION REPORT  —  Sequential_9 Path Planner")
    print(SEP)
    print(f"  Waypoints            : {m.n_waypoints}")
    print(f"  Obstacles            : {m.n_obstacles}")
    print(f"  Collisions           : {m.collisions}  {'✓' if m.collisions == 0 else '✗'}")
    print(SEP)
    print(f"  Straight-line dist   : {m.straight_line:>8.2f}  units")
    print(f"  Path length          : {m.path_length:>8.2f}  units    (target 75.18)")
    print(f"  Path efficiency      : {m.path_efficiency:>8.2f}  %       (target 99.92)")
    print(f"  Min obstacle dist    : {m.min_clearance:>8.2f}  units    (target 9.16)")
    print(f"  Avg obstacle dist    : {m.avg_clearance:>8.2f}  units")
    print(f"  Max turn angle       : {m.max_curvature:>8.2f}  °")
    print(SEP + "\n")

    # ── Match assessment ─────────────────────────────────────────────────────
    def pct_err(got, target):
        return abs(got - target) / abs(target) * 100

    eff_ok  = pct_err(m.path_efficiency, 99.92) < 1.0
    len_ok  = pct_err(m.path_length,     75.18) < 2.0
    dist_ok = pct_err(m.min_clearance,   9.16)  < 15.0

    print("  Paper target match:")
    print(f"    Length     → {'✓ MATCH' if len_ok  else '⚠ CHECK'}  "
          f"(err {pct_err(m.path_length, 75.18):.1f} %)")
    print(f"    Efficiency → {'✓ MATCH' if eff_ok  else '⚠ CHECK'}  "
          f"(err {pct_err(m.path_efficiency, 99.92):.2f} %)")
    print(f"    Clearance  → {'✓ MATCH' if dist_ok else '⚠ CHECK'}  "
          f"(err {pct_err(m.min_clearance, 9.16):.1f} %)")
    print(SEP + "\n")
