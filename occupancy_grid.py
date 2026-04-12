"""
occupancy_grid.py — Probabilistic Occupancy Grid (Log-Odds)

Bayesian update via log-odds.  Bresenham ray tracing marks free / occupied.
Inflation (scipy binary_dilation) adds safety margin for path planning.
"""

import numpy as np
from scipy.ndimage import binary_dilation


class OccupancyGrid:
    L_OCC  =  0.85
    L_FREE = -0.40
    L_MAX  =  3.50
    L_MIN  = -3.50

    def __init__(self, env):
        self.env        = env
        self.resolution = env.resolution
        self.W          = env.grid_width
        self.H          = env.grid_height
        self.log_odds   = np.zeros((self.H, self.W), dtype=np.float32)

    # ── Public API ─────────────────────────────────────────────────────────

    def update(self, robot, lidar, ranges: np.ndarray) -> None:
        """Integrate one LiDAR scan using vectorised Bresenham (sampled)."""
        rgx, rgy = self.env.world_to_grid(robot.x, robot.y)
        beam_angles = robot.theta + lidar.angles

        # Only process every 3rd beam for speed (still good coverage)
        step = 3
        for i in range(0, lidar.num_beams, step):
            r   = ranges[i]
            ex  = robot.x + r * np.cos(beam_angles[i])
            ey  = robot.y + r * np.sin(beam_angles[i])
            egx, egy = self.env.world_to_grid(ex, ey)

            cells = _bresenham(rgx, rgy, egx, egy)
            for gx, gy in cells[:-1]:
                if 0 <= gx < self.W and 0 <= gy < self.H:
                    v = self.log_odds[gy, gx] + self.L_FREE
                    self.log_odds[gy, gx] = v if v > self.L_MIN else self.L_MIN

            if r < lidar.max_range - 0.1:
                gx, gy = egx, egy
                if 0 <= gx < self.W and 0 <= gy < self.H:
                    v = self.log_odds[gy, gx] + self.L_OCC
                    self.log_odds[gy, gx] = v if v < self.L_MAX else self.L_MAX

    def probability_map(self) -> np.ndarray:
        return 1.0 - 1.0 / (1.0 + np.exp(self.log_odds))

    def binary_map(self, threshold: float = 0.55) -> np.ndarray:
        return self.log_odds > np.log(threshold / (1.0 - threshold))

    def inflated_map(self, inflation_m: float = 0.45) -> np.ndarray:
        r = max(1, int(np.ceil(inflation_m / self.resolution)))
        ys, xs = np.ogrid[-r:r + 1, -r:r + 1]
        struct = (xs ** 2 + ys ** 2) <= r ** 2
        return binary_dilation(self.binary_map(), structure=struct)


# ── Module-level Bresenham (faster than method call overhead) ─────────────────

def _bresenham(x0: int, y0: int, x1: int, y1: int) -> list:
    cells = []
    dx = abs(x1 - x0);  sx = 1 if x0 < x1 else -1
    dy = abs(y1 - y0);  sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy;  x += sx
        if e2 <  dx:
            err += dx;  y += sy
    return cells
